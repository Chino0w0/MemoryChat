from __future__ import annotations

from collections.abc import Mapping
import json
import math
import re
from typing import Any

from contracts import ProviderConfig
from llm.provider import (
    LLMProviderError,
    MultiProviderClient,
    _candidate_bases,
    _is_loopback,
    _reject_key_echo,
    _should_retry_v1,
    normalize_base_url,
)
from security import redact_secrets


_MAX_CONTENT_CHARS = 32_000
_ERROR_PREFIX_BYTES = 2_000
_JSON_FENCE = re.compile(r'```(?:json)?[ \t]*\r?\n(.*?)\r?\n```', re.IGNORECASE | re.DOTALL)
_JSON_BOUNDARIES = str.maketrans({'<': r'\u003c', '>': r'\u003e', '&': r'\u0026'})


def _encode_prompt_data(data: Any) -> str:
    return json.dumps(data, ensure_ascii=False, allow_nan=False).translate(_JSON_BOUNDARIES)


def _reject_nonfinite(_: str) -> Any:
    raise ValueError('Invalid JSON number')


def _parse_float(value: str) -> float:
    result = float(value)
    if not math.isfinite(result):
        _reject_nonfinite(value)
    return result


def _parse_object(content: Any, key: str) -> dict[str, Any]:
    if not isinstance(content, str):
        raise LLMProviderError('服务商没有返回可解析的 JSON 正文。')
    if len(content) > _MAX_CONTENT_CHARS:
        raise LLMProviderError('服务商的 JSON 回复超过 32,000 字符。')
    _reject_key_echo(key, content)
    text = content.strip()
    if fence := _JSON_FENCE.fullmatch(text):
        text = fence[1]

    def object_pairs(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
        obj: dict[str, Any] = {}
        for name, value in pairs:
            if name in obj:
                raise ValueError('Duplicate JSON object key')
            obj[name] = value
        return obj

    try:
        result = json.loads(text, parse_constant=_reject_nonfinite, parse_float=_parse_float,
                            object_pairs_hook=object_pairs)
    except (ValueError, RecursionError):
        result = None
    if not isinstance(result, dict):
        raise LLMProviderError('服务商必须返回有效的 JSON 对象。')

    # Check decoded values as well as the wire text: JSON escapes can hide a key.
    pending: list[Any] = [result]
    while pending:
        value = pending.pop()
        if isinstance(value, str):
            _reject_key_echo(key, value)
        elif isinstance(value, dict):
            pending.extend(value)
            pending.extend(value.values())
        elif isinstance(value, list):
            pending.extend(value)
    return result


class StructuredLLMCaller:
    """Non-streaming structured completions using the provider client's transport policy."""

    def __init__(self, client: MultiProviderClient):
        self._provider_client = client

    def complete_structured_json(
        self,
        provider: ProviderConfig | Mapping[str, Any],
        model: str,
        *,
        system_prompt: str,
        user_payload: Any,
        json_schema: dict[str, Any] | None = None,
        temperature: float = 0.1,
        max_tokens: int = 1024,
        timeout: float = 45.0,
    ) -> dict[str, Any]:
        """Return a JSON object; an optional schema is a prompt hint, not a validator."""
        cfg = ProviderConfig.coerce(provider)
        key = cfg.api_key.strip()
        try:
            # normalize_base_url applies the shared SSRF and endpoint validation.
            base_url = normalize_base_url(cfg.base_url)
            user_text = user_payload if isinstance(user_payload, str) else _encode_prompt_data(user_payload)
            # Keep the common response_format even when a schema hint is supplied.
            if json_schema is not None:
                system_prompt += '\nJSON schema for the reply: ' + _encode_prompt_data(json_schema)
            payload = {
                'model': model,
                'messages': [
                    {'role': 'system', 'content': system_prompt},
                    {'role': 'user', 'content': user_text},
                ],
                'temperature': temperature,
                'max_tokens': max_tokens,
                'stream': False,
                'response_format': {'type': 'json_object'},
            }
            bases = _candidate_bases(base_url)
            headers = self._provider_client._headers(key)
            content = None
            with self._provider_client._client(base_url, timeout=timeout) as client:
                for idx, candidate in enumerate(bases):
                    has_next = idx + 1 < len(bases)
                    url = f'{candidate}/chat/completions'
                    req_payload = dict(payload)
                    response = client.post(url, headers=headers, json=req_payload)
                    if has_next and _should_retry_v1(response):
                        continue
                    if (_is_loopback(base_url) and response.status_code in {400, 422}
                            and b'response_format' in response.content[:_ERROR_PREFIX_BYTES].lower()):
                        del req_payload['response_format']
                        response = client.post(url, headers=headers, json=req_payload)
                    if not response.is_success:
                        # Do not expose a provider's body, headers, or request URL.
                        raise LLMProviderError(f'结构化请求失败（HTTP {response.status_code}）。')
                    try:
                        content = response.json()['choices'][0]['message']['content']
                    except (ValueError, KeyError, IndexError, TypeError, RecursionError):
                        if has_next:
                            continue
                        content = None
                    break
            return _parse_object(content, key)
        except LLMProviderError:
            raise
        except Exception as exc:
            safe_message = redact_secrets(str(exc), [key])
            if not safe_message or (key and key in safe_message):
                safe_message = '结构化请求失败。'
        # Drop the original exception, which may retain the authenticated request.
        raise LLMProviderError(safe_message)
