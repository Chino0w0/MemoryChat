"""兼容本机模型和 DeepSeek 官方 Chat Completions，不切换到其他服务。"""
from __future__ import annotations

import ipaddress
import re
from dataclasses import dataclass, field
from urllib.parse import urlsplit

import httpx

DEEPSEEK_URL = 'https://api.deepseek.com'
DEEPSEEK_MODEL = 'deepseek-v4-pro'
DEEPSEEK_EFFORT = 'high'
_DEEPSEEK_MAX_TOKENS = 16384  # 推理和最终正文共享预算，不能沿用本机短回复上限。
_LOCAL_ADDRESS_ERROR = '模型地址请填写本机 localhost 或回环 IP 的 /v1 接口。'
_PROVIDER_ADDRESS_ERROR = '仅支持 DeepSeek 官方 HTTPS 地址或本机回环模型接口。'


class LocalModelError(RuntimeError):
    pass


def local_url(address: str) -> str:
    address = address.strip()
    try:
        if any(ch.isspace() or ord(ch) < 32 or ord(ch) == 127 or ch in ('\\', '?', '#') for ch in address):
            raise ValueError
        parts = urlsplit(address.rstrip('/'))
        host = parts.hostname or ''
        ip = ipaddress.ip_address('127.0.0.1' if host == 'localhost' else host)
        port = parts.port
        if (ip.is_loopback and parts.scheme in ('http', 'https') and port != 0
                and parts.path in ('', '/v1')
                and re.fullmatch(r'(?:localhost|[0-9.]+|\[[0-9a-f:.]+\])(?::[0-9]+)?', parts.netloc, re.I)):
            hp = f'[{ip.compressed}]' if ip.version == 6 else ip.compressed
            return f'{parts.scheme}://{hp}' + (f':{port}' if port else '') + '/v1'
    except ValueError:
        pass
    raise ValueError(_LOCAL_ADDRESS_ERROR)


def provider_url(address: str) -> str:
    candidate = address.strip()
    if candidate in (DEEPSEEK_URL, DEEPSEEK_URL + '/', DEEPSEEK_URL + '/v1', DEEPSEEK_URL + '/v1/'):
        return DEEPSEEK_URL
    try:
        return local_url(candidate)
    except ValueError:
        pass
    raise ValueError(_PROVIDER_ADDRESS_ERROR)


def _headers(url: str, api_key: str) -> dict[str, str]:
    if url != DEEPSEEK_URL:
        return {}
    key = api_key.strip() if isinstance(api_key, str) else ''
    # 不让非法 header 落到 HTTP 库的异常（其中可能包含 header 原值）。
    if not key or any(not 33 <= ord(ch) <= 126 for ch in key):
        raise LocalModelError('请提供有效的 DeepSeek API Key。')
    return {'Authorization': f'Bearer {key}'}


def _detail(err: httpx.HTTPError, *, deepseek: bool) -> str:
    if isinstance(err, httpx.TimeoutException):
        return ('DeepSeek 请求超时；请减短输入后重试。' if deepseek
                else '本地模型超时；请减短输入或确认模型已加载。')
    if isinstance(err, httpx.HTTPStatusError):
        status = err.response.status_code
        if deepseek:
            if status in (401, 403):
                return 'DeepSeek 未授权；请检查 API Key 和权限。'
            return f'DeepSeek 返回 HTTP {status}；请检查服务、配额和模型设置。'
        if status == 400:
            return '本地模型未接受输入；请检查模型名称、上下文窗口与输出格式。'
        return f'本地模型返回 HTTP {status}；请检查服务和所选模型。'
    if deepseek:
        return '连接不到 DeepSeek 官方接口，请检查网络后重试。'
    return '连接不到本地模型，请先启动模型服务，再到设置中测试。'


def available_models(address: str, *, api_key: str = '',
                     transport: httpx.BaseTransport | None = None) -> list[str]:
    url = provider_url(address)
    headers = _headers(url, api_key)
    deepseek = url == DEEPSEEK_URL
    try:
        with httpx.Client(timeout=4.0, trust_env=False, follow_redirects=False, transport=transport) as c:
            resp = c.get(url + '/models', headers=headers)
            resp.raise_for_status()
            data = resp.json()['data']
            if not isinstance(data, list):
                raise ValueError
            ids = [item['id'] for item in data if isinstance(item, dict) and isinstance(item.get('id'), str) and item['id']]
            # 异常上游可能把 Authorization 混在“成功”的响应中，同样不能回显给浏览器。
            return [name for name in ids if not deepseek or api_key.strip() not in name]
    except httpx.HTTPError as err:
        error = _detail(err, deepseek=deepseek)
    except (ValueError, KeyError, TypeError):
        error = '模型接口没有返回可识别的模型列表。'
    # 不保留包含 URL、Authorization 或上游响应的 HTTP 异常对象。
    raise LocalModelError(error)


@dataclass(frozen=True)
class BoundModel:
    base_url: str = field(repr=False)
    model: str = field(repr=False)
    api_key: str = field(default='', repr=False, compare=False)
    transport: httpx.BaseTransport | None = field(default=None, repr=False, compare=False)

    def complete(self, messages: list[dict], *, json_mode: bool = False) -> str:
        url = provider_url(self.base_url)
        deepseek = url == DEEPSEEK_URL
        headers = _headers(url, self.api_key)
        if deepseek and self.model != DEEPSEEK_MODEL:
            raise LocalModelError('实验版 DeepSeek 配置仅支持 deepseek-v4-pro。')
        payload: dict = {'model': self.model, 'messages': messages, 'stream': False}
        if deepseek:
            payload.update(thinking={'type': 'enabled'}, reasoning_effort=DEEPSEEK_EFFORT,
                           max_tokens=_DEEPSEEK_MAX_TOKENS)
        else:
            payload.update(temperature=0.1 if json_mode else 0.55,
                           max_tokens=512 if json_mode else 1024)
        if json_mode:
            payload['response_format'] = {'type': 'json_object'}
        try:
            with httpx.Client(timeout=httpx.Timeout(240.0, connect=4.0), trust_env=False,
                              follow_redirects=False, transport=self.transport) as c:
                resp = c.post(url + '/chat/completions', json=payload, headers=headers)
                # 只兼容本机明确不支持 response_format 的旧服务；云端不降级或重试。
                if (not deepseek and json_mode and resp.status_code in (400, 422)
                        and 'response_format' in resp.text[:2000].lower()):
                    payload.pop('response_format')
                    resp = c.post(url + '/chat/completions', json=payload, headers=headers)
                resp.raise_for_status()
                choice = resp.json()['choices'][0]
                value = choice['message']['content']
                if not isinstance(value, str) or not value.strip():
                    raise ValueError
                if deepseek and self.api_key.strip() in value:
                    error = 'DeepSeek 返回了不应公开的认证信息，本轮没有写入。'
                elif deepseek and choice.get('finish_reason') == 'length':
                    error = 'DeepSeek 回复已达到输出上限，本轮没有写入。'
                else:
                    return value.strip()
        except httpx.HTTPError as err:
            error = _detail(err, deepseek=deepseek)
        except (ValueError, KeyError, IndexError, TypeError):
            error = '模型返回了空回复或无法识别的格式，本轮没有写入。'
        raise LocalModelError(error)
