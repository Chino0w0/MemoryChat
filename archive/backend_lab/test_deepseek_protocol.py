"""只验请求边界及协议，不访问网络、不启动模型。"""
import json
import traceback

import httpx
import pytest

from lab.model import (
    DEEPSEEK_EFFORT,
    DEEPSEEK_MODEL,
    DEEPSEEK_URL,
    BoundModel,
    LocalModelError,
    available_models,
    local_url,
    provider_url,
)

_KEY = 'fake-test-key-do-not-use'
_MESSAGES = [{'role': 'user', 'content': '请返回 JSON。'}]


def _reply(content, *, reason='stop'):
    return httpx.Response(200, json={'choices': [{'finish_reason': reason, 'message': {
        'content': content, 'reasoning_content': '不应返回这段推理',
    }}]})


@pytest.mark.parametrize('suffix', ['', '/', '/v1', '/v1/'])
def test_only_canonical_official_base(suffix):
    assert DEEPSEEK_URL == 'https://api.deepseek.com'
    assert provider_url(DEEPSEEK_URL + suffix) == DEEPSEEK_URL
    with pytest.raises(ValueError):
        local_url(DEEPSEEK_URL + suffix)


@pytest.mark.parametrize('json_mode', [False, True])
def test_official_chat_protocol_and_final_content(json_mode, caplog):
    caplog.set_level('DEBUG')
    seen = []
    def handler(request):
        seen.append(request)
        assert request.method == 'POST'
        assert str(request.url) == 'https://api.deepseek.com/chat/completions'
        assert request.headers['Authorization'] == 'Bearer ' + _KEY
        assert _KEY not in request.content.decode()
        payload = json.loads(request.content)
        assert payload['model'] == DEEPSEEK_MODEL == 'deepseek-v4-pro'
        assert payload['reasoning_effort'] == DEEPSEEK_EFFORT == 'high'
        assert payload['thinking'] == {'type': 'enabled'}
        assert payload['max_tokens'] >= 8192
        assert payload['messages'] == _MESSAGES and payload['stream'] is False
        assert 'temperature' not in payload
        assert payload.get('response_format') == ({'type': 'json_object'} if json_mode else None)
        return _reply(' {"ok":true} ')

    model = BoundModel(DEEPSEEK_URL + '/v1/', DEEPSEEK_MODEL, api_key=_KEY,
                       transport=httpx.MockTransport(handler))
    assert model.complete(_MESSAGES, json_mode=json_mode) == '{"ok":true}'
    assert len(seen) == 1
    assert _KEY not in repr(model) and _KEY not in caplog.text


def test_official_models_protocol():
    def handler(request):
        assert request.method == 'GET'
        assert str(request.url) == 'https://api.deepseek.com/models'
        assert request.headers['Authorization'] == 'Bearer ' + _KEY
        return httpx.Response(200, json={'data': [{'id': DEEPSEEK_MODEL}, {'id': ''}, None]})
    assert available_models(DEEPSEEK_URL, api_key=_KEY,
                            transport=httpx.MockTransport(handler)) == [DEEPSEEK_MODEL]


@pytest.mark.parametrize('address', [
    'http://api.deepseek.com', 'https://api.deepseek.com:443',
    'https://api.deepseek.com.attacker.invalid', 'https://attacker.invalid@api.deepseek.com',
    'https://api.deepseek.com@attacker.invalid', 'https://api.deepseek.com.',
    'https://api.deepseek.com/v1/models', 'https://api.deepseek.com/v1?',
    'https://api.deepseek.com/v1#', 'https://api.deepseek.com/%76%31',
    'https://api.deepseek.com\\@attacker.invalid', 'https://api.deepseek.com\n.attacker.invalid',
    'https://api.deepseek.com//', 'https://api.deepseek.com/v1/../', 'https://api.deepseek.com%2f',
    'http://192.168.1.5:8000/v1', 'http://[::1]attacker.invalid/v1',
    f'https://{_KEY}@api.deepseek.com',
])
def test_invalid_address_never_reaches_transport(address):
    transport = httpx.MockTransport(lambda _: pytest.fail('不应发出请求'))
    model = BoundModel(address, DEEPSEEK_MODEL, api_key=_KEY, transport=transport)
    for call in (lambda: model.complete(_MESSAGES),
                 lambda: available_models(address, api_key=_KEY, transport=transport)):
        with pytest.raises(ValueError) as raised:
            call()
        assert _KEY not in str(raised.value) and _KEY not in repr(model)


@pytest.mark.parametrize('key', ['', '  ', _KEY + '\nInjected: yes', '中文'])
def test_missing_or_invalid_key_never_reaches_transport(key):
    transport = httpx.MockTransport(lambda _: pytest.fail('不应发出请求'))
    with pytest.raises(LocalModelError, match='API Key'):
        BoundModel(DEEPSEEK_URL, DEEPSEEK_MODEL, api_key=key, transport=transport).complete(_MESSAGES)
    with pytest.raises(LocalModelError, match='API Key'):
        available_models(DEEPSEEK_URL, api_key=key, transport=transport)


def test_official_client_rejects_other_model_without_request():
    transport = httpx.MockTransport(lambda _: pytest.fail('不应发出请求'))
    with pytest.raises(LocalModelError, match='deepseek-v4-pro'):
        BoundModel(DEEPSEEK_URL, 'other', api_key=_KEY, transport=transport).complete(_MESSAGES)


@pytest.mark.parametrize('probe', [False, True])
@pytest.mark.parametrize('failure', ['redirect', 'bad_json', 'unauthorized', 'timeout', 'network'])
def test_safe_failures_no_follow_or_fallback(probe, failure, caplog):
    caplog.set_level('DEBUG')
    seen = []
    def handler(request):
        seen.append(str(request.url))
        if failure == 'redirect':
            return httpx.Response(302, headers={'Location': 'https://attacker.invalid/' + _KEY})
        if failure == 'bad_json':
            return httpx.Response(200, content=_KEY)
        if failure == 'unauthorized':
            return httpx.Response(401, text=_KEY)
        if failure == 'timeout':
            raise httpx.ReadTimeout(_KEY, request=request)
        raise httpx.ConnectError(_KEY, request=request)

    transport = httpx.MockTransport(handler)
    with pytest.raises(LocalModelError) as raised:
        if probe:
            available_models(DEEPSEEK_URL, api_key=_KEY, transport=transport)
        else:
            BoundModel(DEEPSEEK_URL, DEEPSEEK_MODEL, api_key=_KEY, transport=transport).complete(_MESSAGES)
    assert seen == [DEEPSEEK_URL + ('/models' if probe else '/chat/completions')]
    assert raised.value.__context__ is None and raised.value.__cause__ is None
    assert _KEY not in ''.join(traceback.format_exception(raised.value))
    assert _KEY not in caplog.text


@pytest.mark.parametrize(('content', 'reason'), [(None, 'stop'), ('', 'stop'), ('未完成的正文', 'length')])
def test_does_not_return_reasoning_or_truncated_final_content(content, reason):
    transport = httpx.MockTransport(lambda _: _reply(content, reason=reason))
    with pytest.raises(LocalModelError):
        BoundModel(DEEPSEEK_URL, DEEPSEEK_MODEL, api_key=_KEY, transport=transport).complete(_MESSAGES)


def test_loopback_ignores_api_key_and_preserves_json_compatibility():
    calls = []
    def handler(request):
        assert request.url.host == '127.0.0.1'
        assert 'Authorization' not in request.headers
        if request.method == 'GET':
            assert str(request.url) == 'http://127.0.0.1:1234/v1/models'
            return httpx.Response(200, json={'data': [{'id': 'local'}]})
        assert str(request.url) == 'http://127.0.0.1:1234/v1/chat/completions'
        payload = json.loads(request.content)
        assert 'thinking' not in payload and 'reasoning_effort' not in payload
        calls.append(payload)
        if len(calls) == 1:
            return httpx.Response(400, text='unsupported response_format')
        return _reply('{"ok":true}')

    address = 'http://localhost:1234/'
    transport = httpx.MockTransport(handler)
    assert available_models(address, api_key=_KEY, transport=transport) == ['local']
    model = BoundModel(address, 'local', api_key=_KEY, transport=transport)
    assert model.complete(_MESSAGES, json_mode=True) == '{"ok":true}'
    assert calls[0]['response_format'] == {'type': 'json_object'}
    assert 'response_format' not in calls[1]
    assert provider_url('http://[::1]:1234/v1/') == 'http://[::1]:1234/v1'
