"""服务商测试使用内存传输，任何地址均不会真的连接。"""
import json

import httpx
import pytest
from fastapi.testclient import TestClient

from llm.provider import LLMProviderError, MultiProviderClient
from main import create_app


def test_retest_saved_target_and_never_carry_a_key_to_a_new_address(tmp_path):
    sent = []
    def remote(req):
        sent.append((req.url.host, bool(req.headers.get('Authorization'))))
        return httpx.Response(200, json={'data': [{'id': 'sample'}]})
    app = create_app(db_path=tmp_path / 'demo.db', use_bge_if_cached=False, llm_transport=httpx.MockTransport(remote))
    cfg = dict(id='fixture', name='fixture', models=['sample'], base_url='https://old.example/v1')
    with TestClient(app) as client:
        assert client.post('/api/providers', json={**cfg, 'api_key': 'synthetic-demo-key'}).is_success
        for addr in [cfg['base_url'] + '/', 'https://new.example/v1']:
            assert client.post('/api/providers/test', json={'provider_id': cfg['id'], 'base_url': addr}).is_success
        changed = client.post('/api/providers', json={**cfg, 'base_url':'https://new.example/v1'})
        assert changed.is_success and not changed.json()['has_key']
    assert sent == [('old.example', True), ('new.example', False)]


def test_chat_only_fallback_is_one_request_to_same_target_and_not_for_auth_errors():
    cfg = {'base_url':'https://chosen.example/v1', 'models':['test']}
    seen = []
    def no_tools(req):
        body = json.loads(req.content)
        seen.append((str(req.url), body['model'], 'tools' in body))
        if 'tools' in body:
            return httpx.Response(400, json={'error': {'param':'tools', 'code':'unsupported_parameter'}})
        return httpx.Response(200, json={'choices':[{'message':{'content':'仅聊天'}}]})
    c = MultiProviderClient(transport=httpx.MockTransport(no_tools))
    assert ''.join(c.stream_chat(cfg, 'test', [{'role':'user', 'content':'普通问题'}], tools=[{}])) == '仅聊天'
    assert len(seen) == 2 and seen[0][:2] == seen[1][:2] and [v[-1] for v in seen] == [True, False]
    calls = []
    def unauthorized(req):
        calls.append(1)
        return httpx.Response(401)
    with pytest.raises(LLMProviderError):
        list(MultiProviderClient(transport=httpx.MockTransport(unauthorized)).stream_chat(cfg, 'test', [], tools=[{}]))
    assert calls == [1]


def test_unfinished_upstream_stream_is_not_a_success():
    transport = httpx.MockTransport(lambda _: httpx.Response(200, headers={'content-type':'text/event-stream'},
        text='data: {"choices":[{"delta":{"content":"partial"}}]}\n\n'))
    with pytest.raises(LLMProviderError, match='结束前断开'):
        list(MultiProviderClient(transport=transport).stream_chat({'base_url':'https://chosen.example/v1'}, 'test', []))


def test_product_does_not_train_a_replacement_when_selected_gate_is_missing(tmp_path, monkeypatch):
    from ml.memory_gate import MemoryGateClassifier
    def unexpected_fit(*args):
        pytest.fail('产品启动不应把示例句训练成用户的记忆模型')
    monkeypatch.setattr(MemoryGateClassifier, 'fit', unexpected_fit)
    app = create_app(db_path=tmp_path / 'missing.db', gate_model_path=tmp_path / 'missing.joblib', use_bge_if_cached=False)
    with TestClient(app) as client:
        health = client.get('/api/health').json()
        assert health['memory_gate'] == {'available': False}
        assert client.post('/api/memories', json={'layer': 'profile', 'content': '手动添加仍可用'}).is_success


def test_bare_origin_spa_relay_falls_back_to_v1_for_models_chat_stream_and_json():
    seen = []

    def relay(req: httpx.Request) -> httpx.Response:
        seen.append((req.method, req.url.path))
        if req.url.path in ('/models', '/chat/completions'):
            return httpx.Response(200, headers={'content-type': 'text/html; charset=utf-8'}, text='<!doctype html><html></html>')
        if req.url.path == '/v1/models':
            return httpx.Response(200, json={'data': [{'id': 'gpt-4o'}, {'id': 'claude-3-7-sonnet'}]})
        if req.url.path == '/v1/chat/completions':
            body = json.loads(req.content)
            if body.get('stream'):
                sse = 'data: {"choices":[{"delta":{"content":"来自中转站"}}]}\n\ndata: [DONE]\n\n'
                return httpx.Response(200, headers={'content-type': 'text/event-stream'}, text=sse)
            return httpx.Response(200, json={'choices': [{'message': {'content': '{"ok": true}'}}]})
        return httpx.Response(404)

    client = MultiProviderClient(transport=httpx.MockTransport(relay))
    cfg = {'base_url': 'https://relay.example', 'api_key': 'sk-relay'}
    assert client.test_connection('https://relay.example', 'sk-relay', probe_mode='models').models == ['gpt-4o', 'claude-3-7-sonnet']
    assert client.test_connection('https://relay.example', 'sk-relay', probe_mode='chat', model='gpt-4o').ok is True
    assert ''.join(client.stream_chat(cfg, 'gpt-4o', [{'role': 'user', 'content': '你好'}])) == '来自中转站'
    assert client.complete_json(cfg, 'gpt-4o', 'sys', 'usr') == {'ok': True}
    assert seen == [
        ('GET', '/models'), ('GET', '/v1/models'),
        ('POST', '/chat/completions'), ('POST', '/v1/chat/completions'),
        ('POST', '/chat/completions'), ('POST', '/v1/chat/completions'),
        ('POST', '/chat/completions'), ('POST', '/v1/chat/completions'),
    ]


def test_direct_bare_origin_and_auth_errors_and_explicit_paths_never_extra_retry():
    direct_seen = []
    def direct(req: httpx.Request) -> httpx.Response:
        direct_seen.append(req.url.path)
        return httpx.Response(200, headers={'content-type': 'text/plain'}, text=json.dumps({'data': [{'id': 'deepseek-chat'}]}))
    assert MultiProviderClient(transport=httpx.MockTransport(direct)).test_connection('https://api.deepseek.com').models == ['deepseek-chat']
    assert direct_seen == ['/models']

    auth_seen = []
    def auth_fail(req: httpx.Request) -> httpx.Response:
        auth_seen.append(req.url.path)
        return httpx.Response(401, headers={'content-type': 'text/html'}, text='<html>Unauthorized</html>')
    with pytest.raises(LLMProviderError):
        MultiProviderClient(transport=httpx.MockTransport(auth_fail)).test_connection('https://relay.example')
    assert auth_seen == ['/models']

    prefixed_seen = []
    def prefixed_404(req: httpx.Request) -> httpx.Response:
        prefixed_seen.append(req.url.path)
        return httpx.Response(404, text='not found')
    with pytest.raises(LLMProviderError):
        MultiProviderClient(transport=httpx.MockTransport(prefixed_404)).test_connection('https://relay.example/v1')
    assert prefixed_seen == ['/v1/models']
