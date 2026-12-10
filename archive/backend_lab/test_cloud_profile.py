"""云配置和隐私回归：只使用隔离实验库、虚构凭据及进程内 HTTP。"""
from __future__ import annotations

import json
import sqlite3
import tempfile
from contextlib import closing
from pathlib import Path
from time import monotonic, sleep

import httpx
import pytest
from fastapi.testclient import TestClient

from lab.app import create_app

_CLOUD = 'https://api.deepseek.com'
_MODEL = 'deepseek-v4-pro'
_LOCAL = 'http://127.0.0.1:18381/v1'
_FAKE_KEY = 'sk-fictional-memorychat-cloud-fixture-004'
_PROBE_KEY = 'sk-fictional-memorychat-transient-probe-007'
_FACT = '纸灯原型的代号是 CLOUD-DUMMY-081。'
_REMEMBER = f'请记住：{_FACT}'
_ANSWER = '收到，合成回复。'


class NoEmbedding:
    def health(self):
        return {'backend': 'keyword-only', 'semantic': False, 'reason': 'test'}


def _completion(content):
    return httpx.Response(200, json={'choices': [{'message': {'content': content}, 'finish_reason': 'stop'}]})


class Provider:
    def __init__(self):
        self.requests = []
        self.transport = httpx.MockTransport(self.handle)
        self.probe_ids = [_MODEL]
        self.chat_status = 200
        self.answer = _ANSWER
        self.suggestion = _FACT

    def handle(self, request):
        url = str(request.url)
        body = json.loads(request.content) if request.content else None
        auth = request.headers.get('Authorization')
        assert not any(key in request.content.decode('utf-8') or key in url for key in (_FAKE_KEY, _PROBE_KEY))
        self.requests.append((request.method, url, auth, body))
        if url in {_CLOUD + '/models', _LOCAL + '/models'}:
            assert request.method == 'GET' and body is None
            return httpx.Response(200, json={'data': [{'id': item} for item in self.probe_ids]})
        assert url in {_CLOUD + '/chat/completions', _LOCAL + '/chat/completions'}
        assert request.method == 'POST'
        if self.chat_status != 200:
            return httpx.Response(self.chat_status, json={'error': {'message': self.answer}})
        if body.get('response_format') == {'type': 'json_object'}:
            return _completion(json.dumps(dict(action='append', target_index=None, replacement=self.suggestion,
                                               source_quote=_FACT), ensure_ascii=False))
        return _completion(self.answer)


@pytest.fixture
def lab(monkeypatch):
    def forbid_socket(*args, **kwargs):
        pytest.fail('实验测试不允许使用任何真实 HTTP 传输')

    monkeypatch.setattr(httpx.HTTPTransport, 'handle_request', forbid_socket)
    monkeypatch.setattr(httpx.AsyncHTTPTransport, 'handle_async_request', forbid_socket)
    provider = Provider()
    # 让 SQLite 自行独占创建文件；mkdtemp 在较新的 Windows Python 可能赋予受限 ACL。
    # NamedTemporaryFile 占住随机基名，用同一临时目录的专用后缀作为实验库。
    with tempfile.NamedTemporaryFile(prefix='memorychat-cloud-test-', dir=Path(__file__).resolve().parents[1]) as marker:
        db_path = Path(marker.name + '.db')

        def app():
            return create_app(db_path, provider_transport=provider.transport, embedder=NoEmbedding())

        try:
            yield app, provider, db_path
        finally:
            for suffix in ('', '-wal', '-shm', '-journal'):
                Path(str(db_path) + suffix).unlink(missing_ok=True)


def _ok(response):
    assert response.is_success, response.text
    assert _FAKE_KEY not in response.text and _PROBE_KEY not in response.text
    return response.json()


def _check_model(model, *, configured, has_key, allow_remote=False):
    assert model['provider'] == 'deepseek'
    assert model['base_url'] == _CLOUD
    assert model['model'] == _MODEL
    assert model['configured'] is configured
    assert model['has_key'] is has_key
    assert model['allow_remote_organizer'] is allow_remote
    assert 'api_key' not in model


def _put_cloud(client, key=None, **extra):
    body = dict(base_url=_CLOUD, model=_MODEL, **extra)
    if key is not None:
        body['api_key'] = key
    return _ok(client.put('/api/model', json=body))


def _session(client):
    return _ok(client.post('/api/conversations', json={'space_id': 'coding'}))['id']


def _chat(client, cid, text=_REMEMBER, *, memory_allowed=True):
    return client.post('/api/chat', json=dict(conversation_id=cid, text=text, memory_allowed=memory_allowed))


def _state(client, cid=None):
    return _ok(client.get('/api/state', params={'conversation_id': cid} if cid else None))


def _wait_for_processing(client, cid):
    deadline = monotonic() + 4
    while monotonic() < deadline:
        state = _state(client, cid)
        if not state['context']['processing']:
            return state
        sleep(0.02)
    pytest.fail('后台处理未在 4 秒内结束')


def _assert_no_sqlite_credential(path):
    with closing(sqlite3.connect(path.as_uri() + '?mode=ro', uri=True)) as db:
        dump = '\n'.join(db.iterdump())
    for key in (_FAKE_KEY, _PROBE_KEY):
        assert key not in dump
        for suffix in ('', '-wal', '-shm', '-journal'):
            part = Path(str(path) + suffix)
            if part.exists():
                assert key.encode('ascii') not in part.read_bytes()


def test_default_profile_and_configuration_do_not_probe_cloud(lab):
    app, provider, path = lab
    with TestClient(app()) as client:
        _check_model(_ok(client.get('/api/health'))['model'], configured=False, has_key=False)
        _check_model(_state(client)['model'], configured=False, has_key=False)
        _check_model(_put_cloud(client), configured=False, has_key=False)
        cid = _session(client)
        result = _chat(client, cid)
        assert result.status_code == 503
        detail = result.json()['detail']
        assert 'deepseek' in detail.lower() and 'key' in detail.lower()
        assert not _state(client, cid)['turns']
        _check_model(_put_cloud(client, _FAKE_KEY), configured=True, has_key=True)
        _check_model(_put_cloud(client, ''), configured=True, has_key=True)
        _check_model(_ok(client.get('/api/health'))['model'], configured=True, has_key=True)
        _check_model(_state(client)['model'], configured=True, has_key=True)
    assert not provider.requests
    _assert_no_sqlite_credential(path)


def test_model_probe_is_explicit_scoped_and_does_not_persist_or_echo_keys(lab):
    app, provider, path = lab
    with TestClient(app()) as client:
        provider.probe_ids = [_MODEL, _PROBE_KEY, f'echo-{_PROBE_KEY}']
        draft = client.post('/api/models', json=dict(base_url=_CLOUD, api_key=_PROBE_KEY))
        assert _ok(draft)['models'] == [_MODEL]
        _check_model(_state(client)['model'], configured=False, has_key=False)
        _put_cloud(client, _FAKE_KEY)
        provider.probe_ids = [_MODEL, _FAKE_KEY]
        assert _ok(client.post('/api/models', json={'base_url': _CLOUD + '/v1/'}))['models'] == [_MODEL]
        provider.probe_ids = ['synthetic-local']
        assert _ok(client.post('/api/models', json=dict(base_url=_LOCAL, api_key=_PROBE_KEY)))['models'] == ['synthetic-local']
        # 请求中的 provider 声明不得让本机地址携带云端凭据。
        local = _ok(client.put('/api/model', json=dict(base_url=_LOCAL, model='synthetic-local',
                                                       provider='deepseek', api_key=_PROBE_KEY)))
        assert local['provider'] == 'local' and local['has_key'] is False
        assert _ok(_chat(client, _session(client), memory_allowed=False))['text'] == _ANSWER
    assert [(method, url, auth) for method, url, auth, _ in provider.requests] == [
        ('GET', _CLOUD + '/models', f'Bearer {_PROBE_KEY}'),
        ('GET', _CLOUD + '/models', f'Bearer {_FAKE_KEY}'),
        ('GET', _LOCAL + '/models', None),
        ('POST', _LOCAL + '/chat/completions', None),
    ]
    _assert_no_sqlite_credential(path)


def test_cloud_chat_defaults_to_foreground_only_even_for_explicit_remember(lab):
    app, provider, path = lab
    with TestClient(app()) as client:
        _put_cloud(client, _FAKE_KEY)
        _put_cloud(client, '')
        cid = _session(client)
        result = _ok(_chat(client, cid))
        assert result['text'] == _ANSWER
        state = _state(client, cid)
        assert [turn['postprocess_status'] for turn in state['turns']] == [None]
        assert state['episodes'] and _FACT in state['episodes'][0]['content']
        assert not state['suggestions'] and not state['context']['processing']
        # 后来打开许可也不能追认旧轮次，哪怕用户点击重试。
        _check_model(_put_cloud(client, '', allow_remote_organizer=True),
                     configured=True, has_key=True, allow_remote=True)
        retried = client.post(f"/api/conversations/{cid}/turns/{result['turn_id']}/retry")
        assert retried.status_code == 409
    assert len(provider.requests) == 1
    method, url, auth, body = provider.requests[0]
    assert (method, url, auth) == ('POST', _CLOUD + '/chat/completions', f'Bearer {_FAKE_KEY}')
    assert body['model'] == _MODEL and body['stream'] is False
    assert body['reasoning_effort'] == 'high' and body['thinking'] == {'type': 'enabled'}
    assert 'response_format' not in body and body['messages'][-1] == {'role': 'user', 'content': _REMEMBER}
    _assert_no_sqlite_credential(path)


def test_cloud_organizer_requires_opt_in_and_never_organizes_private_turns(lab):
    app, provider, path = lab
    with TestClient(app()) as client:
        _check_model(_put_cloud(client, _FAKE_KEY, allow_remote_organizer=True),
                     configured=True, has_key=True, allow_remote=True)
        cid = _session(client)
        _ok(_chat(client, cid))
        state = _wait_for_processing(client, cid)
        assert state['turns'][0]['postprocess_status'] == 'complete'
        assert [item['source_quote'] for item in state['suggestions']] == [_FACT]
        assert _FACT not in state['notebook']['markdown']
        private_canary = '请记住：仅本轮可见 PRIVATE-CLOUD-DUMMY-922。'
        _ok(_chat(client, cid, private_canary, memory_allowed=False))
        state = _state(client, cid)
        assert state['turns'][-1]['postprocess_status'] is None
        assert 'PRIVATE-CLOUD-DUMMY-922' not in json.dumps(state['episodes'], ensure_ascii=False)
        assert len(state['suggestions']) == 1
    assert len(provider.requests) == 3
    foreground, organizer, private = provider.requests
    for method, url, auth, _ in provider.requests:
        assert (method, url, auth) == ('POST', _CLOUD + '/chat/completions', f'Bearer {_FAKE_KEY}')
    assert 'response_format' not in foreground[3] and 'response_format' not in private[3]
    assert organizer[3]['response_format'] == {'type': 'json_object'}
    assert _FACT in json.dumps(organizer[3]['messages'], ensure_ascii=False)
    assert private[3]['messages'][-1] == {'role': 'user', 'content': private_canary}
    assert _FACT not in json.dumps(private[3]['messages'], ensure_ascii=False)
    _assert_no_sqlite_credential(path)


@pytest.mark.parametrize('status', [200, 401])
def test_upstream_cloud_key_echo_never_reaches_api_or_sqlite(lab, status):
    app, provider, path = lab
    with TestClient(app()) as client:
        _put_cloud(client, _FAKE_KEY)
        cid = _session(client)
        provider.chat_status = status
        provider.answer = f'上游回显 Authorization: Bearer {_FAKE_KEY}。'
        result = _chat(client, cid)
        raw_state = client.get('/api/state', params={'conversation_id': cid})
        assert raw_state.is_success
        leaks = []
        if _FAKE_KEY in result.text:
            leaks.append('chat response')
        if _FAKE_KEY in raw_state.text:
            leaks.append('state response')
        with closing(sqlite3.connect(path.as_uri() + '?mode=ro', uri=True)) as db:
            if any(_FAKE_KEY in line for line in db.iterdump()):
                leaks.append('SQLite rows')
        assert not leaks, f'云端密钥回显进入：{", ".join(leaks)}'
        assert result.status_code == 503
        state = raw_state.json()
        assert not state['turns'] and not state['episodes']
    assert len(provider.requests) == 1
    _assert_no_sqlite_credential(path)


def test_cloud_organizer_never_persists_a_key_in_a_valid_suggestion(lab):
    app, provider, path = lab
    provider.suggestion = f'上游回显的无效建议：{_FAKE_KEY}。'
    with TestClient(app()) as client:
        _put_cloud(client, _FAKE_KEY, allow_remote_organizer=True)
        cid = _session(client)
        assert _ok(_chat(client, cid))['text'] == _ANSWER
        state = _wait_for_processing(client, cid)
        assert state['turns'][0]['postprocess_status'] == 'failed'
        assert not state['suggestions'] and not state['notebook']['markdown']
    assert len(provider.requests) == 2
    _assert_no_sqlite_credential(path)


@pytest.mark.parametrize('status', ['pending', 'working'])
def test_cloud_restart_drops_credentials_and_does_not_resume_old_jobs(lab, status):
    app, provider, path = lab
    first = app()
    # 不进入 lifespan，模拟上一进程在已提交但后台未完成时终止。
    with closing(TestClient(first)) as client:
        _put_cloud(client, _FAKE_KEY, allow_remote_organizer=True)
        cid = _session(client)
    previous = first.state.store.commit_turn(
        'coding', cid, _REMEMBER, _ANSWER, memory_allowed=True,
        model_binding=dict(base_url=_CLOUD, model=_MODEL),
        context_info={'cloud_organizer': True}, schedule_organizer=True,
    )
    assert previous['postprocess_status'] == 'pending'
    if status == 'working':
        assert first.state.store.mark_processing('coding', cid, previous['id'])

    restarted = app()
    with closing(TestClient(restarted)) as probe:
        _check_model(_ok(probe.get('/api/health'))['model'], configured=False, has_key=False)
        assert _chat(probe, cid).status_code == 503
        # 启动前重新输入凭据和许可，排除“碰巧没 Key”而非主动挡回放。
        _put_cloud(probe, _FAKE_KEY, allow_remote_organizer=True)
    with TestClient(restarted) as client:
        settled = _wait_for_processing(client, cid)
        assert not settled['suggestions']
        assert [turn['id'] for turn in settled['turns']] == [previous['id']]
    assert not provider.requests
    _assert_no_sqlite_credential(path)
