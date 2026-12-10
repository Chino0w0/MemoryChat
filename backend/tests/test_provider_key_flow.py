from contextlib import closing
from pathlib import Path
from uuid import uuid4
import json
import sqlite3

import httpx
import pytest
from fastapi.testclient import TestClient

from main import create_app


OLD = 'https://selected.example/v1'
NEW = 'https://selected.example/other-api'
DECOY = 'https://decoy.example/v1'
KEY = 'fixture-only-key-Q91Z'


@pytest.fixture
def isolated_db():
    # 不访问应用默认库，也不依赖 Windows 下 pytest 临时目录的 ACL。
    db = Path(__file__).resolve().parent / f'.test-provider-key-{uuid4().hex}.sqlite'
    try:
        yield db
    finally:
        db.unlink(missing_ok=True)


def _app(db, remote):
    return create_app(db_path=db, use_bge_if_cached=False,
                      gate_model_path=db.with_suffix('.missing-joblib'), llm_transport=httpx.MockTransport(remote))


def _save(client, base_url, api_key='', provider_id='selected'):
    response = client.post('/api/providers', json={
        'id': provider_id, 'name': provider_id, 'base_url': base_url,
        'api_key': api_key, 'models': ['shared'],
    })
    assert response.status_code == 200
    assert 'api_key' not in response.json() and KEY not in response.text
    return response.json()


def _probe(client, base_url, api_key='', provider_id='selected'):
    return client.post('/api/providers/test', json={
        'provider_id': provider_id, 'base_url': base_url, 'api_key': api_key,
    })


def _chat(client):
    conv = client.post('/api/conversations', json={
        'active_provider_id': 'decoy', 'active_model': 'shared', 'memory_enabled': False,
    }).json()
    response = client.post('/api/chat/stream', json={
        'conversation_id': conv['id'], 'content': '测试消息', 'provider_id': 'selected', 'model': 'shared',
    })
    assert response.status_code == 200
    return conv['id'], response


def _deltas(response):
    return ''.join(json.loads(frame.splitlines()[1][6:])['delta']
                   for frame in response.text.split('\n\n') if frame.startswith('event: text_delta\n'))


def test_selected_provider_uses_only_its_endpoint_and_key_in_probe_and_stream(isolated_db):
    sent = []

    def remote(request):
        sent.append((str(request.url), request.headers.get('authorization')))
        if request.method == 'GET':
            return httpx.Response(200, json={'data': [{'id': 'shared'}]})
        assert json.loads(request.content)['model'] == 'shared'
        return httpx.Response(200, json={'choices': [{'message': {'content': '正常回覆'}}]})

    with TestClient(_app(isolated_db, remote)) as client:
        _save(client, DECOY, 'fixture-decoy-key', 'decoy')
        assert _probe(client, OLD, KEY).json()['models'] == ['shared']
        assert _save(client, OLD, f' {KEY} ')['has_key']

    # 重开实例仍复用同址密钥；另一行服务商与不同 API 前缀都不得收到旧密钥。
    with TestClient(_app(isolated_db, remote)) as client:
        assert _save(client, OLD + '/')['has_key']
        listed = client.get('/api/providers')
        assert KEY not in listed.text and 'api_key' not in listed.text
        assert _probe(client, OLD + '/').json()['models'] == ['shared']
        assert 'event: done' in _chat(client)[1].text
        assert _probe(client, NEW).json()['models'] == ['shared']
        assert not _save(client, NEW)['has_key']
        assert _probe(client, NEW).json()['models'] == ['shared']
        assert 'event: done' in _chat(client)[1].text
        assert _probe(client, DECOY, provider_id='selected').json()['models'] == ['shared']

    assert sent == [
        (OLD + '/models', f'Bearer {KEY}'), (OLD + '/models', f'Bearer {KEY}'),
        (OLD + '/chat/completions', f'Bearer {KEY}'), (NEW + '/models', None),
        (NEW + '/models', None), (NEW + '/chat/completions', None), (DECOY + '/models', None),
    ]
    with closing(sqlite3.connect(isolated_db)) as conn:
        assert conn.execute('SELECT api_key FROM model_providers WHERE id = ?', ('selected',)).fetchone() == ('',)


def _sse(*parts):
    return httpx.Response(200, headers={'content-type': 'text/event-stream'}, text=''.join(
        'data: ' + json.dumps({'choices': [{'delta': {'content': part}}]}) + '\n\n' for part in parts
    ) + 'data: [DONE]\n\n')


@pytest.mark.parametrize('streaming', [False, True])
def test_upstream_exact_key_never_reaches_models_chat_or_history(isolated_db, streaming):
    def remote(request):
        assert request.headers['authorization'] == f'Bearer {KEY}'
        if request.method == 'GET':
            return httpx.Response(200, json={'data': [{'id': 'shared'}, {'id': 'echo-' + KEY}]})
        if streaming:
            return _sse('正常片段。' + KEY[:5], KEY[5:12], KEY[12:] + '此帧不要显示')
        return httpx.Response(200, json={'choices': [{'message': {'content': '回显：' + KEY}}]})

    with TestClient(_app(isolated_db, remote)) as client:
        _save(client, OLD, KEY)
        for override in (KEY, ''):
            probe = _probe(client, OLD, override)
            assert probe.status_code == 200 and probe.json()['models'] == ['shared']
        conv, response = _chat(client)
        assert 'event: error' in response.text and 'event: done' not in response.text
        assert KEY not in response.text and KEY[:5] not in response.text
        assert _deltas(response) == ('正常片段。' if streaming else '')
        history = client.get(f'/api/conversations/{conv}/messages')
        assert history.status_code == 200 and KEY[:5] not in history.text

    with closing(sqlite3.connect(isolated_db)) as conn:
        assistant = conn.execute("SELECT content, delivery_status FROM messages WHERE role = 'assistant'").fetchall()
        assert all(KEY[:5] not in content for content, _ in assistant)
        assert all(status == 'failed' for _, status in assistant)
        if streaming:
            assert assistant == [('正常片段。', 'failed')]


def test_stream_preserves_safe_text_and_a_final_incomplete_key_prefix(isolated_db):
    def remote(_request):
        return _sse('正常 ' + KEY[:5], '词不匹配 ' + KEY[:3])

    with TestClient(_app(isolated_db, remote)) as client:
        _save(client, OLD, KEY)
        _, response = _chat(client)
        assert 'event: done' in response.text
        assert _deltas(response) == '正常 ' + KEY[:5] + '词不匹配 ' + KEY[:3]
