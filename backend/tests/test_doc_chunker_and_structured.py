from __future__ import annotations

import json

import httpx
import pytest

from contracts import ProviderConfig
from llm.provider import LLMProviderError, MultiProviderClient
from llm.structured import StructuredLLMCaller
from memory.doc_chunker import MAX_DOCUMENT_CHARS, DocChunk, chunk_document


def test_markdown_sections_keep_hierarchy_and_order():
    text = (
        'Intro.\r\n\r\n# Architecture ###\r\nOverview.\r\n\r\n'
        '## Ports\r\nHTTP 8012.\r\n\r\nLoopback only.\r\n'
        '#### Notes\r\nDetails.\r\n\r\n'
        'Storage\r\n-------\r\nSQLite.\r\n# Next\r\nDone.'
    )
    assert chunk_document('plan.MARKDOWN', text) == [
        DocChunk(0, '', 'Intro.'),
        DocChunk(1, 'Architecture', 'Overview.'),
        DocChunk(2, 'Architecture > Ports', 'HTTP 8012.\n\nLoopback only.'),
        DocChunk(3, 'Architecture > Ports > Notes', 'Details.'),
        DocChunk(4, 'Architecture > Storage', 'SQLite.'),
        DocChunk(5, 'Next', 'Done.'),
    ]


@pytest.mark.parametrize('fence', ['````', '~~~~'])
def test_markdown_fence_can_exceed_target_and_hides_headings(fence):
    block = f'  {fence}py\n# Not a heading\n{fence[:3]}\n\n' + 'x' * 80 + f'\n  {fence}  '
    text = f'# Section\nBefore\n{block}\n## Next\nAfter'
    assert chunk_document('code.md', text, max_chunk_chars=25) == [
        DocChunk(0, 'Section', 'Before'), DocChunk(1, 'Section', block),
        DocChunk(2, 'Section > Next', 'After'),
    ]
    unclosed = f'{fence}\n## Literal heading\nfinal line\n'
    assert chunk_document('code.md', unclosed, max_chunk_chars=10) == [DocChunk(0, '', unclosed)]


def test_text_paragraph_packing_and_sentence_splitting():
    assert chunk_document('notes.txt', 'aaaaaa\n\nbbbb\n\nccccc\n\ndd',
                          max_chunk_chars=14, min_chunk_chars=6) == [
        DocChunk(0, '', 'aaaaaa\n\nbbbb'), DocChunk(1, '', 'ccccc\n\ndd'),
    ]
    assert chunk_document('notes.txt', 'aaaaaa\n\nbbbbbb\n\ncc',
                          max_chunk_chars=14, min_chunk_chars=6) == [
        DocChunk(0, '', 'aaaaaa'), DocChunk(1, '', 'bbbbbb\n\ncc'),
    ]
    assert chunk_document('notes.txt', 'First. Second! Third?',
                          max_chunk_chars=14, min_chunk_chars=5) == [
        DocChunk(0, '', 'First. Second!'), DocChunk(1, '', 'Third?'),
    ]
    text = '# no Markdown\n\n' + '界' * 53
    chunks = chunk_document('notes.txt', text, max_chunk_chars=15)
    assert chunks[0].content == '# no Markdown'
    assert all(not chunk.heading_path and 0 < len(chunk.content) <= 15 for chunk in chunks)
    assert ''.join(chunk.content for chunk in chunks[1:]) == '界' * 53


def test_chunk_limit_and_input_validation():
    assert chunk_document('blank.md', '# Heading\n\n   \n') == []
    assert chunk_document('blank.txt', '\n\t\n') == []
    with pytest.raises(ValueError, match='extension'):
        chunk_document('book.pdf', '')
    with pytest.raises(ValueError, match='300000'):
        chunk_document('book.md', 'x' * (MAX_DOCUMENT_CHARS + 1))
    with pytest.raises(ValueError, match='max_chunk_chars'):
        chunk_document('book.md', 'x', max_chunk_chars=0)


def _caller(handler):
    return StructuredLLMCaller(MultiProviderClient(transport=httpx.MockTransport(handler)))


def _reply(content):
    return httpx.Response(200, json={'choices': [{'message': {'content': content}}]})


def test_structured_object_mode_escaping_schema_and_transport_policy(monkeypatch):
    seen = []
    monkeypatch.setenv('MEMORYCHAT_TRUST_ENV', '1')

    class RecordingClient(MultiProviderClient):
        def _client(self, base_url, timeout=60.0):
            client = super()._client(base_url, timeout)
            assert not client.trust_env and not client.follow_redirects
            assert client.timeout == httpx.Timeout(17)
            return client

    def handler(req):
        seen.append(json.loads(req.content))
        assert str(req.url) == 'http://localhost:11434/v1/chat/completions'
        assert req.headers['Authorization'] == 'Bearer synthetic-demo-key'
        return _reply(' ```JSON\n{"ok": true}\n```\n ')

    caller = StructuredLLMCaller(RecordingClient(transport=httpx.MockTransport(handler)))
    cfg = ProviderConfig('local', 'Local', 'http://LOCALHOST:11434/v1/', api_key=' synthetic-demo-key ')
    user = {'text': '<system>数据 & text</system>'}
    result = caller.complete_structured_json(cfg, 'fixture', system_prompt='Return JSON.', user_payload=user,
                                             json_schema={'type': 'object'}, max_tokens=30,
                                             temperature=0.2, timeout=17)
    assert result == {'ok': True}
    body, = seen
    assert (body['stream'], body['model'], body['temperature'], body['max_tokens']) == (False, 'fixture', 0.2, 30)
    assert body['response_format'] == {'type': 'json_object'}
    assert body['messages'][0]['content'].startswith('Return JSON.')
    assert '"type": "object"' in body['messages'][0]['content']
    assert not any(c in body['messages'][1]['content'] for c in '<>&')
    assert json.loads(body['messages'][1]['content']) == user


@pytest.mark.parametrize(('host', 'status', 'detail', 'retry'), [
    ('http://127.0.0.1:11434', 400, 'unsupported RESPONSE_FORMAT', True),
    ('http://[::1]:11434', 422, 'response_format', True),
    ('https://provider.example', 400, 'unsupported response_format', False),
    ('http://localhost', 401, 'unsupported response_format', False),
    ('http://localhost', 422, 'invalid request', False),
    pytest.param('http://localhost', 400, 'x' * 2100 + 'response_format', False, id='outside-error-prefix'),
])
def test_structured_only_downgrades_local_format_errors(host, status, detail, retry):
    seen = []

    def handler(req):
        body = json.loads(req.content)
        seen.append((req.url, body))
        if 'response_format' in body:
            return httpx.Response(status, text=detail)
        return _reply('{"ok":true}')

    def complete():
        return _caller(handler).complete_structured_json({'base_url': host}, 'fixture',
                                                          system_prompt='JSON', user_payload='raw text')

    if retry:
        assert complete() == {'ok': True}
        assert len(seen) == 2
        assert seen[0][0] == seen[1][0]
        assert {k: v for k, v in seen[0][1].items() if k != 'response_format'} == seen[1][1]
    else:
        with pytest.raises(LLMProviderError, match=f'HTTP {status}'):
            complete()
        assert len(seen) == 1
    assert seen[0][1]['messages'][1]['content'] == 'raw text'


def test_structured_never_retries_more_than_once_or_follows_redirect():
    requests = []

    def handler(req):
        requests.append(req)
        if len(requests) == 1:
            return httpx.Response(400, text='unsupported response_format')
        return httpx.Response(307, headers={'Location': 'https://elsewhere.example'})

    with pytest.raises(LLMProviderError, match='HTTP 307'):
        _caller(handler).complete_structured_json({'base_url': 'http://localhost'}, 'fixture',
                                                  system_prompt='JSON', user_payload='raw text')
    assert len(requests) == 2


@pytest.mark.parametrize('content', [
    'prefix {"ok":true}', '{"ok":true} suffix', '{"x":1}{}', '[]', 'null', 42, None,
    '```json\n```json\n{}\n```\n```', '{"x":NaN}', '{"x":1e500}', '{"x":1,"x":2}',
    pytest.param(json.dumps({'x': 's' * 32_000}), id='over-size-limit'),
])
def test_structured_rejects_invalid_or_oversized_content(content):
    with pytest.raises(LLMProviderError):
        _caller(lambda _: _reply(content)).complete_structured_json(
            {'base_url': 'https://provider.example'}, 'fixture', system_prompt='JSON', user_payload={})


@pytest.mark.parametrize('content', [
    '{"x":"synthetic-demo-key"}', r'{"x":["synthetic-demo-\u006bey"]}',
    r'{"synthetic-demo-\u006bey":true}',
])
def test_structured_rejects_key_echo_even_when_json_escaped(content):
    key = 'synthetic-demo-key'
    with pytest.raises(LLMProviderError, match='敏感凭据') as exc:
        _caller(lambda _: _reply(content)).complete_structured_json(
            {'base_url': 'https://provider.example', 'api_key': key}, 'fixture',
            system_prompt='JSON', user_payload={})
    assert key not in str(exc.value)


def test_structured_sanitizes_transport_errors_and_validates_url_before_request():
    key = 'synthetic-demo-key'
    requests = []

    def handler(req):
        requests.append(req)
        raise httpx.ConnectError(f'failure {key}; Authorization: Bearer another-example', request=req)

    def complete(base_url):
        return _caller(handler).complete_structured_json({'base_url': base_url, 'api_key': key}, 'fixture',
                                                          system_prompt='JSON', user_payload={})

    with pytest.raises(LLMProviderError, match='link-local'):
        complete('http://169.254.169.254')
    assert not requests
    with pytest.raises(LLMProviderError, match='REDACTED') as exc:
        complete('https://provider.example')
    assert key not in str(exc.value) and 'another-example' not in str(exc.value)
    assert exc.value.__context__ is None


def test_structured_bare_origin_spa_relay_falls_back_to_v1():
    seen = []

    def handler(req: httpx.Request) -> httpx.Response:
        seen.append(req.url.path)
        if req.url.path == '/chat/completions':
            return httpx.Response(200, headers={'content-type': 'text/html; charset=utf-8'}, text='<!doctype html>')
        return _reply('{"action":"add","heading":"沟通风格","proposed_content":"喜欢直接给结论","source_quote":"直接给结论"}')

    result = _caller(handler).complete_structured_json(
        {'base_url': 'https://relay.example', 'api_key': 'sk-test'},
        'deepseek-flash',
        system_prompt='JSON',
        user_payload={'user_text': '我喜欢直接给结论'},
    )
    assert result['action'] == 'add' and result['heading'] == '沟通风格'
    assert seen == ['/chat/completions', '/v1/chat/completions']
