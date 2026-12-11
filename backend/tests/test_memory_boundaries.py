"""用虚构对话检验记忆来源；不加载生产库或调用在线服务。"""
import json

import httpx
import pytest

from agent.skills import SkillLoader
from agent.tools import build_default_tool_registry
from contracts import SummaryDraft, ToolExecutionContext
from db.repository import Repository
from llm.provider import LLMProviderError, MultiProviderClient
from memory.pipeline import MemoryPipeline
from ml.embedder import MemoryEmbedder


class RecordingWorker:
    def __init__(self):
        self.calls = []

    def summarize_messages(self, provider, model, prev_summary, messages):
        self.calls.append((prev_summary, [m.content for m in messages]))
        return SummaryDraft(summary_text='项目决定：测试方案使用 SQLite。', key_topics=['SQLite'])


def setup_pipeline(tmp_path):
    repo = Repository(tmp_path / 'synthetic.db')
    repo.init_db()
    embedder = MemoryEmbedder(use_bge_if_cached=False)
    worker = RecordingWorker()
    return repo, embedder, worker, MemoryPipeline(repo, None, embedder, worker)


def test_private_unknown_and_recent_turns_never_enter_the_summary_batch(tmp_path):
    repo, _, worker, pipeline = setup_pipeline(tmp_path)
    conv = repo.create_conversation()
    repo.add_message(conv.id, 'user', '旧消息，许可未知')
    for i in range(18):
        if i == 3:
            repo.add_message(conv.id, 'user', '仅本轮的私人备注', memory_allowed=False)
            repo.add_message(conv.id, 'assistant', '引用私人备注的答复', memory_allowed=False)
        repo.add_message(conv.id, 'user' if i % 2 == 0 else 'assistant', f'公开记录 {i}', memory_allowed=True)
        if i == 16:
            assert pipeline.maybe_update_summary(conv.id, {}, 'test') is None
    first = pipeline.maybe_update_summary(conv.id, {}, 'test')
    assert first and worker.calls == [(None, [f'公开记录 {i}' for i in range(8)])]
    assert pipeline.maybe_update_summary(conv.id, {}, 'test') is None
    for i in range(18, 26):
        repo.add_message(conv.id, 'user', f'公开记录 {i}', memory_allowed=True)
    pipeline.maybe_update_summary(conv.id, {}, 'test')
    assert worker.calls[1] == (first.summary_text, [f'公开记录 {i}' for i in range(8, 16)])


def test_other_chat_summary_must_be_trusted_relevant_and_identifiable(tmp_path):
    repo, emb, _, pipe = setup_pipeline(tmp_path)
    project = repo.create_conversation('数据库讨论')
    target = repo.create_conversation('新对话')
    old = repo.create_conversation('旧聊天')
    unrelated = repo.create_conversation('其他聊天')
    query = '项目决定：测试方案使用 SQLite。'
    prior = repo.upsert_summary(project.id, query, ['SQLite'], embedding_blob=emb.to_blob(emb.encode(query)), trusted=True)
    repo.upsert_summary(old.id, query + '绝不注入的旧稿', ['SQLite'])
    repo.upsert_summary(unrelated.id, '海边散步拍摄日落', trusted=True)
    repo.upsert_summary(target.id, '现在讨论部署', trusted=True)
    profile = repo.add_memory('profile', '偏好简洁说明')
    ctx = pipe.prepare_context(target.id, query, threshold=0.95)
    refs = ctx.items_as_dicts()
    assert query in ctx.system_prompt and '绝不注入' not in ctx.system_prompt
    assert '海边散步' not in ctx.system_prompt
    matches = [ref for ref in refs if ref['source_kind'] == 'history_summary']
    assert len(matches) == 1 and matches[0]['id'] == prior.id
    assert matches[0]['conversation_id'] == project.id and matches[0]['conversation_title'] == '数据库讨论'
    assert sum(r['source_kind'] == 'current_summary' for r in refs) == 1
    assert 'score' not in next(r for r in refs if r['id'] == profile.id)
    private = pipe.prepare_context(target.id, query, memory_enabled=False)
    assert private.items_as_dicts() == [] and query not in private.system_prompt
    registry = build_default_tool_registry(repo, emb, SkillLoader(tmp_path / 'unused-skills'))
    result = registry.execute('memory_search', {'query':'SQLite'}, ToolExecutionContext(conversation_id=target.id))
    assert all(s['conversation_id'] != old.id for s in result['summaries'])


def test_worker_failure_does_not_invent_a_preference_or_summary(tmp_path):
    repo, _, _, pipe = setup_pipeline(tmp_path)
    provider = {'id':'fake', 'base_url':'https://example.com/v1'}
    llm = MultiProviderClient(transport=httpx.MockTransport(lambda _: httpx.Response(503)))
    with pytest.raises(LLMProviderError):
        llm.extract_memory_decision(provider, 'fixture', '我喜欢测试', 'profile', [])
    conv = repo.create_conversation()
    msg = repo.add_message(conv.id, 'user', '任意原文', memory_allowed=True)
    with pytest.raises(LLMProviderError):
        llm.summarize_messages(provider, 'fixture', None, [msg])
    assert not repo.list_memories() and repo.get_summary(conv.id) is None


def test_old_summary_is_neither_used_as_a_draft_nor_silently_overwritten(tmp_path):
    repo, _, worker, pipe = setup_pipeline(tmp_path)
    conv = repo.create_conversation()
    repo.upsert_summary(conv.id, '来源不明的旧记录')
    for n in range(18):
        repo.add_message(conv.id, 'user', f'公开 {n}', memory_allowed=True)
    assert pipe.maybe_update_summary(conv.id, {}, 'fixture') is None
    assert not worker.calls and repo.get_summary(conv.id).summary_text == '来源不明的旧记录'
    assert not pipe.prepare_context(conv.id, '旧记录').items_as_dicts()


def test_history_not_yet_compressed_keeps_its_place_until_the_summary_is_ready(tmp_path):
    repo, _, _, pipe = setup_pipeline(tmp_path)
    c = repo.create_conversation()
    for i in range(17):
        repo.add_message(c.id, 'user', str(i), memory_allowed=True)
    assert [m.content for m in pipe.prompt_history(c.id, True, None)] == [str(i) for i in range(17)]
    repo.add_message(c.id, 'user', '17', memory_allowed=True)
    summary = pipe.maybe_update_summary(c.id, {}, 'fixture')
    assert [m.content for m in pipe.prompt_history(c.id, True, summary)] == [str(i) for i in range(8,18)]


def test_forget_does_not_choose_between_two_similar_cards(tmp_path):
    repo, emb, _, _ = setup_pipeline(tmp_path)
    c = repo.create_conversation()
    m = repo.add_message(c.id, 'user', '忘掉关于咖啡的那条', memory_allowed=True)
    ctx = ToolExecutionContext(conversation_id=c.id, source_message_id=m.id)
    registry = build_default_tool_registry(repo, emb, SkillLoader(tmp_path / 'no-skills'))
    for content in ['周六喝咖啡', '咖啡不加糖']:
        repo.add_memory('episodic', content)
    result = registry.execute('memory_forget', {'keyword_or_id':'咖啡'}, ctx)
    assert not result['ok'] and ctx.memory_handled and len(repo.list_memories()) == 2


def test_memory_search_tool_respects_space_and_cross_session_boundaries(tmp_path):
    repo = Repository(tmp_path / 'spaces.db')
    repo.init_db()
    coding_conv = repo.create_conversation(title='编程讨论', space_id='coding')
    journal_conv = repo.create_conversation(title='日记', space_id='journal')
    coding_msg = repo.add_message(coding_conv.id, 'user', '我用 FastAPI', memory_allowed=True)
    journal_msg = repo.add_message(journal_conv.id, 'user', '今晚心情很平静', memory_allowed=True)
    repo.add_memory('profile', '后端使用 FastAPI 框架', source_message_id=coding_msg.id)
    repo.add_memory('episodic', '今晚散步心情很平静', source_message_id=journal_msg.id)
    repo.upsert_summary(coding_conv.id, '讨论了 FastAPI 架构设计', covered_until_msg_id=coding_msg.id, trusted=True)
    repo.upsert_summary(journal_conv.id, '记录了今晚散步与平静情绪', covered_until_msg_id=journal_msg.id, trusted=True)

    registry = build_default_tool_registry(repo, MemoryEmbedder(use_bge_if_cached=False), SkillLoader(tmp_path / 'skills'))
    journal_res = registry.execute('memory_search', {'query': 'FastAPI'}, ToolExecutionContext(conversation_id=journal_conv.id))
    assert journal_res['ok'] is True
    assert all('FastAPI' not in item['content'] for item in journal_res['items'])
    assert all(s['conversation_id'] == journal_conv.id for s in journal_res['summaries'])

    coding_res = registry.execute('memory_search', {'query': '平静'}, ToolExecutionContext(conversation_id=coding_conv.id))
    assert coding_res['ok'] is True
    assert all('平静' not in item['content'] for item in coding_res['items'])
    assert all(s['conversation_id'] == coding_conv.id for s in coding_res['summaries'])


def test_chat_stream_disables_legacy_memory_tools_in_isolated_space(tmp_path):
    from fastapi.testclient import TestClient
    from main import create_app

    seen_bodies = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen_bodies.append(json.loads(request.content.decode('utf-8')))
        body = 'data: {"choices":[{"delta":{"content":"好的"}}]}\n\ndata: [DONE]\n\n'
        return httpx.Response(200, headers={'content-type': 'text/event-stream'}, content=body.encode('utf-8'))

    app = create_app(db_path=tmp_path / 'iso.db', skills_dir=tmp_path / 'skills', llm_transport=httpx.MockTransport(handler), use_bge_if_cached=False)
    client = TestClient(app)
    client.post('/api/providers', json={
        'id': 'p1', 'name': 'Local', 'base_url': 'http://127.0.0.1:11434/v1',
        'api_key': '', 'models': ['m1'], 'is_enabled': True,
    })
    assert client.patch('/api/spaces/journal', json={'allow_cross_session_recall': False}).status_code == 200
    conv = client.post('/api/conversations', json={'title': '树洞', 'space_id': 'journal'}).json()
    res = client.post('/api/chat/stream', json={
        'conversation_id': conv['id'], 'content': '今天有些累',
        'provider_id': 'p1', 'model': 'm1', 'auto_apply_notes': False,
    })
    assert res.status_code == 200
    assert len(seen_bodies) == 1
    tool_names = {t['function']['name'] for t in (seen_bodies[0].get('tools') or [])}
    assert {'memory_search', 'memory_upsert', 'memory_forget'}.isdisjoint(tool_names)
