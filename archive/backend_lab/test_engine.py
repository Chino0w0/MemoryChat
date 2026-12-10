from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace
from uuid import uuid4

import numpy as np
import pytest

from lab.embedding import EmbeddingUnavailable, LabBgeEmbedder, default_embedder
from lab.engine import LabEngine, LabEngineError
from lab.store import LabStore


class KeywordOnly:
    def encode_query(self, text):
        raise EmbeddingUnavailable('synthetic keyword-only case')


class ProbeModel:
    def __init__(self, handler=None):
        self.calls = []
        self.handler = handler or self.default

    @staticmethod
    def default(stage, data):
        return {'action': 'none'} if stage == 'suggestion' else {'summary': f'模型确实压缩了{stage}。'}

    def complete(self, messages, *, json_mode=False):
        assert json_mode
        marker = messages[0]['content'].splitlines()[0]
        stage = marker.removeprefix('MemoryChat Lab task: ')
        data = json.loads(messages[-1]['content'])
        self.calls.append((stage, data))
        return json.dumps(self.handler(stage, data), ensure_ascii=False)


class SkipGate:
    @staticmethod
    def predict(text):
        return SimpleNamespace(label='skip')


@pytest.fixture
def synthetic_store():
    # pytest 的 Windows 临时目录 ACL 在受管沙盒下可能拒绝 SQLite 写文件。
    database = Path(__file__).resolve().parents[1] / f'.test-lab-engine-{uuid4().hex}.sqlite'
    try:
        store = LabStore(database)
        store.create_space('work', '实验工坊')
        store.create_space('outer', '无关实验')
        origin = store.create_session('work', '原材料')['id']
        foreign = store.create_session('outer', '隔离测试')['id']
        yield store, origin, foreign
    finally:
        database.unlink(missing_ok=True)


def commit(store, space, session, user, answer='合成回复', *, allowed=True, refs=(), context=None):
    return store.commit_turn(space, session, user, answer, memory_allowed=allowed, references=refs,
                             context_info=context, experiences=LabEngine.experiences(user, answer))


def prompt_of(messages):
    return '\n'.join(message['content'] for message in messages)


def test_summary_batch_and_private_continuity_keep_permissions(synthetic_store):
    store, session, _ = synthetic_store
    model = ProbeModel()
    engine = LabEngine(store, model, KeywordOnly(), gate=SkipGate())
    first = commit(store, 'work', session, '公开轮 PUBLIC-101')
    hidden = commit(store, 'work', session, 'PRIVATE-BEFORE-121', allowed=False)
    third = commit(store, 'work', session, '公开轮 PUBLIC-103')
    newest = commit(store, 'work', session, 'PRIVATE-AFTER-124', allowed=False)
    messages, refs, info = engine.prepare('work', session, '接着解释', memory_allowed=False)
    assert not refs and not info['summary_used'] and info['recent_turn_count'] == 1
    assert 'PRIVATE-AFTER-124' in prompt_of(messages)
    assert not any(probe in prompt_of(messages) for probe in ('PUBLIC-', 'PRIVATE-BEFORE-121'))
    assert engine.postprocess('work', session, newest['user_message_id']) == []
    assert model.calls == []

    for number in range(4, 7):
        source = commit(store, 'work', session, f'合成公开轮 PUBLIC-{100 + number}')
        assert engine.postprocess('work', session, source['user_message_id']) == []
    assert len(store.list_experiences('work')) == 5
    assert model.calls == []
    before, _, buffer = engine.prepare('work', session, '独特请求 X-521')
    assert buffer['recent_turn_count'] == 5 and buffer['omitted_turn_count'] == 0
    assert 'PRIVATE-' not in prompt_of(before)

    sixth = commit(store, 'work', session, '合成公开轮 PUBLIC-107')
    engine.postprocess('work', session, sixth['user_message_id'])
    (name, data), = model.calls
    assert name == 'summary' and data['previous_summary'] == ''
    assert [turn['seq'] for turn in data['turns']] == [first['seq'], third['seq']]
    assert 'PRIVATE-' not in json.dumps(data)
    messages, _, info = engine.prepare('work', session, '今天继续')
    assert info['summary_used'] and info['covered_through'] == third['seq']
    assert info['covered_turn_count'] == 2 and info['recent_turn_count'] == 4
    assert '模型确实压缩了summary' in prompt_of(messages)
    assert store.get_message('work', session, hidden['user_message_id'])['content'] == 'PRIVATE-BEFORE-121'


def test_suggestion_uses_only_authorized_older_related_sources_and_exact_quote(synthetic_store):
    store, session, foreign = synthetic_store
    store.save_note('work', '风筝校验用旧方案 ANCHOR-512。', expected_revision=0)
    retired = commit(store, 'work', session, '旧资料 REVOCATION-602。')
    removed = store.create_suggestion('work', session, retired['user_message_id'],
                                      replacement='风筝校验旧密码 REVOKED-NOTE-999。', source_quote='REVOCATION-602')
    store.accept_suggestion('work', removed['id'])
    store.set_suggestion_enabled('work', removed['id'], enabled=False)
    commit(store, 'outer', foreign, '风筝校验禁串空间 OTHER-SPACE-774。')
    older_other_session = store.create_session('work', '更早测试')['id']
    commit(store, 'work', older_other_session, '风筝校验使用较早原文 PAST-EXPERIENCE-314。')
    disabled = commit(store, 'work', session, '风筝校验撤回经历 REVOKED-EXPERIENCE-141。')
    store.set_experience_enabled('work', disabled['experiences'][0]['id'], enabled=False)
    source = commit(store, 'work', session, '请记住：风筝校验换为新方案 NEW-611。')
    commit(store, 'work', older_other_session, '风筝校验未来原文 FUTURE-EXPERIENCE-925。')

    quote = '风筝校验换为新方案 NEW-611。'
    def respond(stage, data):
        assert stage == 'suggestion' and data['explicit_remember']
        return {'action': 'replace', 'target': '风筝校验用旧方案 ANCHOR-512。',
                'replacement': '风筝校验使用 NEW-611。', 'source_quote': quote}
    model = ProbeModel(respond)
    engine = LabEngine(store, model, KeywordOnly(), gate=SkipGate())
    proposal, = engine.postprocess('work', session, source['user_message_id'])
    assert proposal['source_message_id'] == source['user_message_id'] and proposal['source_quote'] == quote
    assert proposal['target'] in store.get_note('work')['markdown']
    assert proposal['replacement'] not in store.get_note('work')['markdown']
    data = model.calls[0][1]
    assert data['note_passages'] == ['风筝校验用旧方案 ANCHOR-512。']
    assert 'PAST-EXPERIENCE-314' in str(data['related_experiences'])
    assert not any(token in str(data) for token in ('OTHER-SPACE', 'FUTURE-EXPERIENCE', 'REVOKED-'))
    assert 'NEW-611' not in str(data['related_experiences'])


def test_confirmation_gets_only_immediate_eligible_proposal(synthetic_store):
    store, session, _ = synthetic_store
    model = ProbeModel()
    engine = LabEngine(store, model, KeywordOnly(), gate=SkipGate())
    proposal = commit(store, 'work', session, '临时提供两个格式。', '第二个用 RECAP-22。')
    confirmation = commit(store, 'work', session, '对，就第二个。')
    engine.postprocess('work', session, confirmation['user_message_id'])
    data = model.calls[-1][1]
    assert data['previous_assistant_proposal']['source_turn_id'] == proposal['id']
    assert 'RECAP-22' in data['previous_assistant_proposal']['assistant_unconfirmed']
    commit(store, 'work', session, '隐私范围', 'TEMP-831', allowed=False)
    confirmation = commit(store, 'work', session, '对，就第二个。')
    engine.postprocess('work', session, confirmation['user_message_id'])
    assert len(model.calls) == 1


def test_independent_background_errors_keep_originals_and_do_not_invent_evidence(synthetic_store):
    store, session, _ = synthetic_store
    for number in range(5):
        commit(store, 'work', session, f'用于形成摘要的内容 STEP-{number}')
    user = '记住：黄金齿轮型号 FLYWHEEL-218。' + '扩展输入。' * 200
    last = commit(store, 'work', session, user)

    def respond(stage, data):
        if stage == 'experience':
            raise OSError('PRIVATE-UPSTREAM-OUTPUT')
        if stage == 'summary':
            return {'summary': '可信的合成摘要结果。'}
        return {'action': 'append', 'target': '', 'replacement': '未经证实的候选。', 'source_quote': '并不存在的文字'}

    engine = LabEngine(store, ProbeModel(respond), KeywordOnly(), gate=SkipGate())
    errors = []
    assert not engine.postprocess('work', session, last['user_message_id'], on_error=errors.append)
    assert [err.stage for err in errors] == ['experience', 'suggestion']
    assert 'PRIVATE-UPSTREAM-OUTPUT' not in str(errors)
    assert store.get_turn('work', session, last['id'])['user'] == user
    assert store.get_turn('work', session, last['id'])['experiences'][0]['content'] == last['experiences'][0]['content']
    assert store.get_context('work', session)['summary'] == '可信的合成摘要结果。'
    assert store.list_suggestions('work') == []


def test_long_experience_is_generated_but_lexically_recalled_from_original(synthetic_store):
    store, session, _ = synthetic_store
    engine = LabEngine(store, ProbeModel(), KeywordOnly(), gate=SkipGate())
    source = commit(store, 'work', session, '关于风筝的实验过程。' * 100, '实际编号 CODE-5589。')
    experience = source['experiences'][0]
    engine.postprocess('work', session, source['user_message_id'])
    assert engine.model.calls[0][0] == 'experience'
    assert store.get_turn('work', session, source['id'])['assistant'] == '实际编号 CODE-5589。'
    destination = store.create_session('work', '找回明确编号')['id']
    messages, references, info = engine.prepare('work', destination, 'CODE-5589')
    assert info['retrieval_mode'] == 'keyword'
    assert any(ref['id'] == experience['id'] for ref in references)
    assert '模型确实压缩了experience' in prompt_of(messages)
    assert '原话摘录：' in prompt_of(messages) and 'CODE-5589' in references[0]['content']


def test_budget_rejects_overlong_current_input_and_reports_history_clipping(synthetic_store):
    store, session, _ = synthetic_store
    commit(store, 'work', session, '雨天盘点' * 600, '合成文字' * 600, allowed=False)
    engine = LabEngine(store, None, KeywordOnly(), context_char_limit=1000)
    current = '作为下一轮的当前输入'
    messages, _, info = engine.prepare('work', session, current, memory_allowed=False)
    assert info['truncated'] and any('裁剪' in notice for notice in info['notices'])
    assert messages[-1] == {'role': 'user', 'content': current}
    assert sum(len(message['content']) for message in messages) <= info['character_limit']
    with pytest.raises(LabEngineError, match='超出'):
        engine.prepare('work', session, '字' * 1000, memory_allowed=False)


def test_local_bge_runs_normalized_vectors_without_network_or_model_server():
    directory = Path(__file__).resolve().parents[2] / 'models' / 'bge-small-zh-v1.5'
    if not (directory / 'pytorch_model.bin').is_file():
        pytest.skip('optional local BGE weights unavailable')
    pytest.importorskip('torch')
    encoder = LabBgeEmbedder(directory)
    state = encoder.health()
    assert state['semantic'] and state['backend_name'] == 'bge-small-zh-v1.5'
    assert state['space_id'].startswith('bge-small-zh-v1.5:torch-cls:v1:')
    query = encoder.encode_query('怎样缓解失眠')
    docs = ['长期睡不好，可以先减少午后咖啡因并按时起床。', '数据库主从复制的配置步骤。']
    vectors = encoder.encode_documents(docs)
    similarity = vectors @ query
    assert vectors.shape == (2, 512) and np.allclose(np.linalg.norm(vectors, axis=1), 1, atol=1e-3)
    assert similarity[0] > 0.62 > similarity[1]
    assert np.allclose(vectors, encoder.encode_documents(docs))
    assert default_embedder() is default_embedder()


def test_suggestion_cannot_publish_if_evidence_is_retracted_during_model_call(synthetic_store):
    store, session, _ = synthetic_store
    older = commit(store, 'work', session, '校对脚本记录老编号 OLDER-129。')
    latest = commit(store, 'work', session, '请记住：校对脚本统一 NEW-891。')
    def respond(stage, data):
        assert stage == 'suggestion'
        assert 'OLDER-129' in str(data['related_experiences'])
        store.set_experience_enabled('work', older['experiences'][0]['id'], enabled=False)
        return {'action': 'append', 'target': '', 'replacement': '校对脚本统一 NEW-891。',
                'source_quote': '校对脚本统一 NEW-891。'}
    engine = LabEngine(store, ProbeModel(respond), KeywordOnly(), gate=SkipGate())
    errors = []
    assert engine.postprocess('work', session, latest['user_message_id'], on_error=errors.append) == []
    assert [error.stage for error in errors] == ['suggestion']
    assert store.list_suggestions('work') == []
    assert store.get_note('work')['markdown'] == ''


def test_unavailable_lr_only_disables_automatic_suggestions(synthetic_store, monkeypatch):
    store, session, _ = synthetic_store
    monkeypatch.setattr('lab.engine._shared_gate', lambda: None)
    model = ProbeModel()
    engine = LabEngine(store, model, KeywordOnly())
    plain = commit(store, 'work', session, '我一直喜欢用绿色的风筝。')
    assert engine.postprocess('work', session, plain['user_message_id']) == []
    assert model.calls == []
    explicit = commit(store, 'work', session, '校对脚本使用 OPS-312。')
    assert engine.postprocess('work', session, explicit['user_message_id'], explicit_remember=True) == []
    assert model.calls[0][1]['explicit_remember'] is True
    assert len(store.list_experiences('work')) == 2


def test_model_context_uses_semantics_and_reuses_sqlite_vectors_after_reopen(synthetic_store):
    store, session, _ = synthetic_store
    directory = Path(__file__).resolve().parents[2] / 'models' / 'bge-small-zh-v1.5'
    if not (directory / 'pytorch_model.bin').is_file():
        pytest.skip('optional local BGE weights unavailable')
    pytest.importorskip('torch')
    inner = default_embedder()
    assert inner.health()['semantic']

    class CountingBge:
        def __init__(self):
            self.indexed = 0

        def health(self):
            return inner.health()

        def encode_query(self, text):
            return inner.encode_query(text)

        def encode_documents(self, texts):
            self.indexed += len(texts)
            return inner.encode_documents(texts)

    good = store.import_document('work', '样本甲', '长期睡不好，可以先减少午后咖啡因并按时起床。')
    store.import_document('work', '样本乙', '数据库主从复制的配置步骤。')
    query = '怎样缓解失眠'  # 不与资料相交任何中文双字词。
    _, keyword, mode = LabEngine(store, None, KeywordOnly()).prepare('work', session, query)
    assert not keyword and mode['retrieval_mode'] == 'keyword'
    first = CountingBge()
    messages, refs, mode = LabEngine(store, None, first).prepare('work', session, query)
    assert [ref['document_id'] for ref in refs] == [good['id']]
    assert '减少午后咖啡因' in prompt_of(messages) and '数据库主从复制' not in prompt_of(messages)
    assert mode['retrieval_mode'] == 'hybrid' and first.indexed == 2

    reopened = LabStore(store.path)
    second = CountingBge()
    _, stable, mode = LabEngine(reopened, None, second).prepare('work', session, query)
    assert refs == stable and mode['retrieval_mode'] == 'hybrid' and second.indexed == 0


@pytest.mark.parametrize('bad_shape', ['old_target', 'old_quote', 'reply_instruction'])
def test_explicit_request_recovers_verbatim_but_never_writes_the_notebook(synthetic_store, bad_shape):
    store, session, _ = synthetic_store
    old = '编程原型起的代号是 PROBE-OLD-901。'
    commit(store, 'work', session, old)
    exact = '我给编程原型起的代号是 PROBE-NEW-111。'
    current = f'请记住：{exact}仅回“收到”。'
    source = commit(store, 'work', session, current, '收到。')

    def response(stage, data):
        assert data['requested_passage'] == exact
        assert data['note_passages'] == []
        if bad_shape == 'old_target':
            return {'action': 'replace', 'target_index': 0, 'replacement': exact, 'source_quote': exact}
        if bad_shape == 'old_quote':
            return {'action': 'append', 'target_index': None, 'replacement': exact, 'source_quote': old}
        return {'action': 'append', 'target_index': None, 'replacement': current, 'source_quote': current}

    engine = LabEngine(store, ProbeModel(response), KeywordOnly(), gate=SkipGate())
    suggestion, = engine.postprocess('work', session, source['user_message_id'])
    assert suggestion['target'] == ''
    assert suggestion['status'] == 'pending' and suggestion['replacement'] == suggestion['source_quote'] == exact
    assert store.get_note('work')['markdown'] == ''


def test_explicit_suggestion_model_network_failure_is_not_a_verbatim_candidate(synthetic_store):
    from lab.model import LocalModelError

    store, session, _ = synthetic_store
    source = commit(store, 'work', session, '请记住：校对脚本使用 OPS-312。')
    def unavailable(stage, data):
        raise LocalModelError('synthetic network failure')
    engine = LabEngine(store, ProbeModel(unavailable), KeywordOnly(), gate=SkipGate())
    errors = []
    assert engine.postprocess('work', session, source['user_message_id'], on_error=errors.append) == []
    assert [e.stage for e in errors] == ['suggestion']
    assert not store.list_suggestions('work')


def test_local_model_can_replace_only_a_valid_zero_based_note_anchor(synthetic_store):
    store, session, _ = synthetic_store
    old = '校对脚本的常用规则是旧版 OPS-312。'
    store.save_note('work', old, expected_revision=0)
    quote = '校对脚本的常用规则改为 OPS-412。'
    source = commit(store, 'work', session, '请记住：' + quote)
    def response(stage, data):
        assert data['note_passages'] == [old]
        return {'action': 'replace', 'target_index': 0, 'replacement': '校对脚本：使用 OPS-412。',
                'source_quote': quote}
    engine = LabEngine(store, ProbeModel(response), KeywordOnly(), gate=SkipGate())
    suggestion, = engine.postprocess('work', session, source['user_message_id'])
    assert suggestion['target'] == old and suggestion['source_quote'] == quote
    assert suggestion['replacement'] == '校对脚本：使用 OPS-412。'
    assert store.get_note('work')['markdown'] == old
