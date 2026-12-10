from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace
from uuid import uuid4

import pytest

from lab.embedding import EmbeddingUnavailable
from lab.engine import LabEngine
from lab.store import LabStore


BINDING = {'base_url': 'https://organizer.example.invalid/v1', 'model': 'synthetic'}


class ProbeModel:
    def __init__(self):
        self.calls = []

    def complete(self, messages, *, json_mode=False):
        assert json_mode
        stage = messages[0]['content'].splitlines()[0].removeprefix('MemoryChat Lab task: ')
        self.calls.append((stage, json.loads(messages[1]['content'])))
        result = {'action': 'none'} if stage == 'suggestion' else {'summary': '合成整理结果。'}
        return json.dumps(result)


class KeywordOnly:
    def encode_query(self, text):
        raise EmbeddingUnavailable('synthetic keyword-only case')


@pytest.fixture
def session_store():
    # 使用独占随机路径，避免 Windows 受管沙盒的临时目录 ACL 问题。
    database = Path(__file__).resolve().parents[1] / f'.test-lab-cloud-{uuid4().hex}.sqlite'
    try:
        store = LabStore(database)
        store.create_space('work', '合成空间')
        yield store, store.create_session('work', '合成会话')['id']
    finally:
        database.unlink(missing_ok=True)


def commit(store, session, user, assistant='合成答复', *, consent=True, binding=BINDING, memory=True):
    info = None if consent is None else {'cloud_organizer': consent}
    return store.commit_turn('work', session, user, assistant, memory_allowed=memory, context_info=info,
                             model_binding=binding, experiences=LabEngine.experiences(user, assistant))


def engine(store, model):
    gate = SimpleNamespace(predict=lambda _: SimpleNamespace(label='skip'))
    return LabEngine(store, model, KeywordOnly(), gate=gate, recent_limit=1, summary_batch_size=1,
                     remote_organizer=True)


@pytest.mark.parametrize(('consent', 'binding', 'memory'), [
    (None, BINDING, True), (False, BINDING, True), (1, BINDING, True),
    ('true', BINDING, True), (True, None, True), (True, BINDING, False),
])
def test_remote_organizer_requires_explicit_bound_consent(session_store, consent, binding, memory):
    store, session = session_store
    turn = commit(store, session, '请记住：NOT-CONSENTED。', '旧答案' * 300,
                  consent=consent, binding=binding, memory=memory)
    model = ProbeModel()
    assert engine(store, model).postprocess('work', session, turn['user_message_id']) == []
    assert model.calls == []


@pytest.mark.parametrize('locally_covered', [False, True])
def test_off_to_on_keeps_unconsented_history_and_summary_local(session_store, locally_covered):
    store, session = session_store
    note = '纸灯编号为 REVIEWED-NOTE-120。'
    store.save_note('work', note, expected_revision=0)
    store.import_document('work', '纸灯', '纸灯编号 LOCAL-DOC-991。')
    old = commit(store, session, '纸灯旧编号 LOCAL-TURN-320。', '旧助手 LOCAL-ASSIST-716。', consent=False)
    if locally_covered:
        store.save_summary('work', session, '本地摘要 LOCAL-SUMMARY-432。', old['seq'], expected_through_seq=0)
    commit(store, session, '中间已许可轮。')
    current = commit(store, session, '请记住：纸灯编号 REVIEWED-NOTE-120 改为 CLOUD-CURRENT-513。',
                     '本轮回答 CURRENT-ASSIST-100。' * 40)
    model = ProbeModel()
    engine(store, model).postprocess('work', session, current['user_message_id'])
    assert [stage for stage, _ in model.calls] == ['experience', 'suggestion']
    payloads = repr(model.calls)
    assert all(canary not in payloads for canary in ('LOCAL-TURN', 'LOCAL-ASSIST', 'LOCAL-SUMMARY', 'LOCAL-DOC'))
    assert 'CURRENT-ASSIST-100' in model.calls[0][1]['assistant']
    suggestion = model.calls[1][1]
    assert suggestion['note_passages'] == [note] and suggestion['related_experiences'] == []
    assert store.get_context('work', session)['covered_through'] == (old['seq'] if locally_covered else 0)


def test_remote_confirmation_does_not_send_previous_assistant_or_experiences(session_store):
    store, session = session_store
    commit(store, session, '选择确认格式 LOCAL-EXPERIENCE。', '第二个是 LOCAL-PREVIOUS。', consent=False)
    current = commit(store, session, '对，就第二个。')
    model = ProbeModel()
    engine(store, model).postprocess('work', session, current['user_message_id'], explicit_remember=True)
    (stage, data), = model.calls
    assert stage == 'suggestion' and data['user_text'] == '对，就第二个。'
    assert 'previous_assistant_proposal' not in data and data['related_experiences'] == []
    assert 'LOCAL-' not in repr(data)


def test_authorized_summary_rebuilds_without_unmarked_text_and_only_through_current(session_store):
    store, session = session_store
    first = commit(store, session, '已授权首轮 AUTH-01。')
    commit(store, session, '无痕 PRIVATE-GAP。', memory=False)
    second = commit(store, session, '已授权次轮 AUTH-02。')
    current = commit(store, session, '已授权本轮 AUTH-03。')
    commit(store, session, '之后的轮 FUTURE-BLOCK。', consent=False)
    # 即使游标前各合格轮都同意，也不能相信旧摘要的来源。
    store.save_summary('work', session, '未标记的本地摘要 UNTRUSTED-TEXT。', first['seq'], expected_through_seq=0)
    model = ProbeModel()
    engine(store, model).postprocess('work', session, current['user_message_id'])
    (stage, data), = model.calls
    assert stage == 'summary' and data['previous_summary'] == ''
    assert [turn['seq'] for turn in data['turns']] == [first['seq'], second['seq']]
    assert 'PRIVATE-GAP' not in repr(data) and 'UNTRUSTED-TEXT' not in repr(data) and 'FUTURE-BLOCK' not in repr(data)
    assert store.get_context('work', session)['covered_through'] == second['seq']


@pytest.mark.parametrize('changed_binding', [
    {**BINDING, 'model': 'other-model'}, {**BINDING, 'base_url': 'https://other.example.invalid/v1'},
])
def test_consent_does_not_follow_binding_change(session_store, changed_binding):
    store, session = session_store
    first = commit(store, session, '旧目标 BOUND-ELSEWHERE。', binding=changed_binding)
    store.save_summary('work', session, '旧目标摘要 OTHER-TARGET-SUMMARY。', first['seq'], expected_through_seq=0)
    commit(store, session, '新目标第一轮。')
    current = commit(store, session, '新目标第二轮。')
    model = ProbeModel()
    engine(store, model).postprocess('work', session, current['user_message_id'])
    assert model.calls == []
    assert store.get_context('work', session)['covered_through'] == first['seq']


def test_long_consenting_chat_rolls_forward_without_reuploading_all_originals(session_store):
    store, session = session_store
    model = ProbeModel()
    worker = engine(store, model)
    for index in range(22):
        row = commit(store, session, f'已许可轮 {index}。')
        worker.postprocess('work', session, row['user_message_id'])
    summaries = [args for task, args in model.calls if task == 'summary']
    assert store.get_context('work', session)['covered_through'] == 21
    assert len(summaries) == 21
    assert summaries[0]['previous_summary'] == ''
    assert all(item['previous_summary'] == '合成整理结果。' and len(item['turns']) == 1 for item in summaries[1:])
