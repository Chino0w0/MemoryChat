import sqlite3
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing

import pytest

from lab.store import LabConflictError, LabDatabaseError, LabNotFoundError, LabStore


@pytest.fixture
def store(tmp_path):
    return LabStore(tmp_path / 'lab.sqlite')


def add(store, session_id, user='记住我的偏好。', assistant='已收到。', *, allowed=True, items=(), refs=(), info=None):
    return store.commit_turn('coding', session_id, user, assistant, memory_allowed=allowed,
                             experiences=items, references=refs, context_info=info)


def test_new_file_only_or_marked_lab_database(tmp_path):
    path = tmp_path / 'main.sqlite'
    with closing(sqlite3.connect(path)) as db:
        db.execute('CREATE TABLE private(datum TEXT)')
        db.execute('INSERT INTO private VALUES (?)', ('不得接触的数据',))
        db.commit()
    unmodified = path.read_bytes()
    with pytest.raises(LabDatabaseError):
        LabStore(path)
    assert path.read_bytes() == unmodified
    assert sorted(p.name for p in tmp_path.iterdir()) == ['main.sqlite']

    empty = tmp_path / 'existing.empty'
    empty.touch()
    with pytest.raises(LabDatabaseError):
        LabStore(empty)
    assert empty.read_bytes() == b''
    with pytest.raises(ValueError):
        LabStore(':memory:')

    lab_path = tmp_path / 'lab path.sqlite'
    local = LabStore(lab_path)
    assert [(s['id'], s['name']) for s in local.list_spaces()] == [('coding', '编程'), ('journal', '树洞')]
    assert local.list_sessions('coding') == []
    assert local.get_note('coding')['revision'] == 0
    custom = local.create_space('build', '项目')
    assert local.rename_space(custom['id'], '构建')['name'] == '构建'
    assert LabStore(lab_path).list_spaces()[-1]['name'] == '构建'
    with closing(sqlite3.connect(lab_path)) as db:
        db.execute('PRAGMA user_version=99')
    with pytest.raises(LabDatabaseError):
        LabStore(lab_path)


def test_order_ownership_complete_pairs_and_atomic_rollback(store):
    session = store.create_session('coding', '验证原子性')['id']
    assert store.get_session_by_id(session)['space_id'] == 'coding'
    assert store.rename_session('coding', session, '新标题')['title'] == '新标题'
    assert store.list_sessions('journal') == []
    with pytest.raises(LabNotFoundError):
        store.get_session('journal', session)
    with pytest.raises(ValueError):
        add(store, session, assistant='   ', items=({'content': '不能落库'},))
    with closing(sqlite3.connect(store.path)) as db:
        db.execute("""CREATE TRIGGER refuse_experience BEFORE INSERT ON experiences WHEN NEW.content='拒绝'
                      BEGIN SELECT RAISE(ABORT, 'synthetic write failure'); END""")
    with pytest.raises(sqlite3.IntegrityError):
        add(store, session, items=({'content': '第一条也应回滚'}, {'content': '拒绝'}))
    assert store.list_turns('coding', session) == []
    assert store.list_experiences('coding') == []

    first = add(store, session, '我想用 SQLite', '可以。', items=({'content': '用 SQLite'},))
    second = add(store, session, 'TEMP-NOT-INDEXED', '临时答复', allowed=False,
                 items=({'content': 'TEMP-NOT-INDEXED'},), refs=({'kind': 'broken'},))
    assert first['seq'] == 1
    assert second['seq'] == 2 and second['experiences'] == second['references'] == []
    assert store.get_turn('coding', session, first['id']) == first
    assert [r['id'] for r in store.list_turns('coding', session, last=1)] == [second['id']]
    assert [(m['seq'], m['role']) for m in store.list_messages('coding', session)] == [
        (1, 'user'), (1, 'assistant'), (2, 'user'), (2, 'assistant')]
    message = store.get_message('coding', session, first['user_message_id'])
    assert message['content'] == '我想用 SQLite' and message['turn_id'] == first['id']
    with pytest.raises(LabNotFoundError):
        store.get_message('coding', store.create_session('coding')['id'], first['user_message_id'])
    with pytest.raises(LabNotFoundError):
        store.get_turn('journal', session, first['id'])
    assert store.search('coding', 'TEMP-NOT-INDEXED') == []


def test_parallel_commits_assign_unbroken_unique_sequences(store):
    session = store.create_session('coding')['id']
    with ThreadPoolExecutor(4) as pool:
        results = list(pool.map(lambda n: add(store, session, str(n)), range(16)))
    assert sorted(t['seq'] for t in results) == list(range(1, 17))
    assert len({t['id'] for t in results}) == 16


def test_summary_and_private_tail_are_disjoint_views(store):
    session = store.create_session('coding')['id']
    add(store, session, '临时起点', allowed=False)
    first = add(store, session, '普通一')
    add(store, session, '中间临时', allowed=False)
    second = add(store, session, '普通二')
    add(store, session, '尾端临时一', allowed=False)
    sixth = add(store, session, '尾端临时二', allowed=False)
    seventh = add(store, session, '尾端临时三', allowed=False)
    assert [t['id'] for t in store.list_private_tail('coding', session, limit=2)] == [sixth['id'], seventh['id']]
    assert store.list_private_tail('coding', session, limit=0) == []
    assert [t['id'] for t in store.get_context('coding', session)['recent_turns']] == [first['id'], second['id']]
    with pytest.raises(ValueError):
        store.save_summary('coding', session, '非法边界', 3, expected_through_seq=0)
    store.save_summary('coding', session, '合格摘要', second['seq'], expected_through_seq=0)
    with pytest.raises(LabConflictError):
        store.save_summary('coding', session, '过期编辑', second['seq'], expected_through_seq=0)
    compact = store.get_context('coding', session, include_covered=False)
    assert compact['covered_turn_count'] == 2 and compact['covered_turns'] == []
    assert compact['summary'] == '合格摘要' and compact['uncovered_turns'] == []
    assert store.context_stats('coding', session) == {'summary': '合格摘要', 'covered_through': 4,
                                                       'covered_turns': 2, 'uncovered_turns': 0, 'recent_count': 0}


def test_notes_require_user_evidence_and_revision_and_allow_review(store):
    session = store.create_session('coding')['id']
    turn = add(store, session, '我的工具是 Podman，先用命令 podman ps。')
    private = add(store, session, '私下试一下 SECRET-ONLY', allowed=False)
    note = store.save_note('coding', '# 工具\n\n旧工具是 Docker。', expected_revision=0)
    proposal_args = {'source_quote': '我的工具是 Podman', 'target': '旧工具是 Docker。',
                     'replacement': '当前工具使用 Podman。'}
    with pytest.raises(LabNotFoundError):
        store.create_suggestion('coding', session, turn['assistant_message_id'], **proposal_args)
    with pytest.raises(ValueError):
        store.create_suggestion('coding', session, private['user_message_id'], source_quote='SECRET-ONLY', replacement='私密复述')
    with pytest.raises(ValueError):
        store.create_suggestion('coding', session, turn['user_message_id'], source_quote='伪造引文', replacement='不会创建')
    proposal = store.create_suggestion('coding', session, turn['user_message_id'], **proposal_args)
    assert proposal['base_revision'] == note['revision'] == 1
    assert store.search('coding', 'Podman') == []
    edited = store.save_note('coding', '# 工具\n\n人工决定；旧工具是 Docker。', expected_revision=1)
    with pytest.raises(LabConflictError):
        store.accept_suggestion('coding', proposal['id'])
    assert store.reject_suggestion('coding', proposal['id'])['status'] == 'rejected'
    assert store.get_note('coding') == edited
    with pytest.raises(LabConflictError):
        store.create_suggestion('coding', session, turn['user_message_id'], expected_revision=1, **proposal_args)
    second = store.create_suggestion('coding', session, turn['user_message_id'], expected_revision=2, **proposal_args)
    accepted = store.accept_suggestion('coding', second['id'])
    assert accepted['note']['markdown'].endswith('人工决定；当前工具使用 Podman。')
    assert store.search('coding', 'Podman')[0]['source_message_id'] == turn['user_message_id']
    store.set_suggestion_enabled('coding', second['id'], enabled=False)
    assert not store.search('coding', 'Podman')
    assert 'Podman' in store.get_note('coding')['markdown']
    assert 'Podman' not in store.get_note('coding', retrievable_only=True)['markdown']
    store.set_suggestion_enabled('coding', second['id'], enabled=True)
    assert store.search('coding', 'Podman')
    store.delete_suggestion('coding', second['id'])
    before = store.get_note('coding')
    store.save_note('coding', '# 自己写的前缀\n\n' + before['markdown'], expected_revision=before['revision'])
    assert not store.search('coding', 'Podman')
    assert store.search('coding', '前缀')


def test_document_chunks_experience_exact_search_and_before_turn_cutoff(store):
    first_session = store.create_session('coding')['id']
    second_session = store.create_session('coding')['id']
    other = store.create_session('journal')['id']
    first = add(store, first_session, items=({'content': '调度命令 deploy_prod(787) 已试验。', 'title': '部署经历'},))
    anchor = add(store, second_session, items=({'content': '当轮经历'},))
    add(store, first_session, items=({'content': '未来经历'},))
    alien = store.commit_turn('journal', other, '另一个空间', '收到', memory_allowed=True)
    doc = store.import_document('coding', '分段手册.md', '# 启动\n\n调用 run_server()。\n\n# 专项\n\n配置跨进程消息。',
                                path='manual/start.md')
    assert doc['chunk_count'] >= 2
    cut = store.list_retrievable('coding', before_turn_id=anchor['id'])
    assert [item['source_turn_id'] for item in cut if item['kind'] == 'experience'] == [first['id']]
    assert any(item['kind'] == 'document' for item in cut)
    with pytest.raises(LabNotFoundError):
        store.list_retrievable('coding', before_turn_id=alien['id'])
    assert store.search('coding', '如何配置跨进程消息？')[0]['path'] == 'manual/start.md'
    assert store.search('coding', 'run_server()')[0]['kind'] == 'document'
    assert store.search('journal', 'run_server()') == []
    store.set_document_enabled('coding', doc['id'], enabled=False)
    assert store.search('coding', 'run_server()') == []
    assert not store.list_documents('coding') and store.list_documents('coding', include_disabled=True)
    store.set_document_enabled('coding', doc['id'], enabled=True)
    assert store.search('coding', 'run_server()')
    store.delete_document('coding', doc['id'])
    assert store.list_documents('coding', include_disabled=True) == []
    episode = first['experiences'][0]
    changed = store.update_experience_for_turn('coding', first_session, first['id'], '压缩后的部署内容')
    match, = store.search('coding', 'deploy_prod(787)')
    assert match['content'] == changed['content'] and 'lexical_content' not in match
    store.set_experience_enabled('coding', episode['id'], enabled=False)
    assert store.update_experience_for_turn('coding', first_session, first['id'], '不复活禁用经历') is None
    assert store.search('coding', 'deploy_prod(787)') == []
    store.delete_experience('coding', episode['id'])
    assert not any(e['id'] == episode['id'] for e in store.list_experiences('coding', include_disabled=True))


def test_retract_document_scrubs_indirect_reuse_and_invalidates_only_affected_summary(store):
    a = store.create_session('coding')['id']
    b = store.create_session('coding')['id']
    c = store.create_session('coding')['id']
    doc = store.import_document('coding', '文档', '暗号 DOC-PURPLE-215')
    ref, = store.search('coding', 'DOC-PURPLE-215')
    first = add(store, a, '文档有什么暗号？', '暗号 DOC-PURPLE-215', refs=(ref,), items=({'content': 'DOC-PURPLE-215'},))
    second = add(store, a, '再说一次？', '还是 DOC-PURPLE-215', items=({'content': '间接复述 DOC-PURPLE-215'},))
    other = add(store, b, '经历提到了什么？', '其他会话也提到了 DOC-PURPLE-215',
                refs=({'kind': 'experience', 'id': second['experiences'][0]['id']},))
    clean = add(store, c, '不相关内容', '不相关回复')
    assert store.get_context('coding', a)['recent_turns'][0]['assistant'] == first['assistant']
    store.save_summary('coding', a, 'DOC-PURPLE-215 的旧摘要', second['seq'], expected_through_seq=0)
    store.save_summary('coding', c, '不相关摘要', clean['seq'], expected_through_seq=0)
    stale_snapshot = store.get_context('coding', b)
    store.delete_document('coding', doc['id'])
    assert not store.search('coding', 'DOC-PURPLE-215')
    assert store.context_stats('coding', a)['summary'] == ''
    assert store.context_stats('coding', a)['covered_through'] == 0
    assert store.context_stats('coding', c)['summary'] == '不相关摘要'
    model_turns = store.get_context('coding', a)['uncovered_turns'] + store.list_turns('coding', b, eligible_only=True)
    assert all(not t['references_valid'] and 'DOC-PURPLE-215' not in t['assistant'] for t in model_turns)
    assert model_turns[0]['user'] == first['user']
    assert store.get_turn('coding', b, other['id'])['assistant'] == other['assistant']
    assert store.list_turns('coding', a)[0]['assistant'] == first['assistant']
    with pytest.raises(LabConflictError):
        store.save_summary('coding', b, '陈旧写回', other['seq'], expected_through_seq=0,
                           expected_recall_revision=stale_snapshot['recall_revision'])
    stale_reply = add(store, b, '并发旧请求', 'DOC-PURPLE-215', info={'recall_revision': stale_snapshot['recall_revision']})
    assert not stale_reply['references_valid']
    fresh = add(store, b, '新请求', '清洁答复')
    assert store.get_context('coding', b)['recent_turns'][-1]['assistant'] == fresh['assistant']


def test_delete_session_withdraws_episodes_and_accepted_suggestion_from_model_views(store):
    origin = store.create_session('coding')['id']
    other = store.create_session('coding')['id']
    source = add(store, origin, '长期线索 SOURCE-CANARY-Z7', items=({'content': 'SOURCE-CANARY-Z7'},))
    suggestion = store.create_suggestion('coding', origin, source['user_message_id'], source_quote='SOURCE-CANARY-Z7',
                                         replacement='长期笔记 SOURCE-CANARY-Z7')
    store.accept_suggestion('coding', suggestion['id'])
    note_ref = next(h for h in store.list_retrievable('coding') if h['kind'] == 'note')
    echo = add(store, other, '那是什么？', 'SOURCE-CANARY-Z7', refs=(note_ref,))
    store.delete_session('coding', origin)
    assert not store.list_suggestions('coding') and not store.list_experiences('coding')
    assert not store.search('coding', 'SOURCE-CANARY-Z7')
    assert 'SOURCE-CANARY-Z7' in store.get_note('coding')['markdown']
    assert not store.get_turn('coding', other, echo['id'])['references_valid']
    with pytest.raises(LabNotFoundError):
        store.get_session_by_id(origin)


def test_local_model_binding_and_processing_recovery_are_persisted(store):
    assert store.get_model() is None
    with pytest.raises(ValueError):
        store.put_model('http://user:pass@localhost:11434/v1', 'test')
    with pytest.raises(ValueError):
        store.put_model('http://localhost:11434/v1?secret=x', 'test')
    binding = store.put_model('http://localhost:11434/v1', 'test')
    session = store.create_session('coding')['id']
    turn = store.commit_turn('coding', session, '给模型处理', '已生成', memory_allowed=True,
                             model_binding={**binding, 'api_key': 'DO-NOT-PERSIST'})
    no_job = add(store, session, '临时', allowed=False)
    assert store.mark_processing('coding', session, turn['id'])
    assert not store.mark_processing('coding', session, turn['id'])
    reopened = LabStore(store.path)
    assert reopened.get_model() == binding
    pending, = reopened.list_pending_turns()
    assert pending['postprocess_status'] == 'working' and pending['model_binding'] == binding
    assert no_job['postprocess_status'] is None
    failed = reopened.mark_processed('coding', session, turn['id'], 'PRIVATE-UPSTREAM-ERROR')
    assert failed['postprocess_status'] == 'failed' and 'PRIVATE-UPSTREAM' not in failed['postprocess_error']
    assert reopened.retry_failed('coding', session, turn['id'])
    assert not reopened.retry_failed('coding', session, turn['id'])
    assert reopened.mark_processed('coding', session, turn['id'])['postprocess_status'] == 'complete'
    assert reopened.list_pending_turns() == []
    assert b'DO-NOT-PERSIST' not in store.path.read_bytes() and b'PRIVATE-UPSTREAM' not in store.path.read_bytes()


def test_suggestion_rejects_revoked_review_snapshot_and_tracks_a_moved_copy(store):
    session = store.create_session('coding')['id']
    turn = add(store, session, '我的长期偏好是 CACHE-CANARY-S2。')
    doc = store.import_document('coding', '同空间资料', '会撤回的资料。')
    note = store.get_note('coding', retrievable_only=True)
    suggestion_args = dict(source_quote='CACHE-CANARY-S2', replacement='长期偏好 CACHE-CANARY-S2')
    suggestion = store.create_suggestion('coding', session, turn['user_message_id'], **suggestion_args,
                                         expected_recall_revision=note['recall_revision'])
    store.delete_document('coding', doc['id'])
    with pytest.raises(LabConflictError):
        store.accept_suggestion('coding', suggestion['id'])
    with pytest.raises(LabConflictError):
        store.create_suggestion('coding', session, turn['user_message_id'], **suggestion_args,
                                expected_recall_revision=note['recall_revision'])
    first = store.save_note('coding', '# Import\n\n独立备注', expected_revision=note['revision'])
    next_suggestion = store.create_suggestion('coding', session, turn['user_message_id'], **suggestion_args)
    accepted = store.accept_suggestion('coding', next_suggestion['id'])
    assert accepted['note']['revision'] == first['revision'] + 1
    store.delete_suggestion('coding', next_suggestion['id'])
    body = suggestion_args['replacement']
    store.save_note('coding', f'{body}\n\n# Import\n\n独立备注\n\n再复制一次：{body}',
                    expected_revision=accepted['note']['revision'])
    assert 'CACHE-CANARY-S2' not in store.get_note('coding', retrievable_only=True)['markdown']
    assert not store.search('coding', 'CACHE-CANARY-S2')



def test_withdrawal_prunes_the_scoped_fts_in_same_transaction(store):
    from lab.search_index import ScopedIndex

    session = store.create_session('coding')['id']
    kept = store.import_document('journal', '保留另一个空间', '资料标记 SIMPLE-279')
    doc = store.import_document('coding', '撤回文档', '资料标记 SIMPLE-279')
    coding_before = store.list_retrievable('coding')
    reply = add(store, session, '请读资料', '资料标记 SIMPLE-279', refs=coding_before,
                items=({'content': '答复复述 SIMPLE-279'},))
    index = ScopedIndex(store)
    snapshot = store.list_retrievable('coding')
    assert len(index.rank('coding', 'SIMPLE-279', snapshot, None)[0]) == 2
    assert index.rank('journal', 'SIMPLE-279', store.list_retrievable('journal'), None)[0]
    with store._db() as db:
        assert db.execute('SELECT count(*) FROM lab_recall_fts').fetchone()[0] == 3
    store.delete_document('coding', doc['id'])
    with store._db() as db:
        assert db.execute('SELECT space_id, kind FROM lab_recall_cache').fetchone()[:] == ('journal', 'document')
        assert db.execute('SELECT count(*) FROM lab_recall_fts').fetchone()[0] == 1
    assert not index.rank('coding', 'SIMPLE-279', snapshot, None)[0]
    assert store.get_turn('coding', session, reply['id'])['references_valid'] is False
    assert store.list_documents('journal')[0]['id'] == kept['id']
