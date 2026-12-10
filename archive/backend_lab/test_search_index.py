from __future__ import annotations

from pathlib import Path
import subprocess
import sys

import pytest

from lab.search_index import ScopedIndex
from lab.store import LabStore


class CountingEmbedder:
    def __init__(self, fingerprint='test-model:v1', *, dimensions=512, callback=None, fail=False):
        self.fingerprint = fingerprint
        self.dimensions = dimensions
        self.callback = callback
        self.fail = fail
        self.documents: list[str] = []

    def health(self):
        return {'semantic': True, 'backend': 'test-semantic', 'space_id': self.fingerprint}

    def encode_query(self, _query):
        return [1.0] + [0.0] * (self.dimensions - 1)

    def encode_documents(self, texts):
        self.documents.extend(texts)
        if self.callback:
            self.callback()
        if self.fail:
            raise RuntimeError('Simulated invalid model weights')
        return [self.encode_query(text) for text in texts]


@pytest.fixture
def store(tmp_path):
    return LabStore(tmp_path / 'test-index.sqlite')


def _index(store, space_id, query, embedder=None, items=None, *, limit=8):
    if items is None:
        items = store.list_retrievable(space_id)
    return ScopedIndex(store).rank(space_id, query, items, embedder, limit=limit)


def _cache(store):
    with store._db() as db:
        return [tuple(row) for row in db.execute('''SELECT space_id,kind,item_id,vector_fingerprint,length(vector)
                                                 FROM lab_recall_cache ORDER BY space_id,kind,item_id''')]


def test_fts_is_scoped_and_technical_matches_come_first(store):
    expected = store.import_document('coding', 'Launch details', '入口监听 http://localhost:13002/health，出现 E_CONN-7。',
                                     path=r'C:\Dev\worker\client.py')
    store.import_document('coding', 'Bad port', '入口监听 130020，日志为 E_CONN-70。')
    store.import_document('coding', 'Generic', '入口入口入口，其他指南。')
    journal = store.import_document('journal', 'Private', '旅店字据和 TICKET-837，监听 13002。')

    for query in ('入口一般遇到 E_CONN-7 的时候怎么办', '端口 13002', r'检查 C:\DEV\worker\client.py'):
        hits, mode = _index(store, 'coding', query)
        assert mode == 'keyword'
        assert hits[0][0]['document_id'] == expected['id']
        assert all(item['document_id'] != journal['id'] for item, _ in hits)
    assert _index(store, 'coding', '旅店字据 TICKET-837') == ([], 'keyword')
    assert _index(store, 'journal', '旅店字据')[0][0][0]['document_id'] == journal['id']
    assert _index(store, 'journal', '旅')[0][0][0]['document_id'] == journal['id']
    assert _index(store, 'coding', '入口如何设置权限') == ([], 'keyword')
    with store._db() as db:
        sql = db.execute("SELECT sql FROM sqlite_master WHERE name='lab_recall_fts'").fetchone()[0]
        assert 'USING fts5(' in sql


def test_same_fingerprint_is_reused_in_a_new_process(store):
    item = store.import_document('coding', '睡眠', '可按固定作息并减少午后咖啡因。')
    embedder = CountingEmbedder()
    ranked, mode = _index(store, 'coding', '难以入睡如何调整？', embedder)
    assert mode == 'hybrid' and ranked[0][0]['document_id'] == item['id']
    assert embedder.documents == ['睡眠\n可按固定作息并减少午后咖啡因。']
    assert _cache(store) == [('coding', 'document', ranked[0][0]['id'], 'test-model:v1', 2048)]

    # 新 Python 进程中编码文档会直接失败；命中证明不是进程内缓存。
    code = '''
import sys
from lab.search_index import ScopedIndex
from lab.store import LabStore
class RestartedEmbedder:
    def health(self):
        return {'semantic': True, 'space_id': 'test-model:v1'}
    def encode_query(self, text):
        return [1.0] + [0.0] * 511
    def encode_documents(self, texts):
        raise AssertionError('sqlite restart unexpectedly re-encoded documents')
store = LabStore(sys.argv[1])
ranks, mode = ScopedIndex(store).rank('coding', '难以入睡如何调整？', store.list_retrievable('coding'), RestartedEmbedder())
assert mode == 'hybrid' and ranks[0][0]['document_id'] == sys.argv[2]
'''
    child = subprocess.run([sys.executable, '-B', '-c', code, str(store.path), item['id']],
                           cwd=Path(__file__).resolve().parents[1], capture_output=True,
                           encoding='utf-8', timeout=15)
    assert child.returncode == 0, child.stdout + child.stderr

    replacement = CountingEmbedder('test-model:v2')
    assert _index(store, 'coding', '作息', replacement)[1] == 'hybrid'
    assert replacement.documents == embedder.documents
    assert _cache(store)[0][-2:] == ('test-model:v2', 2048)


def test_same_id_body_change_refreshes_fts_and_vector(store):
    doc = store.import_document('coding', 'collector', '旧错误 ERROR-301 不再有效。')
    embedder = CountingEmbedder()
    old_items = store.list_retrievable('coding')
    assert _index(store, 'coding', 'ERROR-301', embedder, items=old_items)[0]
    with store._db(write=True) as db:
        db.execute('UPDATE document_chunks SET content=? WHERE document_id=?',
                   ('修正：新错误 WARN-807 才有效。', doc['id']))
    new_items = store.list_retrievable('coding')
    assert new_items[0]['id'] == old_items[0]['id']
    assert _index(store, 'coding', 'ERROR-301', items=old_items) == ([], 'none')
    assert _index(store, 'coding', 'ERROR-301') == ([], 'keyword')
    hits, mode = _index(store, 'coding', 'WARN-807', embedder, items=new_items)
    assert hits[0][0] is new_items[0] and mode == 'hybrid'
    assert embedder.documents == ['collector\n旧错误 ERROR-301 不再有效。', 'collector\n修正：新错误 WARN-807 才有效。']


def test_revocation_prunes_and_can_neither_return_nor_repopulate_stale_snapshot(store):
    doc = store.import_document('coding', 'key', 'LOCK-452 可以检索。')
    stale_items = store.list_retrievable('coding')
    assert _index(store, 'coding', 'LOCK-452', CountingEmbedder())[0]
    embedder = CountingEmbedder('replacement:v1', callback=lambda: store.set_document_enabled(
        'coding', doc['id'], enabled=False))
    # 编码期间同步撤回：表明未跨推理持锁，第二次授权阻止写回与返回。
    assert _index(store, 'coding', 'LOCK-452', embedder, items=stale_items) == ([], 'none')
    assert embedder.documents
    assert _cache(store) == []
    assert _index(store, 'coding', 'LOCK-452', embedder, items=stale_items) == ([], 'none')
    assert len(embedder.documents) == 1
    with store._db() as db:
        assert db.execute('SELECT count(*) FROM lab_recall_fts').fetchone()[0] == 0


def test_subsets_and_cutoffs_do_not_rank_or_prune_previously_cached_rows(store):
    conversation = store.create_session('coding', '会话')['id']
    old = store.commit_turn('coding', conversation, '过去', '答', memory_allowed=True,
                            experiences=[{'title': '过去', 'content': 'OLDER-401 服务入口'}])
    recent = store.commit_turn('coding', conversation, '近期', '答', memory_allowed=True,
                               experiences=[{'title': '近期', 'content': 'RECENT-628 服务入口'}])
    doc = store.import_document('coding', '未来', 'ONLY-MATERIAL-26')
    embedder = CountingEmbedder()
    _index(store, 'coding', '查找服务入口', embedder)
    assert len(embedder.documents) == 3
    cache_before = _cache(store)

    eligible = [row for row in store.list_retrievable('coding', before_turn_id=recent['id'])
                if row['kind'] == 'experience']
    assert len(eligible) == 1 and eligible[0]['source_turn_id'] == old['id']
    assert _index(store, 'coding', 'RECENT-628', items=eligible) == ([], 'keyword')
    hits, mode = _index(store, 'coding', 'RECENT-628', embedder, items=eligible)
    assert mode == 'hybrid' and all(item['source_turn_id'] != recent['id'] for item, _ in hits)
    assert _cache(store) == cache_before and len(embedder.documents) == 3
    assert _index(store, 'coding', 'ONLY-MATERIAL-26')[0][0][0]['document_id'] == doc['id']


def test_lexical_original_is_not_embedded_and_small_or_unknown_vectors_stay_in_memory(store):
    session = store.create_session('coding', '编码')['id']
    turn = store.commit_turn('coding', session, '网络排障', '已记录', memory_allowed=True,
                             experiences=[{'title': '网络排障', 'content': '原纪录 CMD-X9Y 与端口 9011。'}])
    store.update_experience_for_turn('coding', session, turn['id'], '检查了网络配置。')
    for embedder in (CountingEmbedder(dimensions=2), CountingEmbedder(fingerprint=None)):
        hits, mode = _index(store, 'coding', 'CMD-X9Y', embedder)
        assert mode == 'hybrid' and hits[0][0]['content'] == '检查了网络配置。'
        assert embedder.documents == ['网络排障\n检查了网络配置。']
        assert _cache(store)[0][-2:] == (None, None)


def test_broken_bge_degrades_to_fts_without_persisting_partial_vectors(store, tmp_path):
    from lab.embedding import LabBgeEmbedder

    broken_dir = tmp_path / 'broken-local-model'
    broken_dir.mkdir()
    (broken_dir / 'config.json').write_text('{invalid json', encoding='utf-8')
    broken = LabBgeEmbedder(broken_dir)
    store.import_document('coding', 'errors', '启动错误：ZEBRA-900。')
    for embedder in (broken, CountingEmbedder(fail=True)):
        hits, mode = _index(store, 'coding', 'ZEBRA-900', embedder)
        assert hits and mode == 'keyword'
        assert _cache(store)[0][-2:] == (None, None)
    assert broken.health()['semantic'] is False
