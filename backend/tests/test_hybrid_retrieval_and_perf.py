from __future__ import annotations

from hashlib import sha256
from time import perf_counter

import numpy as np
import pytest

from db.connection import SQLiteConnection
from memory.hybrid_index import SpaceHybridIndex
from ml.embedder import EMBED_DIM, MemoryEmbedder, resolve_cached_bge_dir


@pytest.fixture
def conn(tmp_path):
    connection = SQLiteConnection(tmp_path / 'hybrid.sqlite3')
    connection.init_db()
    return connection


@pytest.fixture(scope='module')
def local_bge():
    directory = resolve_cached_bge_dir()
    if directory is None:
        pytest.skip('Install the optional local bge-small-zh-v1.5 checkpoint to run real BGE tests')
    model = MemoryEmbedder(model_dir=directory)
    assert model.health()['semantic'] is True, model.health()
    return model


def item(item_id, content, *, space='coding', kind='episode', **fields):
    return {'space_id': space, 'kind': kind, 'id': item_id, 'title': '', 'content': content, **fields}


def ids(ranked):
    return [result['id'] for result, _ in ranked]


def test_local_bge_recalls_a_paraphrase_without_any_lexical_match(conn, local_bge):
    query = '怎样才能把血压降下来？'
    authorized = [
        item('relevant', '医生建议低盐饮食并按处方服用降压药。'),
        item('unrelated', '博物馆正在展出古代青铜器。'),
    ]
    keyword = SpaceHybridIndex(conn, MemoryEmbedder(use_bge_if_cached=False))
    assert keyword.rank('coding', query, authorized) == ([], 'keyword')

    index = SpaceHybridIndex(conn, local_bge)
    ranked, mode = index.rank('coding', query, authorized, vec_top_k=1)
    assert mode == 'hybrid'
    assert ids(ranked) == ['relevant']
    with conn._connect() as db:
        assert [tuple(row) for row in db.execute('''SELECT length(vector), vector_fingerprint
            FROM recall_index_cache ORDER BY item_id''')] == [(2048, local_bge.space_id)] * 2


def test_fts_exact_terms_chinese_and_space_authorization(conn):
    index = SpaceHybridIndex(conn, MemoryEmbedder(use_bge_if_cached=False))
    exact = item('same-id', '绑定 localhost:８０１２ 后进程抛出 eaddrinuse。',
                 kind='document_chunk', path=r'C:\repo\src\server.py')
    neighboring_terms = item('near', '端口 18012 遇到 EADDRINUSE_RETRY 的日志。')
    hidden = item('hidden', 'EADDRINUSE 8012 src/server.py')
    other_space = item('same-id', 'EADDRINUSE 8012 植物摄影', space='journal', kind='document_chunk')
    index.sync_items('coding', [hidden, exact, neighboring_terms, other_space])
    index.sync_items('journal', [other_space])

    ranked, mode = index.rank('coding', '"ＥＡＤＤＲＩＮＵＳＥ" OR 8012', [neighboring_terms, other_space, exact],
                              fts_top_k=1)
    assert mode == 'keyword'
    assert [result for result, _ in ranked] == [exact]
    for query in ('8012', 'EADDRINUSE', 'src/server.py', '抛出', '抛'):
        ranked, _ = index.rank('coding', query, [neighboring_terms, exact], fts_top_k=1)
        assert ids(ranked) == ['same-id']
    assert index.rank('coding', '植物摄影', [exact, other_space]) == ([], 'keyword')
    assert index.rank('coding', '8012', [other_space, item('empty', '  ')]) == ([], 'none')
    assert index.rank('journal', '8012', [exact, other_space])[0][0][0] == other_space
    assert index.rank('coding', '8012', [neighboring_terms]) == ([], 'keyword')


class RecordingEmbedder(MemoryEmbedder):
    """Controllable embeddings for cache/provenance assertions, not semantic validation."""

    def __init__(self):
        self.fingerprint = 'fixture-bge:a'
        self.semantic = True
        self.fail_documents = False
        self.calls = []

    def health(self):
        return {'semantic': self.semantic, 'space_id': self.fingerprint}

    def encode_batch(self, texts, is_query=False):
        self.calls.append((tuple(texts), is_query))
        if not is_query and self.fail_documents:
            self.semantic = False
            self.fingerprint = 'hash-512:v1'
        vectors = np.zeros((len(texts), EMBED_DIM), dtype=np.float32)
        for i, text in enumerate(texts):
            vectors[i, 1 if 'changed' in text else 0] = 1
        return vectors


def test_cache_updates_pruning_and_strict_vector_subset(conn):
    model = RecordingEmbedder()
    index = SpaceHybridIndex(conn, model)
    first = item('id', 'port 8012')
    second = item('id', 'EADDRINUSE', kind='note_section')
    other = item('id', 'journal 8012', space='journal')
    assert index.rank('coding', '', [first]) == ([], 'none')
    assert index.rank('coding', '8012', []) == ([], 'none')
    assert index.rank('coding', '8012', [first], limit=0) == ([], 'none')
    assert not model.calls

    index.sync_items('coding', [first, second])
    index.sync_items('journal', [other])
    index.sync_items('coding', [first])
    assert model.calls == [(('\nport 8012', '\nEADDRINUSE'), False), (('\njournal 8012',), False)]
    ranked, mode = index.rank('coding', 'unmatched', [second], vec_top_k=1)
    assert mode == 'hybrid'
    assert [result for result, _ in ranked] == [second]  # First row must not occupy the Top-1 slot.
    index.rank('journal', 'unmatched', [other])
    fingerprint = model.fingerprint
    cached = index._matrices['coding', fingerprint]
    assert cached.vectors.flags.c_contiguous and not cached.vectors.flags.writeable
    index.rank('coding', 'unmatched', [second])
    assert index._matrices['coding', fingerprint] is cached

    changed = {**first, 'content': 'changed port 9034'}
    assert index.rank('coding', '8012', [changed], semantic_floor=0.8) == ([], 'hybrid')
    assert index._matrices['coding', fingerprint] is not cached
    assert model.calls.count((('\nchanged port 9034',), False)) == 1
    before = len(model.calls)
    index.sync_items('coding', [{**changed, 'path': '/var/log/new-path.txt'}])
    assert len(model.calls) == before  # Path changes affect FTS but not the vector input.

    assert index.prune_space('coding', {('note_section', 'id')}) == 1
    assert index.prune_space('coding', {('note_section', 'id')}) == 0
    assert ('coding', fingerprint) not in index._matrices
    assert ('journal', fingerprint) in index._matrices
    with conn._connect() as db:
        rows = db.execute('''SELECT space_id, kind, item_id FROM recall_index_cache
            JOIN recall_fts ON recall_fts.rowid = recall_index_cache.cache_id ORDER BY space_id''')
        assert [tuple(row) for row in rows] == [('coding', 'note_section', 'id'), ('journal', 'episode', 'id')]
        assert db.execute('SELECT count(*) FROM recall_fts').fetchone()[0] == 2

    index.invalidate_space_cache('journal')
    assert ('journal', fingerprint) not in index._matrices
    assert index.rank('journal', '8012', [other])[0][0][0] == other
    index.invalidate_space_cache()
    assert not index._matrices



def test_another_index_replacing_a_row_with_the_same_key_refreshes_warm_matrix(conn):
    model = RecordingEmbedder()
    index = SpaceHybridIndex(conn, model)
    first = item('shared', 'port 8012')
    updated = item('shared', 'changed port 8083')
    assert ids(index.rank('coding', 'unmatched', [first])[0]) == ['shared']
    cached = index._matrices['coding', model.fingerprint]

    writer = SpaceHybridIndex(SQLiteConnection(conn.db_path), model)
    writer.sync_items('coding', [updated])
    assert index.rank('coding', 'unmatched', [updated]) == ([], 'hybrid')
    assert index._matrices['coding', model.fingerprint] is not cached
    assert index.rank('coding', '8012', [updated], vec_top_k=0) == ([], 'hybrid')


def test_model_changes_and_hash_fallback_never_mix_vector_spaces(conn):
    model = RecordingEmbedder()
    index = SpaceHybridIndex(conn, model)
    first = item('first', '绑定端口 8012')
    second = item('second', '端口 8077')
    assert index.rank('coding', '8012', [first])[1] == 'hybrid'
    old_fingerprint = model.fingerprint
    model.fingerprint = 'fixture-bge:b'
    assert index.rank('coding', '8012', [first])[1] == 'hybrid'
    assert ('coding', old_fingerprint) not in index._matrices

    model.fail_documents = True
    ranked, mode = index.rank('coding', '8077', [first, second])
    assert mode == 'keyword' and ids(ranked) == ['second']
    with conn._connect() as db:
        assert [tuple(row) for row in db.execute('''SELECT item_id, vector_fingerprint, length(vector)
            FROM recall_index_cache ORDER BY item_id''')] == [('first', 'fixture-bge:b', 2048), ('second', None, None)]


def test_10000_vectors_end_to_end_warm_hybrid_p95_under_150_ms(conn, local_bge, record_property):
    count = 10_000
    authorized = [item(str(i), f'例行检查记录 编号 {i}' + (' 部署文档' if i % 50 == 0 else '')) for i in range(count)]
    authorized[-2] = item('semantic', '检查监听套接字是否已被另一个进程占用。')
    authorized[-1] = item('literal', '部署文档: 本服务监听端口 8012；EADDRINUSE。')
    other = item('foreign', '部署文档: EADDRINUSE 8012', space='journal')
    keyword = SpaceHybridIndex(conn, MemoryEmbedder(use_bge_if_cached=False))
    keyword.sync_items('coding', authorized)
    keyword.sync_items('journal', [other])

    # Prebuilt corpus isolates the warm request budget from offline document encoding.
    # Two seed rows use real model vectors; the remaining normalized rows supply the load.
    rng = np.random.default_rng(32)
    matrix = rng.standard_normal((count, EMBED_DIM), dtype=np.float32)
    matrix /= np.linalg.norm(matrix, axis=1, keepdims=True)
    matrix[-2:] = local_bge.encode_batch(['\n' + row['content'] for row in authorized[-2:]])
    fingerprint = local_bge.space_id
    with conn._connect(write=True) as db:
        db.executemany('''UPDATE recall_index_cache SET vector_digest=?, vector_fingerprint=?, vector=?
            WHERE space_id='coding' AND kind='episode' AND item_id=?''',
                       ((sha256(('\n' + row['content']).encode()).digest(), fingerprint,
                         vec.astype('<f4', copy=False).tobytes(), row['id']) for row, vec in zip(authorized, matrix)))
        db.execute('''UPDATE recall_index_cache SET vector_digest=?, vector_fingerprint=?, vector=?
            WHERE space_id='journal' AND item_id='foreign' ''',
                   (sha256(('\n' + other['content']).encode()).digest(), fingerprint,
                    matrix[-1].astype('<f4', copy=False).tobytes()))
    index = SpaceHybridIndex(conn, local_bge)
    query = '部署文档：端口 8012 已被其他进程占用，如何排查？'
    # Keep queries distinct so BGE encodes them instead of serving its own text cache.
    for i in range(3):
        index.rank('coding', f'{query}（预热 {i}）', authorized)
    assert index._matrices['coding', fingerprint].vectors.shape == (count, EMBED_DIM)
    elapsed = []
    for suffix in '甲乙丙丁戊己庚辛壬癸子丑寅卯辰巳午未申酉戌亥春夏秋冬东西南北':
        start = perf_counter()
        ranked, mode = index.rank('coding', f'{query}（{suffix}）', authorized)
        elapsed.append((perf_counter() - start) * 1000)
        assert mode == 'hybrid' and ids(ranked)[0] == 'literal'
        assert 'semantic' in ids(ranked)
    p95 = float(np.percentile(elapsed, 95))
    record_property('warm_hybrid_p95_ms', round(p95, 2))
    print(f'10,000-vector warm end-to-end hybrid P95: {p95:.2f} ms')
    assert p95 < 150, f'Warm 10,000-vector hybrid P95 {p95:.2f} ms exceeds the 150 ms budget'
