from __future__ import annotations

import hashlib
from pathlib import Path
from statistics import median
import sys
from time import perf_counter

import numpy as np
import pytest

from ml import bge_torch, embedder
from ml.bge_torch import TorchBgeEncoder
from ml.embedder import EMBED_DIM, MemoryEmbedder


@pytest.fixture(scope='module')
def local_bge() -> MemoryEmbedder:
    directory = embedder.REPO_ROOT / 'models' / 'bge-small-zh-v1.5'
    if not directory.is_dir():
        pytest.skip('The optional repository-local BGE checkpoint is not installed')
    with pytest.MonkeyPatch.context() as patch:
        patch.delenv('MEMORYCHAT_BGE_MODEL_DIR', raising=False)
        patch.setitem(sys.modules, 'sentence_transformers', None)
        model = MemoryEmbedder(use_bge_if_cached=True)
    assert model.resolved_model_dir == directory
    assert model.health() == {
        'backend': 'bge-small-zh-v1.5', 'semantic': True, 'reason': None, 'space_id': model.space_id,
    }
    assert isinstance(model._bge_model, TorchBgeEncoder)
    return model


def test_real_bge_semantics_and_batch_provenance(local_bge):
    queries = ['如何治疗高血压', 'FastAPI 怎样写异步路由', '数据库连接超时如何处理']
    documents = [
        '医生建议低盐饮食和降压药来控制血压。',
        '用 Python 的 async def 声明 FastAPI 的路径操作函数。',
        '调大连接池等待时间，排查数据库网络故障。',
        '在博物馆参观古代陶器展览。',
    ]
    matrix = local_bge.encode_batch(documents)
    q = local_bge.encode_batch(queries, is_query=True)
    assert matrix.shape == (4, EMBED_DIM) and matrix.dtype == np.float32
    assert local_bge.encode_batch([]).shape == (0, EMBED_DIM)
    assert np.allclose(np.linalg.norm(matrix, axis=1), 1, atol=1e-5)
    assert np.allclose(np.linalg.norm(q, axis=1), 1, atol=1e-5)
    scores = matrix @ q.T
    assert np.all(scores.diagonal() > scores[-1] + 0.08)
    assert np.allclose(local_bge.encode(queries[0], is_query=True), q[0])
    blob = local_bge.to_blob(matrix[0])
    assert blob == b'MCV\x01' + local_bge.space_id.encode('ascii') + b'\0' + matrix[0].tobytes()
    assert local_bge.from_blob(blob).space_id == local_bge.space_id


def test_weight_fallback_and_fingerprint(local_bge, monkeypatch):
    directory: Path = local_bge.resolved_model_dir
    if not (directory / 'pytorch_model.bin').is_file() or not (directory / 'model.safetensors').is_file():
        pytest.skip('Verifying both weight formats requires both local files')

    def expected_space(filename: str) -> str:
        combined = hashlib.sha256()
        for name in ('config.json', 'vocab.txt', '1_Pooling/config.json', filename):
            with (directory / name).open('rb') as stream:
                combined.update(hashlib.file_digest(stream, 'sha256').digest())
        return 'bge-small-zh-v1.5:torch-cls:v1:' + combined.hexdigest()[:32]

    assert local_bge.space_id == expected_space('model.safetensors')

    def broken_safetensors(*args):
        raise ValueError('corrupt archive')

    monkeypatch.setattr(bge_torch, '_load_safetensors', broken_safetensors)
    bin_model = TorchBgeEncoder(directory)
    assert bin_model.space_id == expected_space('pytorch_model.bin') != local_bge.space_id
    text = '每天早上散步能改善心肺功能。'
    assert np.allclose(bin_model.encode_one(text), local_bge.encode(text), atol=1e-5)


def test_lru_is_bounded_and_returns_independent_vectors(monkeypatch):
    from collections import OrderedDict
    from threading import RLock

    model = TorchBgeEncoder.__new__(TorchBgeEncoder)
    model._lock = RLock()
    model._documents = OrderedDict()
    calls = []

    def encode(texts):
        calls.extend(texts)
        vectors = np.zeros((len(texts), EMBED_DIM), dtype=np.float32)
        vectors[:, 0] = 1.0
        return vectors

    monkeypatch.setattr(model, '_forward', encode)
    model.encode_batch([str(i) for i in range(2048)])
    model.encode_one('0')[0] = 0.0  # Cache hit refreshes recency and returns a copy.
    model.encode_one('new')
    assert len(model._documents) == 2048
    assert model.encode_one('0')[0] == 1.0
    assert calls.count('0') == 1
    model.encode_batch(['1', '1'])
    assert calls.count('1') == 2  # One original miss and one miss after eviction.


def test_rank_texts_rebuilds_foreign_legacy_and_corrupt_vectors(local_bge):
    hash_model = MemoryEmbedder(False)
    query = '如何治疗高血压'
    related = '医生建议低盐饮食和降压药来控制血压。'
    unrelated = '在博物馆参观古代陶器展览。'
    cached = local_bge.to_blob(local_bge.encode(unrelated))
    corrupted = cached[:-4 * EMBED_DIM] + np.full(EMBED_DIM, np.nan, dtype='<f4').tobytes()
    foreign = hash_model.to_blob(hash_model.encode(unrelated))
    legacy = local_bge.encode(unrelated).tobytes()
    results = local_bge.rank_texts(query, [
        ('unrelated', unrelated, cached), ('foreign', related, foreign),
        ('legacy', related, legacy), ('malformed', related, cached[:-1]), ('nan', related, corrupted),
    ], top_k=5, threshold=0)
    assert [key for key, _ in results] == ['foreign', 'legacy', 'malformed', 'nan', 'unrelated']
    assert len({score for _, score in results[:4]}) == 1
    assert not hasattr(local_bge.from_blob(legacy), 'space_id')
    with pytest.raises(ValueError, match='different embedding spaces'):
        local_bge.rank_matrix(local_bge.encode(query, is_query=True), hash_model.encode_batch([unrelated]), 1, 0)


def test_offline_fallback_for_bad_checkpoint(tmp_path, monkeypatch):
    (tmp_path / 'config.json').write_text('{}', encoding='utf-8')
    (tmp_path / 'model.safetensors').write_bytes(b'bad checkpoint')
    monkeypatch.setitem(sys.modules, 'sentence_transformers', None)
    model = MemoryEmbedder(model_dir=tmp_path)
    report = model.health()
    assert report['backend'] == 'hash-512' and not report['semantic']
    assert 'bge_torch_load_failed:' in report['reason'] and 'sentence_transformers_missing' in report['reason']
    actual = model.encode_batch(['FastAPI', '咖啡'], is_query=True)
    assert actual.space_id == model.space_id == 'hash-512:v1'
    assert np.array_equal(actual, MemoryEmbedder(False).encode_batch(['FastAPI', '咖啡']))


def test_torch_inference_failure_retries_entire_ranking(tmp_path, monkeypatch):
    class FailingTorch(TorchBgeEncoder):
        def __init__(self, directory):
            self._space_id = 'bge-test'

        def encode_batch(self, texts):
            if '触发失败' in texts:
                raise RuntimeError('broken inference')
            vectors = np.zeros((len(texts), EMBED_DIM), dtype=np.float32)
            vectors[:, 0] = 1.0
            return vectors

    monkeypatch.setattr(embedder, 'TorchBgeEncoder', FailingTorch)
    monkeypatch.setattr(embedder, 'resolve_cached_bge_dir', lambda _: tmp_path)
    model = MemoryEmbedder()
    previous = model.encode('无关')
    blob = model.to_blob(previous)
    documents = [('cached', '无关', blob), ('trigger', '触发失败', None)]
    expected = MemoryEmbedder(False).rank_texts('FastAPI', documents, 2, 0)
    assert model.rank_texts('FastAPI', documents, 2, 0) == expected
    assert model.health()['reason'] == 'bge_inference_failed:RuntimeError'
    assert model.to_blob(previous) == blob


def test_rank_matrix_10000_vectors_under_50_ms():
    rng = np.random.default_rng(391)
    matrix = rng.standard_normal((10_000, EMBED_DIM), dtype=np.float32)
    matrix /= np.linalg.norm(matrix, axis=1, keepdims=True)
    query = matrix[7000].copy()
    matrix[43] = query  # A tie must maintain input order.
    expected = matrix @ query
    expected_indices = sorted(np.flatnonzero(expected >= 0.1), key=lambda i: -expected[i])[:20]
    MemoryEmbedder.rank_matrix(query, matrix, top_k=20, threshold=0.1)
    times_ms = []
    for _ in range(9):
        start = perf_counter()
        ranked = MemoryEmbedder.rank_matrix(query, matrix, top_k=20, threshold=0.1)
        times_ms.append((perf_counter() - start) * 1000)
    assert [i for i, _ in ranked] == expected_indices
    assert [i for i, _ in ranked[:2]] == [43, 7000]
    assert np.allclose([score for _, score in ranked], expected[expected_indices])
    print(f'10,000 × 512 rank_matrix median: {median(times_ms):.2f} ms')
    assert median(times_ms) < 50, times_ms


def test_embedder_lru_cache_hits_and_returns_isolated_copies():
    model = MemoryEmbedder(use_bge_if_cached=False)
    v1 = model.encode('SQLite WAL 检索性能', is_query=True)
    v2 = model.encode('SQLite WAL 检索性能', is_query=True)
    assert np.array_equal(v1, v2)
    stats = model.cache_stats()
    assert stats['hits'] == 1 and stats['misses'] == 1
    v2[0] = 999.0
    v3 = model.encode('SQLite WAL 检索性能', is_query=True)
    assert np.array_equal(v1, v3) and v3[0] != 999.0
    # Query vs document cache keys remain distinct.
    model.encode('SQLite WAL 检索性能', is_query=False)
    assert model.cache_stats()['misses'] == 2
