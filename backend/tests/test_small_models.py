import numpy as np
from pathlib import Path
from ml.memory_gate import MemoryGateClassifier
from ml.embedder import MemoryEmbedder


def test_memory_gate_three_class_predictions(tmp_path: Path):
    gate = MemoryGateClassifier()

    assert gate.predict("哈哈哈好的谢谢，帮我写一段快速排序代码").label == "skip"

    profile_res = gate.predict("我是计算机专业学生，平时写Python后端偏爱用FastAPI")
    assert profile_res.label == "profile"
    assert profile_res.confidence >= 0.45

    episodic_res = gate.predict("下周五之前我要提交综合实习报告，这几天都在赶进度")
    assert episodic_res.label == "episodic"
    assert episodic_res.confidence >= 0.45

    model_file = tmp_path / "gate.joblib"
    gate.save(model_file)
    reloaded = MemoryGateClassifier(model_path=model_file)
    assert reloaded.predict("我平时喝咖啡只喝无糖美式").label == "profile"


def test_embedder_blob_roundtrip_and_hybrid_retrieval():
    embedder = MemoryEmbedder(use_bge_if_cached=False)
    vec = embedder.encode("用户后端开发偏爱 FastAPI 框架")
    assert vec.shape == (512,)
    assert vec.dtype == np.float32
    assert abs(float(np.linalg.norm(vec)) - 1.0) < 1e-4

    blob = embedder.to_blob(vec)
    assert len(blob) > vec.nbytes
    assert embedder.from_blob(blob).space_id == embedder.health()["space_id"]
    assert not embedder.health()["semantic"]
    assert np.allclose(vec, embedder.from_blob(blob))

    memories = [
        {
            "id": "m_fastapi",
            "layer": "episodic",
            "category": "preference",
            "content": "后端开发偏爱使用 FastAPI 与 Pydantic",
            "embedding_blob": embedder.to_blob(embedder.encode("后端开发偏爱使用 FastAPI 与 Pydantic")),
            "is_enabled": True,
            "is_pinned": False,
            "status": "active",
        },
        {
            "id": "m_coffee",
            "layer": "episodic",
            "category": "habit",
            "content": "每天早上喝一杯无糖冰美式咖啡",
            "embedding_blob": embedder.to_blob(embedder.encode("每天早上喝一杯无糖冰美式咖啡")),
            "is_enabled": True,
            "is_pinned": False,
            "status": "active",
        },
        {
            "id": "m_disabled",
            "layer": "episodic",
            "category": "preference",
            "content": "FastAPI 路由喜欢拆成单文件",
            "embedding_blob": embedder.to_blob(embedder.encode("FastAPI 路由喜欢拆成单文件")),
            "is_enabled": False,
            "is_pinned": False,
            "status": "active",
        },
    ]

    hits = embedder.retrieve(query="帮我用 FastAPI 写一个后端接口", memories=memories, top_k=2, threshold=0.15)
    hit_ids = [h["id"] for h in hits]
    assert "m_fastapi" in hit_ids
    assert "m_disabled" not in hit_ids
    assert hits[0]["id"] == "m_fastapi"


def test_unknown_spaces_use_original_text_only(monkeypatch):
    emb = MemoryEmbedder(use_bge_if_cached=False)
    good = emb.to_blob(emb.encode("FastAPI"))
    legacy = emb.encode("完全无关").tobytes()
    foreign = emb.to_blob(emb.encode("完全无关")).replace(b"hash-512:v1", b"other-model")
    blobs = [legacy, foreign, good, good[:-1]]
    rows = [dict(id=str(i), layer="episodic", content="FastAPI", embedding_blob=b) for i, b in enumerate(blobs)]
    original_encode = emb.encode
    calls = []

    def traced(text, is_query=False):
        calls.append(is_query)
        return original_encode(text, is_query)

    monkeypatch.setattr(emb, "encode", traced)
    hits = emb.retrieve("FastAPI", rows)
    assert len(hits) == 4 and all(h.score == 1.0 for h in hits)
    assert calls == [True, False, False, False]
    assert [row["embedding_blob"] for row in rows] == blobs


def test_mid_retrieval_failure_restarts_and_preserves_vector_provenance(tmp_path, monkeypatch):
    import sys
    from types import SimpleNamespace

    class OfflineModel:
        def __init__(self, path, local_files_only):
            assert path == str(tmp_path) and local_files_only is True

        def encode(self, payload, normalize_embeddings):
            if payload == "失败":
                return np.full(512, np.nan, dtype=np.float32)
            unit = np.zeros(512, dtype=np.float32)
            unit[1] = 1.0
            return unit

    (tmp_path / "config.json").write_bytes(b"{}")
    (tmp_path / "model.safetensors").write_bytes(b"fixture")
    monkeypatch.setitem(sys.modules, "sentence_transformers", SimpleNamespace(SentenceTransformer=OfflineModel))
    emb = MemoryEmbedder(model_dir=tmp_path)
    healthy = emb.health()
    assert healthy["semantic"] and healthy["reason"] is None
    previous = emb.encode("无关文本")
    blob = emb.to_blob(previous)
    rows = [dict(id="a", layer="episodic", content="无关文本", embedding_blob=blob),
            dict(id="b", layer="episodic", content="失败")]
    expected = MemoryEmbedder(False).retrieve("FastAPI", rows, threshold=0)
    assert emb.retrieve("FastAPI", rows, threshold=0) == expected
    assert emb.health()["reason"] == "bge_inference_failed:ValueError"
    assert not emb.health()["semantic"]
    assert emb.to_blob(previous) == blob  # 编码与持久化之间发生降级，也不误标。
    (tmp_path / "model.safetensors").write_bytes(b"other weights")
    assert MemoryEmbedder(model_dir=tmp_path).health()["space_id"] != healthy["space_id"]


def test_plain_text_ranking_stable_ties_and_memory_pin_priority():
    emb = MemoryEmbedder(False)
    docs = [("summary-a", "FastAPI", None), ("summary-b", "FastAPI", None)]
    assert emb.rank_texts("FastAPI", docs, top_k=1, threshold=0.15) == [("summary-a", 1.0)]
    rows = [dict(id=key, layer="episodic", content=text, is_pinned=key.endswith("b")) for key, text, _ in docs]
    assert emb.retrieve("FastAPI", rows, top_k=1)[0].id == "summary-b"
    assert not emb.rank_texts("", docs, top_k=2, threshold=0.15)
