from __future__ import annotations

from collections import OrderedDict
import hashlib
import os
from pathlib import Path
import re
from threading import RLock
from typing import Any

import numpy as np

from contracts import MemoryRecord
from ml.bge_torch import EMBED_DIM as EMBED_DIM, TorchBgeEncoder

BGE_QUERY_PREFIX = "为这个句子生成表示以用于检索相关文章："
STOP_CHARS = set("的了是在我有和就都而及与着或一个把被让给向从到对按请帮再说说看看呢吗吧啊呀哦哈")

REPO_ROOT = Path(__file__).resolve().parents[2]
_MAGIC = b"MCV\x01"
_HASH_SPACE = "hash-512:v1"
_VEC_CACHE_MAX = 256


class _EncodedVector(np.ndarray):
    """让空间标识随 encode 的结果传给 to_blob，而非写入时猜测。"""

    space_id: str

    def __array_finalize__(self, source: np.ndarray | None) -> None:
        space = getattr(source, "space_id", None)
        if space is not None:
            self.space_id = space


def _model_space(directory: Path) -> str:
    # 同名目录并不代表同一模型；指纹覆盖本地权重、分词器和池化配置。
    digest = hashlib.sha256()
    for path in sorted(directory.rglob("*")):
        if path.suffix.lower() not in {".json", ".txt", ".model", ".safetensors", ".bin"} or not path.is_file():
            continue
        digest.update(path.relative_to(directory).as_posix().encode() + b"\0")
        with path.open("rb") as stream:
            digest.update(hashlib.file_digest(stream, "sha256").digest())
    return "bge-small-zh-v1.5:st:v1:" + digest.hexdigest()


def resolve_cached_bge_dir(model_dir: str | Path | None = None) -> Path | None:
    """Locate cached local bge-small-zh-v1.5 directory if present on disk."""
    candidates: list[Path] = []
    if model_dir:
        candidates.append(Path(model_dir))
    env_dir = os.getenv("MEMORYCHAT_BGE_MODEL_DIR", "").strip()
    if env_dir:
        candidates.append(Path(env_dir))
    candidates.append(REPO_ROOT / "models" / "bge-small-zh-v1.5")

    for cand in candidates:
        try:
            if cand.is_dir() and (cand / "config.json").is_file():
                has_weights = any(
                    (cand / fname).is_file()
                    for fname in ("model.safetensors", "pytorch_model.bin", "onnx/model.onnx")
                )
                if has_weights:
                    return cand
        except OSError:
            continue
    return None


def _extract_tokens(text: str) -> set[str]:
    norm = text.lower().strip()
    ascii_words = set(re.findall(r"[a-z0-9_+#.-]{2,}", norm))
    cjk_runs = re.findall(r"[\u4e00-\u9fff]+", norm)
    cjk_grams: set[str] = set()
    for run in cjk_runs:
        filtered = "".join(ch for ch in run if ch not in STOP_CHARS)
        for i in range(len(filtered) - 1):
            cjk_grams.add(filtered[i : i + 2])
        if len(filtered) == 1:
            cjk_grams.add(filtered)
    return ascii_words | cjk_grams


class MemoryEmbedder:
    """Plan A Small Model #2: 512-d semantic embedder (bge-small-zh-v1.5 with deterministic local hashing fallback)."""

    def __init__(
        self,
        use_bge_if_cached: bool = True,
        model_dir: str | Path | None = None,
    ):
        self._lock = RLock()
        self._bge_model: Any = None
        self._vec_cache: OrderedDict[tuple[str, bool, str], np.ndarray] = OrderedDict()
        self._cache_hits = 0
        self._cache_misses = 0
        self.resolved_model_dir = resolve_cached_bge_dir(model_dir) if use_bge_if_cached else None
        self.backend_name = "hash-512"
        self._space_id = _HASH_SPACE
        self._reason = "model_not_found" if use_bge_if_cached else "bge_disabled"
        if self.resolved_model_dir is None:
            return
        try:
            model = TorchBgeEncoder(self.resolved_model_dir)
            model.encode_one("检索")  # 仅有文件或能导入模块都不能证明可推理。
            self._activate(model, model.space_id)
            return
        except Exception as exc:
            torch_reason = f"bge_torch_load_failed:{type(exc).__name__}"

        try:
            from sentence_transformers import SentenceTransformer  # type: ignore

            model = SentenceTransformer(str(self.resolved_model_dir), local_files_only=True)
            self._infer(model, "检索")
            self._activate(model, _model_space(self.resolved_model_dir))
        except ModuleNotFoundError as exc:
            reason = "sentence_transformers_missing" if exc.name == "sentence_transformers" else "dependency_missing"
            self._reason = f"{torch_reason};{reason}"
        except Exception as exc:
            self._reason = f"{torch_reason};bge_load_failed:{type(exc).__name__}"

    def _activate(self, model: Any, space_id: str) -> None:
        self._bge_model = model
        self._space_id = space_id
        self.backend_name = "bge-small-zh-v1.5"
        self._reason = None

    @property
    def space_id(self) -> str:
        with self._lock:
            return self._space_id

    def health(self) -> dict[str, Any]:
        with self._lock:
            return {"backend": self.backend_name, "semantic": self._bge_model is not None,
                    "space_id": self._space_id, "reason": self._reason}

    def cache_stats(self) -> dict[str, int]:
        with self._lock:
            return {"hits": self._cache_hits, "misses": self._cache_misses, "size": len(self._vec_cache)}

    def clear_cache(self) -> None:
        with self._lock:
            self._vec_cache.clear()
            self._cache_hits = 0
            self._cache_misses = 0

    @staticmethod
    def _infer(model: Any, payload: str) -> np.ndarray:
        vec = np.asarray(model.encode(payload, normalize_embeddings=True), dtype=np.float32)
        if vec.shape != (EMBED_DIM,) or not np.isfinite(vec).all() or not np.isclose(np.linalg.norm(vec), 1.0, atol=1e-3):
            raise ValueError("Invalid normalized BGE vector")
        return vec

    def encode(self, text: str, is_query: bool = False) -> np.ndarray:
        return self.encode_batch([text], is_query=is_query)[0]

    def encode_batch(self, texts: list[str], is_query: bool = False) -> np.ndarray:
        cleaned = [(text or "").strip() for text in texts]
        with self._lock:
            if not cleaned:
                vectors = np.empty((0, EMBED_DIM), dtype=np.float32)
            else:
                space = self._space_id
                out: list[np.ndarray | None] = [None] * len(cleaned)
                miss_texts: list[str] = []
                miss_positions: dict[str, list[int]] = {}
                for idx, text in enumerate(cleaned):
                    key = (space, bool(is_query), text)
                    cached = self._vec_cache.get(key)
                    if cached is not None:
                        self._vec_cache.move_to_end(key)
                        self._cache_hits += 1
                        out[idx] = cached
                    else:
                        self._cache_misses += 1
                        if text not in miss_positions:
                            miss_texts.append(text)
                            miss_positions[text] = [idx]
                        else:
                            miss_positions[text].append(idx)

                if miss_texts:
                    if self._bge_model is not None:
                        payloads = [BGE_QUERY_PREFIX + text for text in miss_texts] if is_query else miss_texts
                        try:
                            if isinstance(self._bge_model, TorchBgeEncoder):
                                computed = self._bge_model.encode_batch(payloads)
                            else:
                                computed = np.stack([self._infer(self._bge_model, text) for text in payloads])
                        except Exception as exc:
                            self._bge_model = None
                            self.backend_name = "hash-512"
                            self._space_id = _HASH_SPACE
                            self._reason = f"bge_inference_failed:{type(exc).__name__}"
                            self._vec_cache.clear()
                            computed = np.stack([self._encode_hash(text) for text in cleaned])
                            for text, vec in zip(cleaned, computed):
                                copy = np.asarray(vec, dtype=np.float32).copy()
                                self._put_cache((self._space_id, bool(is_query), text), copy)
                            result = computed.view(_EncodedVector)
                            result.space_id = self._space_id
                            return result
                    else:
                        computed = np.stack([self._encode_hash(text) for text in miss_texts])

                    for text, vec in zip(miss_texts, computed):
                        copy = np.asarray(vec, dtype=np.float32).copy()
                        self._put_cache((self._space_id, bool(is_query), text), copy)
                        for pos in miss_positions[text]:
                            out[pos] = copy

                vectors = np.stack([vec.copy() for vec in out if vec is not None])
            result = vectors.view(_EncodedVector)
            result.space_id = self._space_id
            return result

    def _put_cache(self, key: tuple[str, bool, str], vec: np.ndarray) -> None:
        self._vec_cache[key] = vec
        self._vec_cache.move_to_end(key)
        while len(self._vec_cache) > _VEC_CACHE_MAX:
            self._vec_cache.popitem(last=False)

    @staticmethod
    def _encode_hash(cleaned: str) -> np.ndarray:
        norm = cleaned.lower()
        features: list[tuple[str, float]] = []
        for token in re.findall(r"[a-z0-9_+#.-]{2,}", norm):
            features.append((f"w:{token}", 2.5))
        compact = re.sub(r"\s+", "", norm)
        for n, weight in ((1, 0.4), (2, 1.4), (3, 1.8)):
            for i in range(max(0, len(compact) - n + 1)):
                gram = compact[i : i + n]
                if n == 1 and gram in STOP_CHARS:
                    continue
                features.append((gram, weight))

        vec = np.zeros(EMBED_DIM, dtype=np.float32)
        for feat, weight in features:
            digest = hashlib.blake2b(feat.encode("utf-8"), digest_size=8).digest()
            val = int.from_bytes(digest, "little")
            idx = val % EMBED_DIM
            sign = 1.0 if ((val >> 9) & 1) == 0 else -1.0
            vec[idx] += sign * weight

        norm_val = float(np.linalg.norm(vec))
        if norm_val < 1e-8:
            vec[0] = 1.0
            return vec
        return (vec / norm_val).astype(np.float32)

    @staticmethod
    def to_blob(vec: np.ndarray) -> bytes:
        arr = np.asarray(vec, dtype="<f4")
        if arr.shape != (EMBED_DIM,):
            raise ValueError(f"Expected ({EMBED_DIM},) float32 vector, got {arr.shape}")
        space = getattr(vec, "space_id", None)
        if not space:
            raise ValueError("Cannot persist a vector without encoder provenance; call encode first")
        return _MAGIC + space.encode("ascii") + b"\0" + arr.tobytes()

    @staticmethod
    def from_blob(blob: bytes) -> np.ndarray:
        if len(blob) == EMBED_DIM * 4:  # 旧格式只允许解码，不赋予当前空间身份。
            return np.frombuffer(blob, dtype="<f4").copy()
        header, sep, data = blob.partition(b"\0")
        if not sep or not header.startswith(_MAGIC) or len(data) != EMBED_DIM * 4:
            raise ValueError("Invalid embedding envelope")
        vec = np.frombuffer(data, dtype="<f4").copy().view(_EncodedVector)
        vec.space_id = header[len(_MAGIC):].decode("ascii")
        return vec

    def retrieve(
        self,
        query: str,
        memories: list[MemoryRecord] | list[dict[str, Any]],
        top_k: int = 5,
        threshold: float = 0.15,
    ) -> list[MemoryRecord]:
        coerced = [MemoryRecord.coerce(m) for m in memories]
        eligible = [m for m in coerced if m.status == "active" and m.is_enabled]
        by_id = {item.id: item for item in eligible}
        # 分数相同时维持既有置顶优先；rank_texts 的稳定排序保留输入顺序。
        documents = [(item.id, item.content, item.embedding_blob)
                     for pinned in (True, False) for item in eligible if item.is_pinned == pinned]
        return [by_id[key].without_blob(score=score)
                for key, score in self.rank_texts(query, documents, top_k, threshold)]

    def rank_texts(
        self, query: str, documents: list[tuple[str, str, bytes | None]], top_k: int, threshold: float,
    ) -> list[tuple[str, float]]:
        if not documents or not query.strip():
            return []

        q_vec = self.encode(query, is_query=True)
        space = q_vec.space_id
        header = _MAGIC + space.encode("ascii") + b"\0"
        q_tokens = _extract_tokens(query)

        rows = []
        for _, _, blob in documents:
            if blob and len(blob) == len(header) + EMBED_DIM * 4 and blob.startswith(header):
                rows.append(np.frombuffer(blob, dtype="<f4", count=EMBED_DIM, offset=len(header)))
            else:
                rows.append(np.zeros(EMBED_DIM, dtype=np.float32))
        matrix = np.vstack(rows)
        valid = np.isfinite(matrix).all(axis=1)
        with np.errstate(over="ignore", invalid="ignore"):
            norms = np.sqrt(np.einsum("ij,ij->i", matrix, matrix))
        valid &= np.isclose(norms, 1.0, atol=1e-3)
        missing = np.flatnonzero(~valid)
        if missing.size:
            if space == _HASH_SPACE:
                # Keep the single-item hash path available to callers wrapping encode().
                matrix[missing] = [self.encode(documents[i][1]) for i in missing]
            else:
                rebuilt = self.encode_batch([documents[i][1] for i in missing])
                if rebuilt.space_id != space:
                    # BGE -> hash only happens once; discard the whole mixed-space matrix.
                    return self.rank_texts(query, documents, top_k, threshold)
                matrix[missing] = rebuilt

        vec_scores = np.maximum(0.0, matrix @ q_vec).astype(np.float64)
        if q_tokens:
            divisor = max(1, min(len(q_tokens), 4))
            keywords = np.fromiter(
                (min(1.0, len(q_tokens & _extract_tokens(content)) / divisor) for _, content, _ in documents),
                dtype=np.float64, count=len(documents),
            )
            final_scores = 0.85 * vec_scores + 0.15 * keywords
        else:
            final_scores = 0.85 * vec_scores
        # Preserve the existing threshold-before-rounding and stable rounded-score ordering.
        scored = [(documents[i][0], round(float(final_scores[i]), 4))
                  for i in np.flatnonzero(final_scores >= threshold)]
        scored.sort(key=lambda entry: entry[1], reverse=True)
        return scored[:top_k]

    @staticmethod
    def rank_matrix(
        query_vec: np.ndarray, matrix: np.ndarray, top_k: int, threshold: float,
    ) -> list[tuple[int, float]]:
        """Rank rows of a single-space, L2-normalized matrix by cosine similarity."""
        query_space, matrix_space = getattr(query_vec, "space_id", None), getattr(matrix, "space_id", None)
        if query_space is not None and matrix_space is not None and query_space != matrix_space:
            raise ValueError("Cannot rank vectors from different embedding spaces")
        if top_k <= 0:
            return []
        query = np.asarray(query_vec, dtype=np.float32)
        rows = np.ascontiguousarray(matrix, dtype=np.float32)
        if query.shape != (EMBED_DIM,) or rows.ndim != 2 or rows.shape[1] != EMBED_DIM:
            raise ValueError(f"Expected a ({EMBED_DIM},) query and an (N, {EMBED_DIM}) matrix")
        scores = rows @ query
        eligible = np.flatnonzero(np.isfinite(scores) & (scores >= threshold))
        order = np.argsort(-scores[eligible], kind="stable")[:top_k]
        return [(int(i), float(scores[i])) for i in eligible[order]]
