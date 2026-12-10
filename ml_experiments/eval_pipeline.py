"""在仓库公开样本上分别测门控、给定画像库的检索和按时间回放的证据检索。"""
from __future__ import annotations

import argparse
from collections.abc import Callable
from dataclasses import dataclass
from functools import lru_cache
import hashlib
from importlib import metadata
import inspect
import json
import math
from pathlib import Path
import platform
import random
import re
import sys
import time
from typing import Any

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT / "backend"))
sys.path.insert(0, str(HERE))

from ml.embedder import BGE_QUERY_PREFIX, MemoryEmbedder  # noqa: E402
from ml.memory_gate import GateLabel, MemoryGateClassifier  # noqa: E402
from train_memory_gate import compute_detailed_metrics, load_jsonl_split  # noqa: E402

TOP_K = 5
DISTRACTORS = 24
SEED = 42
DEFAULT_MODEL = ROOT / "backend/data/memory_gate.joblib"
CALIBRATION = HERE / "reports/lr_training_summary.json"


class RuleKeywordGateBaseline:
    """保留关键词对照组，和已保存的门控分类实验使用相同判定规则。"""

    EPISODIC_KEYWORDS = re.compile(
        r"(最近|近期|这几天|这段时间|这周|下周|这个月|下个月|明天|后天|今晚|周末|打算|准备|计划|正在|刚)"
    )
    PROFILE_KEYWORDS = re.compile(
        r"(我是|我叫|我的名字|喜欢|平时|习惯|每天|经常|常常|住在|老家|专业|工作|上班|养了|过敏|单身|结婚)"
    )

    def predict_label(self, text: str) -> GateLabel:
        cleaned = (text or "").strip()
        if len(cleaned) < 4:
            return "skip"
        if self.EPISODIC_KEYWORDS.search(cleaned):
            return "episodic"
        if self.PROFILE_KEYWORDS.search(cleaned):
            return "profile"
        return "skip"


class LocalBgeSmallZhTorchEncoder:
    """本地 CPU 参考编码器，读取 BGE 权重，不访问模型服务。"""

    def __init__(self, model_dir: Path):
        import torch
        from torch import nn
        import torch.nn.functional as F

        self._torch = torch
        self._F = F
        self.model_dir = model_dir
        self.cfg = json.loads((model_dir / "config.json").read_text(encoding="utf-8"))
        self.vocab = self._load_vocab(model_dir / "vocab.txt")
        self.unk_id = self.vocab.get("[UNK]", 100)
        self.cls_id = self.vocab.get("[CLS]", 101)
        self.sep_id = self.vocab.get("[SEP]", 102)
        self.pad_id = self.vocab.get("[PAD]", 0)

        state = torch.load(model_dir / "pytorch_model.bin", map_location="cpu", weights_only=True)
        self.state = state
        self.num_layers = int(self.cfg["num_hidden_layers"])
        self.num_heads = int(self.cfg["num_attention_heads"])
        self.hidden_size = int(self.cfg["hidden_size"])
        self.head_dim = self.hidden_size // self.num_heads
        self.eps = float(self.cfg.get("layer_norm_eps", 1e-12))
        self._nn = nn

    @staticmethod
    def _load_vocab(vocab_path: Path) -> dict[str, int]:
        vocab: dict[str, int] = {}
        for idx, token in enumerate(vocab_path.read_text(encoding="utf-8").splitlines()):
            vocab[token] = idx
        return vocab

    def _tokenize_ids(self, text: str, max_len: int = 128) -> list[int]:
        """标准中文 BERT 字级切分 + 英文数字贪心 WordPiece 分词。"""
        cleaned = text.strip().lower()
        tokens: list[int] = [self.cls_id]
        pattern = re.compile(r"[\u4e00-\u9fff]|[a-z0-9]+|[^\s\u4e00-\u9fffa-z0-9]")

        for piece in pattern.findall(cleaned):
            if len(tokens) >= max_len - 1:
                break
            if piece in self.vocab:
                tokens.append(self.vocab[piece])
                continue
            # 英文长词贪心子词切分 (WordPiece)
            start = 0
            sub_ids: list[int] = []
            while start < len(piece):
                end = len(piece)
                matched_id: int | None = None
                while start < end:
                    substr = piece[start:end] if start == 0 else f"##{piece[start:end]}"
                    if substr in self.vocab:
                        matched_id = self.vocab[substr]
                        break
                    end -= 1
                if matched_id is None:
                    sub_ids = [self.unk_id]
                    break
                sub_ids.append(matched_id)
                start = end
            for sid in sub_ids:
                if len(tokens) < max_len - 1:
                    tokens.append(sid)

        tokens.append(self.sep_id)
        return tokens

    def encode_batch(self, texts: list[str], is_query: bool = False, max_len: int = 128) -> np.ndarray:
        """批量执行 4 层双向 Transformer 前向传播，取 [CLS] 隐状态并做 L2 归一化，输出 (N, 512) float32。"""
        torch = self._torch
        F = self._F
        sd = self.state

        payloads = [f"{BGE_QUERY_PREFIX}{t.strip()}" if is_query else t.strip() for t in texts]
        id_seqs = [self._tokenize_ids(p, max_len=max_len) for p in payloads]
        batch_max = max(len(seq) for seq in id_seqs)

        input_ids = torch.full((len(texts), batch_max), self.pad_id, dtype=torch.long)
        attn_mask = torch.zeros((len(texts), batch_max), dtype=torch.float32)
        for row_idx, seq in enumerate(id_seqs):
            input_ids[row_idx, : len(seq)] = torch.tensor(seq, dtype=torch.long)
            attn_mask[row_idx, : len(seq)] = 1.0

        with torch.no_grad():
            pos_ids = torch.arange(batch_max, dtype=torch.long).unsqueeze(0).expand_as(input_ids)
            tok_type_ids = torch.zeros_like(input_ids)

            hidden = (
                F.embedding(input_ids, sd["embeddings.word_embeddings.weight"])
                + F.embedding(pos_ids, sd["embeddings.position_embeddings.weight"])
                + F.embedding(tok_type_ids, sd["embeddings.token_type_embeddings.weight"])
            )
            hidden = F.layer_norm(
                hidden,
                (self.hidden_size,),
                sd["embeddings.LayerNorm.weight"],
                sd["embeddings.LayerNorm.bias"],
                self.eps,
            )

            # (B, 1, 1, L) 加性注意力掩码：Padding 位置设为 -10000.0
            ext_mask = (1.0 - attn_mask[:, None, None, :]) * -10000.0
            bsz, seq_len, _ = hidden.shape
            scale = 1.0 / math.sqrt(self.head_dim)

            for layer_idx in range(self.num_layers):
                prefix = f"encoder.layer.{layer_idx}"
                q = F.linear(
                    hidden,
                    sd[f"{prefix}.attention.self.query.weight"],
                    sd[f"{prefix}.attention.self.query.bias"],
                )
                k = F.linear(
                    hidden,
                    sd[f"{prefix}.attention.self.key.weight"],
                    sd[f"{prefix}.attention.self.key.bias"],
                )
                v = F.linear(
                    hidden,
                    sd[f"{prefix}.attention.self.value.weight"],
                    sd[f"{prefix}.attention.self.value.bias"],
                )

                q = q.view(bsz, seq_len, self.num_heads, self.head_dim).transpose(1, 2)
                k = k.view(bsz, seq_len, self.num_heads, self.head_dim).transpose(1, 2)
                v = v.view(bsz, seq_len, self.num_heads, self.head_dim).transpose(1, 2)

                scores = torch.matmul(q, k.transpose(-1, -2)) * scale + ext_mask
                probs = torch.softmax(scores, dim=-1)
                ctx = torch.matmul(probs, v).transpose(1, 2).contiguous().view(bsz, seq_len, self.hidden_size)

                attn_out = F.linear(
                    ctx,
                    sd[f"{prefix}.attention.output.dense.weight"],
                    sd[f"{prefix}.attention.output.dense.bias"],
                )
                hidden = F.layer_norm(
                    hidden + attn_out,
                    (self.hidden_size,),
                    sd[f"{prefix}.attention.output.LayerNorm.weight"],
                    sd[f"{prefix}.attention.output.LayerNorm.bias"],
                    self.eps,
                )

                inter = F.gelu(
                    F.linear(
                        hidden,
                        sd[f"{prefix}.intermediate.dense.weight"],
                        sd[f"{prefix}.intermediate.dense.bias"],
                    )
                )
                layer_out = F.linear(
                    inter,
                    sd[f"{prefix}.output.dense.weight"],
                    sd[f"{prefix}.output.dense.bias"],
                )
                hidden = F.layer_norm(
                    hidden + layer_out,
                    (self.hidden_size,),
                    sd[f"{prefix}.output.LayerNorm.weight"],
                    sd[f"{prefix}.output.LayerNorm.bias"],
                    self.eps,
                )

            # BGE 官方池化配置 (`1_Pooling/config.json`): `pooling_mode_cls_token = True` + L2 归一化
            cls_vecs = F.normalize(hidden[:, 0, :], p=2, dim=-1)
            return cls_vecs.cpu().numpy().astype(np.float32)

    def encode_single(self, text: str, is_query: bool = False) -> np.ndarray:
        return self.encode_batch([text], is_query=is_query)[0]


def ratio(n: int, d: int) -> float | None:
    return round(n / d, 6) if d else None


def unmeasured(reason: str) -> dict:
    return {"status": "not_measured", "value": None, "reason": reason}


def fingerprint(file: Path) -> str:
    with file.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def gate_metrics(samples, predict: Callable[[str], str], latency: bool) -> dict:
    texts = [s.text for s in samples]
    labels = [s.label for s in samples]
    predictions = [predict(text) for text in texts]
    cues = re.compile(r"(他|她|他们|别人|很多人|有些人|网友|新闻|室友|同事|朋友|帮我|请问|怎么|为什么|吗|呢)")
    hard = [i for i, s in enumerate(samples) if s.label == "skip" and
            (s.source == "ai_assistant_hard_neg" or cues.search(s.text))]
    metrics = compute_detailed_metrics(labels, predictions)
    metrics.update(status="measured", num_samples=len(samples), hard_negative_support=len(hard),
                   hard_negative_skip_accuracy=ratio(sum(predictions[i] == "skip" for i in hard), len(hard)))
    if latency:
        for text in texts[:10]:
            predict(text)
        ms = []
        for text in texts:
            start = time.perf_counter_ns()
            predict(text)
            ms.append((time.perf_counter_ns() - start) / 1e6)
        metrics["single_turn_latency_ms"] = {"status": "measured", "mean": round(float(np.mean(ms)), 4),
                                             "p50": round(float(np.percentile(ms, 50)), 4),
                                             "p95": round(float(np.percentile(ms, 95)), 4)}
    else:
        metrics["single_turn_latency_ms"] = unmeasured("timing_disabled")
    return metrics


def evaluate_gate(test_path: Path, model_path: Path, latency: bool) -> tuple[dict, Callable | None]:
    samples = load_jsonl_split(test_path)
    if not samples:
        raise ValueError("empty gate test split")
    models = {"rule_keyword": gate_metrics(samples, RuleKeywordGateBaseline().predict_label, latency)}
    # 后端在找不到权重时会训练种子模型；评估不能走这条分支。
    if not model_path.is_file():
        for key in ("lr_tau_045", "lr_reference_tau"):
            models[key] = unmeasured("local_gate_weights_missing")
        return models, None
    tau = float(json.loads(CALIBRATION.read_text(encoding="utf-8"))["calibrated_threshold_tau"])
    if not 0 <= tau <= 1:
        raise ValueError("invalid reference gate threshold")
    for key, threshold in (("lr_tau_045", 0.45), ("lr_reference_tau", tau)):
        gate = MemoryGateClassifier(model_path=model_path, threshold=threshold)
        def predict(text: str, gate=gate) -> str:
            return gate.predict(text).label
        models[key] = {"threshold": threshold, **gate_metrics(samples, predict, latency)}
    return models, predict


class _ProbeVector(np.ndarray):
    # 独立于后端模型的参考实现，不与线上 BGE 或 hash 向量混用或持久化。
    space_id = "offline-probe:bge-small-zh:torch-reference:v1"


class OfflineRetriever(MemoryEmbedder):
    """沿用后端排序与默认阈值；只替换为明确指定的本地编码器。"""

    def __init__(self, bge: LocalBgeSmallZhTorchEncoder | None = None):
        super().__init__(use_bge_if_cached=False)
        if bge is None:
            encode = super().encode
        else:
            def encode(text: str, is_query: bool = False) -> np.ndarray:
                vec = bge.encode_single(text, is_query=is_query)
                if not np.isfinite(vec).all() or not np.isclose(np.linalg.norm(vec), 1.0, atol=1e-3):
                    raise ValueError("invalid local BGE embedding")
                return vec.view(_ProbeVector)
        self.encode = lru_cache(maxsize=2048)(encode)

    def ids(self, query: str, bank: list[dict], top_k: int) -> list[str]:
        return [row.id for row in self.retrieve(query, bank, top_k=top_k)]


@dataclass
class ReferenceCounts:
    replies: int = 0
    references: int = 0
    available: int = 0
    hits: int = 0

    def score(self, target_ids: set[str], available: set[str], retrieved: set[str]) -> None:
        self.replies += bool(target_ids)
        self.references += len(target_ids)
        self.available += len(target_ids & available)
        self.hits += len(target_ids & retrieved)

    def report(self) -> dict:
        return {"status": "measured", "labeled_replies": self.replies, "references": self.references,
                "with_candidate_evidence": self.available, "without_candidate_evidence": self.references - self.available,
                "hits": self.hits, "hits_per_reference": ratio(self.hits, self.references),
                "hits_per_available_reference": ratio(self.hits, self.available)}


def reply_pairs(session: dict):
    turns = session["turns"]
    if not turns or len(turns) % 2:
        raise ValueError("expected complete user/assistant pairs")
    for i in range(0, len(turns), 2):
        user, reply = turns[i:i + 2]
        if user["role"] != "user" or reply["role"] != "assistant":
            raise ValueError("unexpected turn order")
        if not isinstance(user["text"], str) or not user["text"].strip():
            raise ValueError("empty or invalid query")
        for row in (user, reply):
            ids = row["grounded_persona_ids"]
            if not isinstance(ids, list) or any(not isinstance(key, str) or not key for key in ids):
                raise ValueError("expected a list of nonempty persona IDs")
        yield user, reply


def labeled_probe(sessions: list[dict], retrieve: Callable, top_k: int) -> dict:
    # 离线探针可预置标准候选，只回答“已给这些候选，排序能否找到它”。
    pool = {p["fact"] for s in sessions for p in s["user_personas"]}
    rng = random.Random(SEED)
    counts = ReferenceCounts()
    for session in sessions:
        by_fact: dict[str, set[str]] = {}
        for p in session["user_personas"]:
            by_fact.setdefault(p["fact"], set()).add(p["id"])
        other = sorted(pool - by_fact.keys())
        distractors = rng.sample(other, min(DISTRACTORS, len(other)))
        facts = sorted([*by_fact, *distractors])
        bank = [{"id": str(i), "content": fact} for i, fact in enumerate(facts)]
        available = set().union(*by_fact.values())
        for user, reply in reply_pairs(session):
            ids = retrieve(user["text"], bank, top_k)
            retrieved = set().union(*(by_fact.get(facts[int(i)], set()) for i in ids))
            counts.score(set(reply["grounded_persona_ids"]), available, retrieved)
    return {"bank": "provided_labeled_personas_plus_other_session_distractors", "seed": SEED,
            "max_distractors": DISTRACTORS, **counts.report()}


def chronological_replay(sessions: list[dict], retrieve: Callable, top_k: int,
                         keep: Callable[[str], bool]) -> dict:
    counts = ReferenceCounts()
    user_turns = stored = 0
    for session in sessions:
        bank = []
        # 标签是评分员的旁账；写入决策、查询文本和候选内容都看不到标签。
        annotations: dict[str, set[str]] = {}
        available: set[str] = set()
        for user, reply in reply_pairs(session):
            text = user["text"]
            retrieved = retrieve(text, bank, top_k)
            evidence = set().union(*(annotations[key] for key in retrieved))
            counts.score(set(reply["grounded_persona_ids"]), available, evidence)
            # 当前用户的话只在本轮检索结束后才成为后续轮次的候选。
            user_turns += 1
            if keep(text):
                key = str(len(bank))
                bank.append({"id": key, "content": text})
                annotations[key] = set(user["grounded_persona_ids"])
                available.update(annotations[key])
                stored += 1
    return {"initial_entries_per_session": 0, "user_turns": user_turns, "stored_user_turns": stored,
            "write_representation": "verbatim_user_turn_in_memory_only", **counts.report()}


def retrieval_experiments(sessions: list[dict], engine: OfflineRetriever, gate: Callable | None) -> dict:
    return {"status": "measured", "labeled_candidate_probe": labeled_probe(sessions, engine.ids, TOP_K),
            "empty_bank_replay": {
                "store_all_user_turns": chronological_replay(sessions, engine.ids, TOP_K, lambda text: True),
                "store_lr_forwarded_user_turns": chronological_replay(
                    sessions, engine.ids, TOP_K, lambda text: gate(text) != "skip"
                ) if gate else unmeasured("no_measured_gate")}}

def package_version(name: str) -> str | None:
    try:
        return metadata.version(name)
    except metadata.PackageNotFoundError:
        return None


def evaluate(data_dir: Path, model_path: Path, *, with_bge: bool = False,
             measure_latency: bool = False) -> dict:
    test = data_dir / "test.jsonl"
    session_file = data_dir / "dulemon_eval_sessions.jsonl"
    sessions = [json.loads(line) for line in session_file.read_text(encoding="utf-8").splitlines() if line.strip()]
    if not sessions:
        raise ValueError("empty replay fixture")
    models, gate = evaluate_gate(test, model_path, measure_latency)
    hashes = {"test.jsonl": fingerprint(test), "dulemon_eval_sessions.jsonl": fingerprint(session_file),
              "eval_pipeline.py": fingerprint(Path(__file__)), "embedder.py": fingerprint(ROOT / "backend/ml/embedder.py"),
              "memory_gate.py": fingerprint(ROOT / "backend/ml/memory_gate.py"),
              "contracts.py": fingerprint(ROOT / "backend/contracts.py"),
              "train_memory_gate.py": fingerprint(HERE / "train_memory_gate.py")}
    if gate is not None:
        hashes.update(gate_weights=fingerprint(model_path), reference_tau_summary=fingerprint(CALIBRATION))
    engines = {"hash_512": retrieval_experiments(sessions, OfflineRetriever(), gate)}
    bge_dir = ROOT / "models/bge-small-zh-v1.5"
    files = [bge_dir / f for f in ("config.json", "vocab.txt", "pytorch_model.bin")]
    if not with_bge:
        engines["local_bge_torch"] = unmeasured("not_requested")
    elif not all(f.is_file() for f in files):
        engines["local_bge_torch"] = unmeasured("local_bge_files_missing")
    else:
        try:
            import torch
        except ImportError:
            engines["local_bge_torch"] = unmeasured("torch_unavailable")
        else:
            threads = torch.get_num_threads()
            try:
                torch.set_num_threads(1)
                engine = OfflineRetriever(LocalBgeSmallZhTorchEncoder(bge_dir))
                engines["local_bge_torch"] = retrieval_experiments(sessions, engine, gate)
            finally:
                torch.set_num_threads(threads)
            hashes.update({"bge/" + f.name: fingerprint(f) for f in files})
    return {
        "schema": "memorychat.offline_evidence.v1",
        "scope": "public_fixture_component_diagnostics_only",
        "inputs_sha256": hashes,
        "runtime": {"python": platform.python_version(), **{p: package_version(p) for p in
                    ("numpy", "scipy", "scikit-learn", "joblib", "torch")}},
        "protocol": {"sessions": len(sessions), "query": "current_user_text_only", "top_k": TOP_K,
                     "score_cutoff": inspect.signature(MemoryEmbedder.retrieve).parameters["threshold"].default,
                     "score_cutoff_source": "MemoryEmbedder.retrieve default", "gate_timing": measure_latency},
        "gate_classification": models, "retrieval_diagnostics": engines,
        "product_outcomes": {name: unmeasured("no_extractor_or_generator_invoked") for name in
                             ("extraction_quality", "answer_accuracy", "provider_token_usage", "cost_savings")},
    }


def write_report(report: dict, destination: Path | None) -> None:
    payload = json.dumps(report, ensure_ascii=False, sort_keys=True, indent=2, allow_nan=False) + "\n"
    if destination is None:
        sys.stdout.write(payload)
        return
    if destination.resolve().is_relative_to((HERE / "reports").resolve()):
        raise ValueError("historical report directory is reserved")
    # 不覆盖同名文件，包括历史快照。调用者负责选择已存在的输出目录。
    with destination.open("x", encoding="utf-8", newline="\n") as stream:
        stream.write(payload)


def main() -> None:
    parser = argparse.ArgumentParser(description="公开夹具离线诊断，不连接模型服务或应用数据库")
    parser.add_argument("--data-dir", type=Path, default=HERE / "data", help="仅供可信的公开或合成夹具使用")
    parser.add_argument("--model-path", type=Path, default=DEFAULT_MODEL, help="仅加载可信的本地 joblib 文件")
    parser.add_argument("--with-local-bge", action="store_true", help="额外运行仓库本地 BGE 权重")
    parser.add_argument("--measure-gate-latency", action="store_true", help="可选，延迟随机器负载变化")
    parser.add_argument("--out", type=Path, help="新建 UTF-8 JSON；默认只输出到 stdout")
    args = parser.parse_args()
    try:
        report = evaluate(args.data_dir, args.model_path, with_bge=args.with_local_bge,
                          measure_latency=args.measure_gate_latency)
        write_report(report, args.out)
    except (KeyError, ValueError, TypeError, OSError, RuntimeError) as exc:
        # 样本解析和模型加载错误可能携带整行文本或主机路径。
        parser.exit(1, f"离线评估失败（{type(exc).__name__}）：请检查夹具、模型和新文件路径。\n")


if __name__ == "__main__":
    main()
