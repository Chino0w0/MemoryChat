"""Fine-tune the local RBT3 gate model on CPU without HuggingFace dependencies.

The saved checkpoint uses the tensor state-dict layout consumed by
``backend.ml.gate_service.TorchRbt3GateClassifier``. The backend loads it with
``weights_only=True``.
"""

from __future__ import annotations

import argparse
from collections import Counter
from dataclasses import dataclass
from datetime import datetime, timezone
import hashlib
import json
import math
import os
from pathlib import Path
import random
import re
import shutil
import sys
import time
import unicodedata
from typing import Any, Callable, Sequence

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))
if str(ROOT / "backend") not in sys.path:
    sys.path.insert(0, str(ROOT / "backend"))

from train_memory_gate import (  # noqa: E402
    GateSample,
    LABEL_TO_ID,
    ORDERED_LABELS,
    compute_detailed_metrics,
    load_jsonl_split,
    predict_labels_with_threshold,
    tune_threshold_on_dev,
    verify_split_isolation,
)

DEFAULT_BASE_MODEL = ROOT / "models" / "rbt3"
DEFAULT_DATA_DIR = HERE / "data"
DEFAULT_ARTIFACT_DIR = ROOT / "backend" / "data" / "memory_gate_rbt3"
DEFAULT_CHECKPOINT = DEFAULT_ARTIFACT_DIR / "memory_gate_rbt3.pt"
DEFAULT_SUMMARY = HERE / "reports" / "rbt3_training_summary.json"
DEFAULT_LR_MODEL = ROOT / "backend" / "data" / "memory_gate.joblib"
DEFAULT_LR_SUMMARY = HERE / "reports" / "lr_training_summary.json"
HARD_NEGATIVE_EXPECTED_COUNT = 115
HARD_NEGATIVE_CUES = re.compile(
    r"(他|她|他们|别人|很多人|有些人|网友|新闻|室友|同事|朋友|帮我|请问|怎么|为什么|吗|呢)"
)


class RuleKeywordGateBaseline:
    """Same keyword baseline used by eval_pipeline.py."""

    EPISODIC_KEYWORDS = re.compile(
        r"(最近|近期|这几天|这段时间|这周|下周|这个月|下个月|明天|后天|今晚|周末|打算|准备|计划|正在|刚)"
    )
    PROFILE_KEYWORDS = re.compile(
        r"(我是|我叫|我的名字|喜欢|平时|习惯|每天|经常|常常|住在|老家|专业|工作|上班|养了|过敏|单身|结婚)"
    )

    def predict_label(self, text: str) -> str:
        cleaned = (text or "").strip()
        if len(cleaned) < 4:
            return "skip"
        if self.EPISODIC_KEYWORDS.search(cleaned):
            return "episodic"
        if self.PROFILE_KEYWORDS.search(cleaned):
            return "profile"
        return "skip"

@dataclass(frozen=True)
class EncodedSample:
    sample: GateSample
    token_ids: tuple[int, ...]


class BertTokenizer:
    """BERT basic-tokenizer/WordPiece implementation matching GateService."""

    def __init__(self, vocab_path: Path, max_length: int):
        words = vocab_path.read_text(encoding="utf-8").splitlines()
        self.vocab = {word: idx for idx, word in enumerate(words)}
        self.max_length = max_length
        self.cls = self.vocab["[CLS]"]
        self.sep = self.vocab["[SEP]"]
        self.unk = self.vocab["[UNK]"]
        self.pad = self.vocab.get("[PAD]", 0)

    def tokenize(self, text: str) -> list[int]:
        chars: list[str] = []
        for char in text:
            category = unicodedata.category(char)
            if char in " \t\r\n" or category == "Zs":
                chars.append(" ")
                continue
            if category.startswith("C") or char == "\ufffd":
                continue
            code = ord(char)
            chinese = (
                0x3400 <= code <= 0x4DBF
                or 0x4E00 <= code <= 0x9FFF
                or 0x20000 <= code <= 0x2A6DF
                or 0x2A700 <= code <= 0x2B73F
                or 0x2B740 <= code <= 0x2B81F
                or 0x2B820 <= code <= 0x2CEAF
                or 0xF900 <= code <= 0xFAFF
                or 0x2F800 <= code <= 0x2FA1F
            )
            punctuation = (
                33 <= code <= 47
                or 58 <= code <= 64
                or 91 <= code <= 96
                or 123 <= code <= 126
                or category.startswith("P")
            )
            chars.append(f" {char} " if chinese or punctuation else char)

        basic = unicodedata.normalize("NFD", "".join(chars).lower())
        pieces = "".join(c for c in basic if unicodedata.category(c) != "Mn").split()
        ids = [self.cls]
        for piece in pieces:
            remaining = self.max_length - 1 - len(ids)
            if remaining <= 0:
                break
            sub: list[int] = []
            if len(piece) <= 100:
                start = 0
                while start < len(piece):
                    for end in range(len(piece), start, -1):
                        token = ("##" if start else "") + piece[start:end]
                        if token in self.vocab:
                            sub.append(self.vocab[token])
                            start = end
                            break
                    else:
                        sub = []
                        break
            ids.extend((sub or [self.unk])[:remaining])
        return [*ids, self.sep]

def _require_tensor_state(state: Any, source: Path) -> dict[str, Any]:
    import torch

    if not isinstance(state, dict):
        raise ValueError(f"{source} is not a state dict")
    if any(not isinstance(key, str) or type(value) is not torch.Tensor for key, value in state.items()):
        raise ValueError(f"{source} must contain only tensor entries")
    return state


def build_model(config: dict[str, Any]):
    import torch
    from torch import nn
    import torch.nn.functional as F

    class BertEmbeddings(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.word_embeddings = nn.Embedding(config["vocab_size"], config["hidden_size"], padding_idx=0)
            self.position_embeddings = nn.Embedding(config["max_position_embeddings"], config["hidden_size"])
            self.token_type_embeddings = nn.Embedding(config["type_vocab_size"], config["hidden_size"])
            self.LayerNorm = nn.LayerNorm(config["hidden_size"], eps=float(config["layer_norm_eps"]))
            self.dropout = nn.Dropout(float(config["hidden_dropout_prob"]))

        def forward(self, input_ids, token_type_ids):
            positions = torch.arange(input_ids.shape[1], device=input_ids.device).unsqueeze(0)
            hidden = (
                self.word_embeddings(input_ids)
                + self.position_embeddings(positions)
                + self.token_type_embeddings(token_type_ids)
            )
            return self.dropout(self.LayerNorm(hidden))

    class BertSelfAttention(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.query = nn.Linear(config["hidden_size"], config["hidden_size"])
            self.key = nn.Linear(config["hidden_size"], config["hidden_size"])
            self.value = nn.Linear(config["hidden_size"], config["hidden_size"])
            self.dropout = nn.Dropout(float(config["attention_probs_dropout_prob"]))
            self.heads = int(config["num_attention_heads"])
            self.head_dim = int(config["hidden_size"] // self.heads)

        def forward(self, hidden, attention_mask):
            batch, length, width = hidden.shape
            q = self.query(hidden).view(batch, length, self.heads, self.head_dim).transpose(1, 2)
            k = self.key(hidden).view(batch, length, self.heads, self.head_dim).transpose(1, 2)
            v = self.value(hidden).view(batch, length, self.heads, self.head_dim).transpose(1, 2)
            mask = attention_mask[:, None, None, :].to(torch.bool) if attention_mask is not None else None
            context = F.scaled_dot_product_attention(
                q, k, v, attn_mask=mask, dropout_p=self.dropout.p if self.training else 0.0
            )
            return context.transpose(1, 2).contiguous().view(batch, length, width)

    class BertLayer(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.attention = nn.Module()
            self.attention.self = BertSelfAttention()
            self.attention.output = nn.Module()
            self.attention.output.dense = nn.Linear(config["hidden_size"], config["hidden_size"])
            self.attention.output.LayerNorm = nn.LayerNorm(
                config["hidden_size"], eps=float(config["layer_norm_eps"])
            )
            self.attention.output.dropout = nn.Dropout(float(config["hidden_dropout_prob"]))
            self.intermediate = nn.Module()
            self.intermediate.dense = nn.Linear(config["hidden_size"], config["intermediate_size"])
            self.output = nn.Module()
            self.output.dense = nn.Linear(config["intermediate_size"], config["hidden_size"])
            self.output.LayerNorm = nn.LayerNorm(config["hidden_size"], eps=float(config["layer_norm_eps"]))
            self.output.dropout = nn.Dropout(float(config["hidden_dropout_prob"]))

        def forward(self, hidden, attention_mask):
            attention = self.attention.self(hidden, attention_mask)
            attention = self.attention.output.dropout(self.attention.output.dense(attention))
            hidden = self.attention.output.LayerNorm(hidden + attention)
            intermediate = F.gelu(self.intermediate.dense(hidden))
            output = self.output.dropout(self.output.dense(intermediate))
            return self.output.LayerNorm(hidden + output)

    class BertEncoder(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.layer = nn.ModuleList([BertLayer() for _ in range(config["num_hidden_layers"])])

        def forward(self, hidden, attention_mask):
            for layer in self.layer:
                hidden = layer(hidden, attention_mask)
            return hidden

    class BertPooler(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.dense = nn.Linear(config["hidden_size"], config["hidden_size"])

        def forward(self, hidden):
            return torch.tanh(self.dense(hidden[:, 0]))

    class BertModel(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.embeddings = BertEmbeddings()
            self.encoder = BertEncoder()
            self.pooler = BertPooler()

        def forward(self, input_ids, attention_mask):
            token_type_ids = torch.zeros_like(input_ids)
            hidden = self.embeddings(input_ids, token_type_ids)
            hidden = self.encoder(hidden, attention_mask)
            return self.pooler(hidden)

    class Rbt3ForSequenceClassification(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.bert = BertModel()
            self.dropout = nn.Dropout(float(config["hidden_dropout_prob"]))
            self.classifier = nn.Linear(config["hidden_size"], len(ORDERED_LABELS))

        def forward(self, input_ids, attention_mask):
            pooled = self.dropout(self.bert(input_ids, attention_mask))
            return self.classifier(pooled)

    return Rbt3ForSequenceClassification()


def load_base_weights(model, base_checkpoint: Path) -> dict[str, Any]:
    import torch

    loaded = _require_tensor_state(
        torch.load(base_checkpoint, map_location="cpu", weights_only=True), base_checkpoint
    )
    model_state = model.state_dict()
    matched: dict[str, torch.Tensor] = {}
    for key, value in loaded.items():
        if key in model_state and tuple(value.shape) == tuple(model_state[key].shape):
            matched[key] = value
    missing, unexpected = model.load_state_dict(matched, strict=False)
    missing_bert = [key for key in missing if key.startswith("bert.")]
    if missing_bert:
        raise RuntimeError(f"Base RBT3 checkpoint is missing required weights: {missing_bert}")
    if unexpected:
        raise RuntimeError(f"Unexpected matched weights while loading RBT3: {unexpected}")
    if set(missing) != {"classifier.weight", "classifier.bias"}:
        raise RuntimeError(f"Unexpected missing weights: {missing}")
    return {
        "loaded_tensor_count": len(loaded),
        "transferred_tensor_count": len(matched),
        "ignored_pretraining_heads": sorted(key for key in loaded if key.startswith("cls.")),
    }

def make_loader(encoded: Sequence[EncodedSample], batch_size: int, shuffle: bool, seed: int):
    import torch
    from torch.utils.data import DataLoader, Dataset

    class EncodedDataset(Dataset):
        def __len__(self) -> int:
            return len(encoded)

        def __getitem__(self, index: int):
            row = encoded[index]
            return row.token_ids, LABEL_TO_ID[row.sample.label], index

    def collate(batch):
        sequences, labels, indices = zip(*batch)
        max_length = max(len(sequence) for sequence in sequences)
        input_ids = torch.zeros((len(batch), max_length), dtype=torch.long)
        attention_mask = torch.zeros((len(batch), max_length), dtype=torch.long)
        for row, sequence in enumerate(sequences):
            length = len(sequence)
            input_ids[row, :length] = torch.tensor(sequence, dtype=torch.long)
            attention_mask[row, :length] = 1
        return {
            "input_ids": input_ids,
            "attention_mask": attention_mask,
            "labels": torch.tensor(labels, dtype=torch.long),
            "indices": torch.tensor(indices, dtype=torch.long),
        }

    generator = torch.Generator().manual_seed(seed)
    return DataLoader(
        EncodedDataset(), batch_size=batch_size, shuffle=shuffle, collate_fn=collate, generator=generator
    )


def infer_probabilities(model, encoded: Sequence[EncodedSample], batch_size: int) -> np.ndarray:
    import torch

    loader = make_loader(encoded, batch_size=batch_size, shuffle=False, seed=42)
    chunks: list[np.ndarray] = []
    model.eval()
    with torch.inference_mode():
        for batch in loader:
            logits = model(batch["input_ids"], batch["attention_mask"])
            chunks.append(torch.softmax(logits, dim=-1).cpu().numpy())
    return np.vstack(chunks)


def linear_lambda(step: int, warmup_steps: int, total_steps: int) -> float:
    if warmup_steps > 0 and step < warmup_steps:
        return float(step + 1) / float(warmup_steps)
    decay_steps = max(1, total_steps - warmup_steps)
    return max(0.0, float(total_steps - step) / float(decay_steps))

def train_model(
    model,
    train_rows: Sequence[GateSample],
    dev_rows: Sequence[GateSample],
    tokenizer: BertTokenizer,
    args: argparse.Namespace,
) -> tuple[dict[str, Any], float, int, list[dict[str, Any]], list[dict[str, float]]]:
    import torch
    from torch import nn

    train_encoded = [EncodedSample(row, tuple(tokenizer.tokenize(row.text))) for row in train_rows]
    dev_encoded = [EncodedSample(row, tuple(tokenizer.tokenize(row.text))) for row in dev_rows]
    train_loader = make_loader(train_encoded, batch_size=args.batch_size, shuffle=True, seed=args.seed)

    counts = Counter(row.label for row in train_rows)
    total = len(train_rows)
    class_weights = torch.tensor(
        [total / (len(ORDERED_LABELS) * counts[label]) for label in ORDERED_LABELS],
        dtype=torch.float32,
    )
    criterion = nn.CrossEntropyLoss(weight=class_weights)
    no_decay = ("bias", "LayerNorm.weight", "LayerNorm.bias")
    optimizer = torch.optim.AdamW(
        [
            {
                "params": [p for n, p in model.named_parameters() if not any(tag in n for tag in no_decay)],
                "weight_decay": args.weight_decay,
            },
            {
                "params": [p for n, p in model.named_parameters() if any(tag in n for tag in no_decay)],
                "weight_decay": 0.0,
            },
        ],
        lr=args.lr,
    )
    total_steps = len(train_loader) * args.epochs
    warmup_steps = round(total_steps * args.warmup_ratio)
    scheduler = torch.optim.lr_scheduler.LambdaLR(
        optimizer, lr_lambda=lambda step: linear_lambda(step, warmup_steps, total_steps)
    )

    y_dev = [row.label for row in dev_rows]
    best_state: dict[str, Any] | None = None
    best_f1 = -math.inf
    best_tau = 0.45
    best_epoch = 0
    best_curve: list[dict[str, float]] = []
    history: list[dict[str, Any]] = []

    for epoch in range(1, args.epochs + 1):
        model.train()
        epoch_started = time.perf_counter()
        running_loss = 0.0
        for batch in train_loader:
            optimizer.zero_grad(set_to_none=True)
            logits = model(batch["input_ids"], batch["attention_mask"])
            loss = criterion(logits, batch["labels"])
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()
            scheduler.step()
            running_loss += float(loss.item())

        dev_probs = infer_probabilities(model, dev_encoded, batch_size=args.eval_batch_size)
        tau, curve = tune_threshold_on_dev(
            [row.text for row in dev_rows], y_dev, dev_probs, [str(label) for label in ORDERED_LABELS]
        )
        dev_preds = predict_labels_with_threshold(
            [row.text for row in dev_rows], dev_probs, [str(label) for label in ORDERED_LABELS], tau
        )
        dev_metrics = compute_detailed_metrics(y_dev, dev_preds)
        elapsed = time.perf_counter() - epoch_started
        avg_loss = running_loss / max(1, len(train_loader))
        history.append(
            {
                "epoch": epoch,
                "train_loss": round(avg_loss, 6),
                "dev_macro_f1": dev_metrics["macro_f1"],
                "dev_threshold": tau,
                "elapsed_seconds": round(elapsed, 4),
            }
        )
        print(
            f"[epoch {epoch}/{args.epochs}] loss={avg_loss:.4f} "
            f"dev_macro_f1={dev_metrics['macro_f1']:.4f} tau={tau:.2f} elapsed={elapsed:.1f}s",
            flush=True,
        )
        if dev_metrics["macro_f1"] > best_f1:
            best_f1 = float(dev_metrics["macro_f1"])
            best_tau = float(tau)
            best_epoch = epoch
            best_curve = curve
            best_state = {key: value.detach().cpu().clone() for key, value in model.state_dict().items()}

    if best_state is None:
        raise RuntimeError("No RBT3 checkpoint was selected")
    return best_state, best_tau, best_epoch, history, best_curve

def save_artifacts(
    state: dict[str, Any],
    config: dict[str, Any],
    threshold: float,
    artifact_dir: Path,
    base_vocab: Path,
) -> dict[str, Any]:
    import torch

    artifact_dir.mkdir(parents=True, exist_ok=True)
    checkpoint = artifact_dir / "memory_gate_rbt3.pt"
    words = base_vocab.read_text(encoding="utf-8").splitlines()
    last_index = {word: index for index, word in enumerate(words)}
    used = set(words)
    sanitized_vocab: list[str] = []
    for index, word in enumerate(words):
        if last_index[word] == index:
            sanitized_vocab.append(word)
            continue
        placeholder = f"<unused_vocab_{index}>"
        while placeholder in used:
            placeholder += "_"
        used.add(placeholder)
        sanitized_vocab.append(placeholder)
    if len(set(sanitized_vocab)) != len(sanitized_vocab):
        raise RuntimeError("Could not sanitize duplicate RBT3 vocabulary entries")

    saved_state = {key: value.detach().cpu().contiguous() for key, value in state.items()}
    word_key = "bert.embeddings.word_embeddings.weight"
    embeddings = saved_state[word_key]
    vocab_size = len(sanitized_vocab)
    padded_rows = 0
    if embeddings.shape[0] < vocab_size:
        padded_rows = vocab_size - embeddings.shape[0]
        padding = torch.zeros((padded_rows, embeddings.shape[1]), dtype=embeddings.dtype)
        saved_state[word_key] = torch.cat((embeddings, padding), dim=0)
    elif embeddings.shape[0] != vocab_size:
        raise RuntimeError(
            f"Embedding rows={embeddings.shape[0]} exceed sanitized vocabulary={vocab_size}"
        )

    final_config = dict(config)
    final_config.update(
        {
            "architectures": ["Rbt3ForSequenceClassification"],
            "vocab_size": vocab_size,
            "num_labels": len(ORDERED_LABELS),
            "id2label": {str(index): label for index, label in enumerate(ORDERED_LABELS)},
            "label2id": {label: index for index, label in enumerate(ORDERED_LABELS)},
            "threshold": round(float(threshold), 4),
            "memorychat_gate_format": "torch-rbt3-state-dict-v1",
        }
    )
    torch.save(saved_state, checkpoint)
    (artifact_dir / "config.json").write_text(
        json.dumps(final_config, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    (artifact_dir / "vocab.txt").write_text("\n".join(sanitized_vocab) + "\n", encoding="utf-8")

    loaded = torch.load(checkpoint, map_location="cpu", weights_only=True)
    _require_tensor_state(loaded, checkpoint)
    if set(loaded) != set(saved_state):
        raise RuntimeError("Saved checkpoint keys changed during weights-only load")
    return {
        "checkpoint": str(checkpoint),
        "config": str(artifact_dir / "config.json"),
        "vocab": str(artifact_dir / "vocab.txt"),
        "vocab_size": vocab_size,
        "padded_embedding_rows": padded_rows,
        "checkpoint_size_bytes": checkpoint.stat().st_size,
        "checkpoint_sha256": sha256_file(checkpoint),
        "config_sha256": sha256_file(artifact_dir / "config.json"),
        "vocab_sha256": sha256_file(artifact_dir / "vocab.txt"),
        "weights_only_load_verified": True,
    }


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()

def evaluate_predictions(
    samples: Sequence[GateSample],
    predict_label: Callable[[str], str],
    hard_indices: set[int],
    measure_latency: bool = True,
) -> dict[str, Any]:
    texts = [row.text for row in samples]
    labels = [row.label for row in samples]
    if measure_latency:
        for text in texts[:10]:
            predict_label(text)
    predictions: list[str] = []
    latency_ms: list[float] = []
    for text in texts:
        started = time.perf_counter_ns()
        prediction = predict_label(text)
        latency_ms.append((time.perf_counter_ns() - started) / 1_000_000.0)
        predictions.append(prediction)

    metrics = compute_detailed_metrics(labels, predictions)
    metrics["num_samples"] = len(samples)
    hard_expected = [index for index in range(len(samples)) if index in hard_indices]
    intercepted = sum(predictions[index] == "skip" for index in hard_expected)
    hard_misclassified = Counter(
        predictions[index] for index in hard_expected if predictions[index] != "skip"
    )
    return {
        "full_test": metrics,
        "hard_negative_clue_subset": {
            "definition": "test label=skip AND (source=ai_assistant_hard_neg OR cue regex match)",
            "support": len(hard_expected),
            "intercepted_as_skip": intercepted,
            "interception_rate": round(intercepted / max(1, len(hard_expected)), 6),
            "misclassified_as": dict(sorted(hard_misclassified.items())),
        },
        "single_turn_latency_ms": {
            "status": "measured",
            "samples": len(latency_ms),
            "mean": round(float(np.mean(latency_ms)), 6),
            "p50": round(float(np.percentile(latency_ms, 50)), 6),
            "p95": round(float(np.percentile(latency_ms, 95)), 6),
        },
    }

def verify_backend(checkpoint: Path, artifact_dir: Path, lr_gate, lr_tau: float) -> dict[str, Any]:
    from ml.gate_service import GateService, TorchRbt3GateClassifier

    direct = TorchRbt3GateClassifier(checkpoint)
    direct_result = direct.predict("我是计算机专业学生，平时写 Python 后端")
    service = GateService(lr_gate=lr_gate, rbt3_checkpoint=checkpoint, preferred_backend="rbt3")
    health = service.health()
    if health.get("active_backend") != "rbt3":
        raise RuntimeError(f"GateService did not activate rbt3: {health}")
    trace = service.evaluate("我是计算机专业学生，平时写 Python 后端")
    if trace.model_name != "memory-gate-rbt3":
        raise RuntimeError(f"GateService selected unexpected backend: {trace.model_name}")
    return {
        "torch_classifier_loaded": True,
        "direct_smoke": {
            "label": direct_result.label,
            "confidence": direct_result.confidence,
            "probs": direct_result.probs,
        },
        "gate_service_health": health,
        "gate_service_smoke": {
            "model_name": trace.model_name,
            "label": trace.label,
            "confidence": trace.confidence,
            "used_context": trace.used_context,
        },
        "files": sorted(path.name for path in artifact_dir.iterdir() if path.is_file()),
        "lr_reference_threshold": lr_tau,
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train the Torch RBT3 memory gate on CPU")
    parser.add_argument("--base-model", type=Path, default=DEFAULT_BASE_MODEL)
    parser.add_argument("--data-dir", type=Path, default=DEFAULT_DATA_DIR)
    parser.add_argument("--artifact-dir", type=Path, default=DEFAULT_ARTIFACT_DIR)
    parser.add_argument("--summary-out", type=Path, default=DEFAULT_SUMMARY)
    parser.add_argument("--lr-model", type=Path, default=DEFAULT_LR_MODEL)
    parser.add_argument("--lr-summary", type=Path, default=DEFAULT_LR_SUMMARY)
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--eval-batch-size", type=int, default=64)
    parser.add_argument("--lr", type=float, default=3e-5)
    parser.add_argument("--max-len", type=int, default=80)
    parser.add_argument("--weight-decay", type=float, default=0.01)
    parser.add_argument("--warmup-ratio", type=float, default=0.1)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--threads", type=int, default=min(8, os.cpu_count() or 1))
    return parser.parse_args()

def main() -> None:
    args = parse_args()
    import torch

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.set_num_threads(max(1, args.threads))

    required = [args.base_model / name for name in ("config.json", "vocab.txt", "pytorch_model.bin")]
    missing = [str(path) for path in required if not path.is_file()]
    if missing:
        raise FileNotFoundError(f"Missing RBT3 base model files: {missing}")
    config = json.loads((args.base_model / "config.json").read_text(encoding="utf-8"))
    if config.get("model_type") != "bert" or config.get("num_hidden_layers") != 3:
        raise ValueError("Expected the local three-layer BERT/RBT3 base model")

    splits = {
        "train": load_jsonl_split(args.data_dir / "train.jsonl"),
        "dev": load_jsonl_split(args.data_dir / "dev.jsonl"),
        "test": load_jsonl_split(args.data_dir / "test.jsonl"),
    }
    leakage = verify_split_isolation(splits)
    tokenizer = BertTokenizer(args.base_model / "vocab.txt", max_length=args.max_len)
    model = build_model(config)
    base_load = load_base_weights(model, args.base_model / "pytorch_model.bin")
    print(
        f"Loaded base RBT3: tensors={base_load['loaded_tensor_count']} "
        f"transferred={base_load['transferred_tensor_count']} device=cpu threads={torch.get_num_threads()}",
        flush=True,
    )

    training_started = time.perf_counter()
    best_state, best_tau, best_epoch, history, threshold_curve = train_model(
        model, splits["train"], splits["dev"], tokenizer, args
    )
    training_seconds = time.perf_counter() - training_started
    model.load_state_dict(best_state, strict=True)
    print(f"Selected epoch {best_epoch} with dev tau={best_tau:.2f}", flush=True)

    artifact_info = save_artifacts(
        best_state,
        config=config,
        threshold=best_tau,
        artifact_dir=args.artifact_dir,
        base_vocab=args.base_model / "vocab.txt",
    )

    from ml.gate_service import TorchRbt3GateClassifier
    from ml.memory_gate import MemoryGateClassifier

    rbt3_gate = TorchRbt3GateClassifier(Path(artifact_info["checkpoint"]))
    lr_summary = json.loads(args.lr_summary.read_text(encoding="utf-8"))
    lr_tau = float(lr_summary["calibrated_threshold_tau"])
    lr_gate = MemoryGateClassifier(model_path=args.lr_model, threshold=lr_tau)

    test_rows = splits["test"]
    hard_indices = {
        index
        for index, row in enumerate(test_rows)
        if row.label == "skip" and (row.source == "ai_assistant_hard_neg" or HARD_NEGATIVE_CUES.search(row.text))
    }
    if len(hard_indices) != HARD_NEGATIVE_EXPECTED_COUNT:
        raise RuntimeError(
            f"Expected {HARD_NEGATIVE_EXPECTED_COUNT} hard-negative cues, found {len(hard_indices)}"
        )

    rule_gate = RuleKeywordGateBaseline()
    predictors: dict[str, Callable[[str], str]] = {
        "rule_keyword": rule_gate.predict_label,
        "memory_gate_lr": lambda text: lr_gate.predict(text).label,
        "fine_tuned_rbt3": lambda text: rbt3_gate.predict(text).label,
    }
    evaluations = {
        name: evaluate_predictions(test_rows, predictor, hard_indices)
        for name, predictor in predictors.items()
    }
    for name, result in evaluations.items():
        full = result["full_test"]
        hard = result["hard_negative_clue_subset"]
        latency = result["single_turn_latency_ms"]
        print(
            f"{name}: macro_f1={full['macro_f1']:.4f} hard={hard['intercepted_as_skip']}/{hard['support']} "
            f"p50={latency['p50']:.3f}ms p95={latency['p95']:.3f}ms",
            flush=True,
        )

    backend = verify_backend(Path(artifact_info["checkpoint"]), args.artifact_dir, lr_gate, lr_tau)

    comparison = []
    for name, result in evaluations.items():
        comparison.append(
            {
                "model": name,
                "test_macro_f1": result["full_test"]["macro_f1"],
                "test_accuracy": result["full_test"]["accuracy"],
                "hard_negative_interception_rate": result["hard_negative_clue_subset"]["interception_rate"],
                "hard_negative_intercepted_as_skip": result["hard_negative_clue_subset"]["intercepted_as_skip"],
                "hard_negative_support": result["hard_negative_clue_subset"]["support"],
                "single_turn_p50_ms": result["single_turn_latency_ms"]["p50"],
                "single_turn_p95_ms": result["single_turn_latency_ms"]["p95"],
            }
        )

    dev_encoded = [EncodedSample(row, tuple(tokenizer.tokenize(row.text))) for row in splits["dev"]]
    dev_probs = infer_probabilities(model, dev_encoded, args.eval_batch_size)
    dev_metrics = compute_detailed_metrics(
        [row.label for row in splits["dev"]],
        predict_labels_with_threshold(
            [row.text for row in splits["dev"]], dev_probs, [str(label) for label in ORDERED_LABELS], best_tau
        ),
    )

    summary = {
        "schema": "memorychat.rbt3_training_summary.v1",
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "task": "Fine-tune local RBT3 as a three-class memory gate with pure PyTorch CPU",
        "base_model": {
            "directory": str(args.base_model),
            "config_sha256": sha256_file(args.base_model / "config.json"),
            "vocab_sha256": sha256_file(args.base_model / "vocab.txt"),
            "weights_sha256": sha256_file(args.base_model / "pytorch_model.bin"),
            **base_load,
        },
        "data": {
            "train_samples": len(splits["train"]),
            "dev_samples": len(splits["dev"]),
            "test_samples": len(splits["test"]),
            "train_label_distribution": dict(sorted(Counter(row.label for row in splits["train"]).items())),
            "dev_label_distribution": dict(sorted(Counter(row.label for row in splits["dev"]).items())),
            "test_label_distribution": dict(sorted(Counter(row.label for row in splits["test"]).items())),
            "leakage_verification": leakage,
        },
        "hyperparameters": {
            "epochs": args.epochs,
            "batch_size": args.batch_size,
            "eval_batch_size": args.eval_batch_size,
            "learning_rate": args.lr,
            "max_length": args.max_len,
            "seed": args.seed,
            "optimizer": "AdamW",
            "weight_decay": args.weight_decay,
            "warmup_ratio": args.warmup_ratio,
            "scheduler": "linear warmup then linear decay",
            "loss": "class-weighted cross entropy",
            "input": "raw user text, matching TorchRbt3GateClassifier serving input",
            "device": "cpu",
            "torch_threads": torch.get_num_threads(),
        },
        "training": {
            "training_time_seconds": round(training_seconds, 6),
            "best_epoch": best_epoch,
            "selected_threshold_tau": best_tau,
            "epoch_history": history,
            "threshold_scan_curve": threshold_curve,
            "dev_metrics_at_best_tau": dev_metrics,
        },
        "evaluation_protocol": {
            "test_rows": len(test_rows),
            "hard_negative_clue_support": len(hard_indices),
            "hard_negative_definition": (
                "label=skip AND (source=ai_assistant_hard_neg OR cue regex match from eval_pipeline.py)"
            ),
            "hard_negative_cue_regex": HARD_NEGATIVE_CUES.pattern,
            "latency": "single-text CPU calls after 10 warmups over all 500 test rows",
            "rule_threshold": None,
            "lr_threshold": lr_tau,
            "rbt3_threshold": best_tau,
        },
        "same_protocol_comparison": {
            "test_samples": len(test_rows),
            "hard_negative_clue_count": len(hard_indices),
            "models": comparison,
        },
        "models": evaluations,
        "artifact": artifact_info,
        "backend_verification": backend,
    }
    args.summary_out.parent.mkdir(parents=True, exist_ok=True)
    args.summary_out.write_text(
        json.dumps(summary, indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8"
    )
    print(f"Saved report: {args.summary_out}", flush=True)
    print(f"Saved checkpoint: {artifact_info['checkpoint']}", flush=True)


if __name__ == "__main__":
    main()
