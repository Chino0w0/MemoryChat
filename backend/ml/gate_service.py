from __future__ import annotations

import json
import math
import re
import time
import unicodedata
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

try:
    import torch
except ImportError:  # pragma: no cover - optional backend
    torch = None

from contracts import GateLabel, GateResult
from ml.memory_gate import MemoryGateClassifier


_BACKEND = Literal["lr", "rbt3"]
_EXPLICIT_RE = re.compile(r"(?:记住|记下来|记一下|记到笔记里|remember)", re.IGNORECASE)
_SPLIT_RE = re.compile(r"[。！？!?;；，,：:]+|——+")
_SUBJECT_SPLIT_RE = re.compile(r"[。！？!?;；，,：:]+|——+|但是|不过|然而|而且|(?<!反)而|但")
_THIRD_PERSON = (
    r"我(?:的|有(?:个|一个|位|一位|些|几个)?|一个)?(?:好|老|新|前|男|女|大|小)?(?:室友|同事|朋友|老板|同学|家人|父母|哥哥|姐姐|弟弟|妹妹)"
    r"|(?<![其吉])他(?:们)?|她(?:们)?|别人|网友|同学|有人"
)
_THIRD_PERSON_RE = re.compile(_THIRD_PERSON)
_SUBJECT_RE = re.compile(rf"(?P<third>{_THIRD_PERSON})|(?P<self>我)")
_SELF_REACTION_TARGET_RE = re.compile(
    r"(?:怕|害怕|讨厌|反感|受不了|不喜欢|最烦|烦|不想(?:被|让)?|不希望|希望|期待|需要|喜欢|只要)(?:被|让)?(?:别人|他人|有人)"
)
_PROMPT_RE = re.compile(r"[？?]|哪|什么|还是|第[一二三]|[12]\.|建议|偏好|习惯")
_ENTITY_PROMPT_RE = re.compile(r"偏好|习惯|喜欢|语言|工具|框架|测试库|编辑器|端口|技术栈|prefer|language|tool|port", re.I)
_CONFIRMATION_RE = re.compile(r"^(?:对(?!于|比|象|待)|是的|确认|同意|就用|采用|就选|选第|第[一二三])")
_ENTITY_RE = re.compile(r"[a-zA-Z0-9][a-zA-Z0-9_.+#-]*(?:[ \t]+[a-zA-Z0-9][a-zA-Z0-9_.+#-]*)*")
_CASUAL_RE = re.compile(
    r"(?:(?:谢谢你?|多谢|再见|拜拜|哈哈+|好的?|ok(?:ay)?|thanks|收到|知道了|明白了)[\s!！。,.，、~～?？]*)+",
    re.I,
)
_LABELS: tuple[GateLabel, ...] = ("skip", "profile", "episodic")


def _skip_result() -> GateResult:
    return GateResult(label="skip", confidence=1.0, probs={"skip": 1.0, "profile": 0.0, "episodic": 0.0})


@dataclass(slots=True)
class GateDecisionTrace:
    model_name: str
    label: GateLabel
    confidence: float
    probs: dict[str, float]
    latency_ms: float
    bypassed: bool
    used_context: bool
    skipped_llm_call: bool
    triggered_clause: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "model_name": self.model_name,
            "label": self.label,
            "confidence": self.confidence,
            "probs": dict(self.probs),
            "latency_ms": self.latency_ms,
            "bypassed": self.bypassed,
            "used_context": self.used_context,
            "skipped_llm_call": self.skipped_llm_call,
            "triggered_clause": self.triggered_clause,
        }


class TorchRbt3GateClassifier:
    """Local three-layer BERT classifier; accepts only a tensor state dict."""

    def __init__(self, checkpoint: str | Path):
        if torch is None:
            raise RuntimeError("PyTorch is not installed")
        # GHSA-63cw-57p8-fm3p and GHSA-v32g-mr63-3j83 also affect weights-only loads.
        version = re.fullmatch(r"(\d+)\.(\d+)\.(\d+)(?:\+[^ ]+)?", torch.__version__)
        current = tuple(map(int, version.groups())) if version else (0, 0, 0)
        if current < (2, 10, 0) or (2, 14, 0) <= current < (2, 15, 0):
            raise RuntimeError("PyTorch version does not support safe gate checkpoint loading")
        checkpoint = Path(checkpoint)
        directory = checkpoint.parent
        cfg = json.loads((directory / "config.json").read_text(encoding="utf-8"))
        self.width, self.heads, intermediate, self.max_tokens, vocab_size, type_vocab = (
            cfg[key] for key in ("hidden_size", "num_attention_heads", "intermediate_size",
                                 "max_position_embeddings", "vocab_size", "type_vocab_size")
        )
        self.eps = float(cfg["layer_norm_eps"])
        self.threshold = float(cfg.get("threshold", 0.45))
        if (cfg.get("model_type", "bert") != "bert" or cfg.get("hidden_act", "gelu") != "gelu"
                or cfg["num_hidden_layers"] != 3 or cfg.get("position_embedding_type", "absolute") != "absolute"
                or any(type(n) is not int or n <= 0 for n in
                       (self.width, self.heads, intermediate, self.max_tokens, vocab_size, type_vocab))
                or self.width % self.heads or self.max_tokens < 2 or not 0 <= self.threshold <= 1
                or not math.isfinite(self.eps) or self.eps <= 0):
            raise ValueError("Unsupported RBT3 BERT configuration")

        words = (directory / "vocab.txt").read_text(encoding="utf-8").splitlines()
        self.vocab = {word: idx for idx, word in enumerate(words)}
        if len(self.vocab) != vocab_size or len(words) != vocab_size:
            raise ValueError("RBT3 vocabulary does not match configuration")
        self.cls, self.sep, self.unk = (self.vocab[t] for t in ("[CLS]", "[SEP]", "[UNK]"))

        loaded = torch.load(checkpoint, map_location="cpu", weights_only=True)
        if not isinstance(loaded, dict) or any(
            not isinstance(key, str) or type(value) is not torch.Tensor for key, value in loaded.items()
        ):
            raise ValueError("RBT3 checkpoint must be a tensor state dict")
        state = {key.removeprefix("bert."): value for key, value in loaded.items()}
        if len(state) != len(loaded):
            raise ValueError("Ambiguous RBT3 tensor names")

        width = self.width
        required = {
            "embeddings.word_embeddings.weight": (vocab_size, width),
            "embeddings.position_embeddings.weight": (self.max_tokens, width),
            "embeddings.token_type_embeddings.weight": (type_vocab, width),
        }

        def pair(stem, weight_shape, bias_size):
            required[stem + ".weight"] = weight_shape
            required[stem + ".bias"] = (bias_size,)

        pair("embeddings.LayerNorm", (width,), width)
        for layer in range(3):
            stem = f"encoder.layer.{layer}."
            for name in ("query", "key", "value"):
                pair(stem + "attention.self." + name, (width, width), width)
            pair(stem + "attention.output.dense", (width, width), width)
            pair(stem + "attention.output.LayerNorm", (width,), width)
            pair(stem + "intermediate.dense", (intermediate, width), intermediate)
            pair(stem + "output.dense", (width, intermediate), width)
            pair(stem + "output.LayerNorm", (width,), width)
        self.has_pooler = any(f"pooler.dense.{part}" in state for part in ("weight", "bias"))
        if self.has_pooler:
            pair("pooler.dense", (width, width), width)
        pair("classifier", (len(_LABELS), width), len(_LABELS))
        self.state = {}
        for name, shape in required.items():
            value = state[name]
            if value.shape != shape or value.layout != torch.strided or not value.is_floating_point():
                raise ValueError(f"Invalid RBT3 tensor: {name}")
            value = value.detach().float()
            if not torch.isfinite(value).all().item():
                raise ValueError(f"Non-finite RBT3 tensor: {name}")
            self.state[name] = value

    def _tokenize(self, text: str) -> list[int]:
        # BERT basic tokenization (Chinese characters, punctuation, lowercase, accents), then WordPiece.
        chars = []
        for char in text:
            category = unicodedata.category(char)
            if char in " \t\r\n" or category == "Zs":
                chars.append(" ")
                continue
            if category.startswith("C") or char == "\ufffd":
                continue
            code = ord(char)
            chinese = (0x3400 <= code <= 0x4DBF or 0x4E00 <= code <= 0x9FFF
                       or 0x20000 <= code <= 0x2A6DF or 0x2A700 <= code <= 0x2B73F
                       or 0x2B740 <= code <= 0x2B81F or 0x2B820 <= code <= 0x2CEAF
                       or 0xF900 <= code <= 0xFAFF or 0x2F800 <= code <= 0x2FA1F)
            punctuation = (33 <= code <= 47 or 58 <= code <= 64 or 91 <= code <= 96
                           or 123 <= code <= 126 or category.startswith("P"))
            chars.append(f" {char} " if chinese or punctuation else char)
        basic = unicodedata.normalize("NFD", "".join(chars).lower())
        pieces = "".join(c for c in basic if unicodedata.category(c) != "Mn").split()
        ids = [self.cls]
        for piece in pieces:
            remaining = self.max_tokens - 1 - len(ids)
            if remaining <= 0:
                break
            sub = []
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

    def _forward(self, token_ids: list[int]):
        f, state = torch.nn.functional, self.state
        ids = torch.tensor(token_ids, dtype=torch.long, device="cpu")
        length = len(token_ids)

        def linear(tensor, stem):
            return f.linear(tensor, state[stem + ".weight"], state[stem + ".bias"])

        def norm(tensor, stem):
            return f.layer_norm(tensor, (self.width,), state[stem + ".weight"], state[stem + ".bias"], self.eps)

        with torch.inference_mode():
            stem = "embeddings."
            hidden = norm(state[stem + "word_embeddings.weight"][ids]
                          + state[stem + "position_embeddings.weight"][:length]
                          + state[stem + "token_type_embeddings.weight"][0], stem + "LayerNorm")
            for layer in range(3):
                stem = f"encoder.layer.{layer}."
                q, k, v = (linear(hidden, stem + "attention.self." + name)
                           .reshape(length, self.heads, -1).transpose(0, 1)
                           for name in ("query", "key", "value"))
                attention = f.scaled_dot_product_attention(q, k, v)
                attention = attention.transpose(0, 1).reshape(length, self.width)
                hidden = norm(hidden + linear(attention, stem + "attention.output.dense"),
                              stem + "attention.output.LayerNorm")
                ff = linear(f.gelu(linear(hidden, stem + "intermediate.dense")), stem + "output.dense")
                hidden = norm(hidden + ff, stem + "output.LayerNorm")
            cls = linear(hidden[0], "pooler.dense").tanh() if self.has_pooler else hidden[0]
            return linear(cls, "classifier").softmax(dim=-1).tolist()

    def predict(self, text: str) -> GateResult:
        if not (text or "").strip():
            return _skip_result()
        probs = dict(zip(_LABELS, (round(p, 4) for p in self._forward(self._tokenize(text)))))
        if not all(math.isfinite(p) for p in probs.values()):
            raise ValueError("Non-finite RBT3 output")
        best: GateLabel = "profile" if probs["profile"] >= probs["episodic"] else "episodic"
        non_skip = probs["profile"] + probs["episodic"]
        passed = probs[best] > probs["skip"] and (
            probs[best] >= self.threshold or non_skip >= max(self.threshold, 0.80)
        )
        label: GateLabel = best if passed else "skip"
        return GateResult(label=label, confidence=probs[label], probs=probs)


class GateService:
    def __init__(
        self,
        lr_gate: MemoryGateClassifier | None = None,
        *,
        rbt3_checkpoint: Path | None = None,
        preferred_backend: _BACKEND = "lr",
        use_default_lr: bool = True,
    ):
        self.lr_gate = lr_gate if lr_gate is not None else (MemoryGateClassifier() if use_default_lr else None)
        self.rbt3_gate: TorchRbt3GateClassifier | None = None
        if rbt3_checkpoint is not None:
            try:
                self.rbt3_gate = TorchRbt3GateClassifier(rbt3_checkpoint)
            except Exception:
                self.rbt3_gate = None
        self.preferred_backend = preferred_backend

    def health(self) -> dict[str, Any]:
        backends = []
        if self.lr_gate is not None:
            backends.append("lr")
        if self.rbt3_gate is not None:
            backends.append("rbt3")
        active = self._backend_name()
        return {"available": bool(backends), "active_backend": active, "available_backends": backends}

    def _backend_name(self) -> str:
        if self.preferred_backend == "rbt3" and self.rbt3_gate is not None:
            return "rbt3"
        if self.lr_gate is not None:
            return "lr"
        if self.rbt3_gate is not None:
            return "rbt3"
        return "unavailable"

    def _classifier(self) -> tuple[str, Any] | tuple[str, None]:
        name = self._backend_name()
        if name == "rbt3":
            return name, self.rbt3_gate
        if name == "lr":
            return name, self.lr_gate
        return name, None

    @staticmethod
    def _result_trace(name: str, result: GateResult, *, used_context: bool = False, clause: str = "") -> GateDecisionTrace:
        return GateDecisionTrace(
            model_name="unavailable" if name == "unavailable" else f"memory-gate-{name}",
            label=result.label,
            confidence=float(result.confidence),
            probs=dict(result.probs),
            latency_ms=0.0,
            bypassed=False,
            used_context=used_context,
            skipped_llm_call=result.label == "skip",
            triggered_clause=clause[:120],
        )

    @staticmethod
    def _context_fallback_allowed(text: str, previous: str) -> bool:
        if _CONFIRMATION_RE.match(text):
            return True
        if len(text) > 24 or not _ENTITY_PROMPT_RE.search(previous):
            return False
        entity = text.rstrip("。！!. ")
        entity = re.sub(r"^(?:我(?:更)?(?:喜欢|偏好|用)|用|端口[是为]?)|(?:端口|吧)$", "", entity).strip()
        return bool(_ENTITY_RE.fullmatch(entity))

    def evaluate(
        self,
        user_text: str,
        *,
        prev_assistant_text: str | None = None,
        explicit_remember: bool = False,
    ) -> GateDecisionTrace:
        started = time.perf_counter()
        text = (user_text or "").strip()
        backend, classifier = self._classifier()

        def finish(trace: GateDecisionTrace) -> GateDecisionTrace:
            trace.latency_ms = (time.perf_counter() - started) * 1000
            return trace

        def score_clauses(clauses: list[str]) -> tuple[GateResult, str]:
            best, selected = _skip_result(), ""
            for clause in clauses:
                candidate = classifier.predict(clause)
                if candidate.label != "skip" and (not selected or candidate.confidence > best.confidence):
                    best, selected = candidate, clause
            return best, selected

        def is_self_reaction_only(segment: str) -> bool:
            if "我" not in text:
                return False
            reaction_spans = [m.span() for m in _SELF_REACTION_TARGET_RE.finditer(segment)]
            if not reaction_spans:
                return False
            third_matches = list(_THIRD_PERSON_RE.finditer(segment))
            if not third_matches:
                return False
            return all(
                m.group(0) in ("别人", "有人")
                and any(start <= m.start() and m.end() <= end for start, end in reaction_spans)
                for m in third_matches
            )

        # Apply ownership filtering before any full-text prediction or bypass.
        if _THIRD_PERSON_RE.search(text) and not is_self_reaction_only(text):
            clauses = []
            for part in _SUBJECT_SPLIT_RE.split(text):
                subject = _SUBJECT_RE.search(part)
                if (subject and subject.lastgroup == "self") or is_self_reaction_only(part):
                    clauses.append(part.strip())
            if (explicit_remember or _EXPLICIT_RE.search(text)) and clauses:
                remember_prefix = re.compile(
                    r"^\s*(?:请记住|帮我记住|记住|记下来|记一下|记到笔记里|remember)\s*[:：,，]?\s*",
                    re.IGNORECASE,
                )
                valid = [remember_prefix.sub("", clause).strip() for clause in clauses]
                valid = [clause for clause in valid if len(clause) >= 2]
                if valid:
                    return finish(GateDecisionTrace(
                        model_name="explicit-rule", label="profile", confidence=1.0,
                        probs={"skip": 0.0, "profile": 1.0, "episodic": 0.0}, latency_ms=0.0,
                        bypassed=True, used_context=False, skipped_llm_call=False,
                        triggered_clause="，".join(valid)[:120],
                    ))
            result, selected = score_clauses(clauses) if classifier is not None else (_skip_result(), "")
            return finish(self._result_trace(backend, result, clause=selected))

        if explicit_remember or _EXPLICIT_RE.search(text):
            return finish(GateDecisionTrace(
                model_name="explicit-rule", label="profile", confidence=1.0,
                probs={"skip": 0.0, "profile": 1.0, "episodic": 0.0}, latency_ms=0.0,
                bypassed=True, used_context=False, skipped_llm_call=False, triggered_clause=text[:120],
            ))

        if classifier is None or not text or _CASUAL_RE.fullmatch(text):
            return finish(self._result_trace(backend, _skip_result()))

        result = classifier.predict(text)
        clause = ""
        if result.label == "skip":
            clauses = [part.strip() for part in _SPLIT_RE.split(text) if len(part.strip()) >= 4]
            if len(clauses) >= 2:
                candidate, clause = score_clauses(clauses)
                if clause:
                    result = candidate

        previous = " ".join((prev_assistant_text or "").split())
        if result.label == "skip" and len(text) <= 48 and _PROMPT_RE.search(previous):
            contextual = classifier.predict(f"我选择：{text}（针对：{previous[:180]}）")
            if contextual.label == "skip" and self._context_fallback_allowed(text, previous):
                # Keep the raw model probabilities; the downstream organizer still checks ownership.
                non_skip_prob = max(contextual.probs.get("profile", 0.0), contextual.probs.get("episodic", 0.0))
                contextual = GateResult(label="episodic", confidence=max(0.55, non_skip_prob), probs=contextual.probs)
            if contextual.label != "skip":
                return finish(self._result_trace(backend, contextual, used_context=True, clause=text))

        return finish(self._result_trace(backend, result, clause=clause))

    def predict(self, text: str) -> GateResult:
        _, classifier = self._classifier()
        return classifier.predict(text) if classifier is not None else _skip_result()

