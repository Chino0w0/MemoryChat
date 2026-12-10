from __future__ import annotations

from collections import OrderedDict
from functools import lru_cache
import hashlib
import json
from pathlib import Path
from threading import RLock
from typing import Any
import unicodedata

import numpy as np

from ml.embedder import BGE_QUERY_PREFIX, EMBED_DIM, resolve_cached_bge_dir


class EmbeddingUnavailable(RuntimeError):
    """实验检索允许退化为关键词，但不将其称作语义模型。"""


class _TorchBge:
    """从 CPU 权重执行 BERT/CLS 前向；取自离线评测参考实现，不导入评测脚本。"""

    def __init__(self, directory: Path):
        import torch
        import torch.nn.functional as func

        self.torch, self.func = torch, func
        cfg = json.loads((directory / 'config.json').read_text(encoding='utf-8'))
        pooling = json.loads((directory / '1_Pooling' / 'config.json').read_text(encoding='utf-8'))
        self.width, self.heads, self.layers = (int(cfg[key]) for key in
                                              ('hidden_size', 'num_attention_heads', 'num_hidden_layers'))
        self.eps = float(cfg['layer_norm_eps'])
        self.max_tokens = min(192, int(cfg['max_position_embeddings']))
        if (cfg['model_type'] != 'bert' or cfg['hidden_act'] != 'gelu' or self.width != EMBED_DIM
                or self.width % self.heads or not pooling['pooling_mode_cls_token']):
            raise ValueError('Unsupported local BGE configuration')
        self.vocab = {word: idx for idx, word in enumerate(
            (directory / 'vocab.txt').read_text(encoding='utf-8').splitlines())}
        self.cls, self.sep, self.pad, self.unk = (self.vocab[t] for t in ('[CLS]', '[SEP]', '[PAD]', '[UNK]'))
        self.weights = directory / 'model.safetensors'
        safetensors = self.weights
        data = directory / 'pytorch_model.bin'
        if safetensors.is_file():
            try:
                from safetensors.torch import load_file
            except ImportError:
                pass
            else:
                self.state = load_file(str(safetensors), device='cpu')
                return
        self.weights = data
        self.state = torch.load(data, map_location='cpu', weights_only=True)

    def _tokenize(self, text: str) -> list[int]:
        # BGE 的 BERT 风格中文切字、小写、去音调字母及贪心 WordPiece。
        text = ''.join(c for c in unicodedata.normalize('NFD', text.lower())
                       if unicodedata.category(c) != 'Mn' and (not unicodedata.category(c).startswith('C') or c.isspace()))
        ids = [self.cls]
        def pieces():
            word = []
            for c in text:
                code = ord(c)
                chinese = (0x3400 <= code <= 0x4DBF or 0x4E00 <= code <= 0x9FFF
                           or 0x20000 <= code <= 0x2FA1F or 0xF900 <= code <= 0xFAFF)
                punctuation = (33 <= code <= 47 or 58 <= code <= 64 or 91 <= code <= 96
                               or 123 <= code <= 126 or unicodedata.category(c).startswith('P'))
                if c.isspace() or chinese or punctuation:
                    if word:
                        yield ''.join(word)
                        word.clear()
                    if not c.isspace():
                        yield c
                else:
                    word.append(c)
            if word:
                yield ''.join(word)
        for piece in pieces():
            if len(piece) > 100:
                ids.append(self.unk)
            elif piece in self.vocab:
                ids.append(self.vocab[piece])
            else:
                start, sub = 0, []
                while start < len(piece):
                    for end in range(len(piece), start, -1):
                        candidate = ('##' if start else '') + piece[start:end]
                        if candidate in self.vocab:
                            sub.append(self.vocab[candidate])
                            start = end
                            break
                    else:
                        sub = [self.unk]
                        break
                ids.extend(sub[:self.max_tokens - 1 - len(ids)])
            if len(ids) >= self.max_tokens - 1:
                break
        return [*ids, self.sep]

    def encode(self, texts: list[str]) -> np.ndarray:
        torch, f, state = self.torch, self.func, self.state
        seqs = [self._tokenize(text) for text in texts]
        length = max(map(len, seqs))
        ids = torch.tensor([seq + [self.pad] * (length - len(seq)) for seq in seqs], dtype=torch.long)
        positions = torch.arange(length)
        mask = positions.unsqueeze(0) < torch.tensor([len(seq) for seq in seqs]).unsqueeze(1)

        def linear(tensor, stem):
            return f.linear(tensor, state[stem + '.weight'], state[stem + '.bias'])

        def norm(tensor, stem):
            return f.layer_norm(tensor, (self.width,), state[stem + '.weight'], state[stem + '.bias'], self.eps)

        with torch.inference_mode():
            stem = 'embeddings.'
            hidden = state[stem + 'word_embeddings.weight'][ids]
            hidden = norm(hidden + state[stem + 'position_embeddings.weight'][:length]
                          + state[stem + 'token_type_embeddings.weight'][0], stem + 'LayerNorm')
            for layer in range(self.layers):
                stem = f'encoder.layer.{layer}.'
                q, k, v = (linear(hidden, stem + 'attention.self.' + name)
                           .view(len(seqs), length, self.heads, -1).transpose(1, 2)
                           for name in ('query', 'key', 'value'))
                attn = f.scaled_dot_product_attention(q, k, v, attn_mask=mask[:, None, None, :])
                attn = attn.transpose(1, 2).reshape(len(seqs), length, self.width)
                hidden = norm(hidden + linear(attn, stem + 'attention.output.dense'),
                              stem + 'attention.output.LayerNorm')
                feedforward = linear(f.gelu(linear(hidden, stem + 'intermediate.dense')), stem + 'output.dense')
                hidden = norm(hidden + feedforward, stem + 'output.LayerNorm')
            return f.normalize(hidden[:, 0, :], p=2, dim=-1).cpu().numpy().astype(np.float32, copy=False)


class LabBgeEmbedder:
    """默认共享、惰性载入；只能读权重，任何失败均退回可区分的词面检索。"""

    def __init__(self, model_dir: str | Path | None = None):
        self._directory = model_dir
        self._lock = RLock()
        self._encode: Any = None
        self._attempted = False
        self._reason: str | None = 'not_loaded'
        self._space_id: str | None = None
        # 缓存只存向量和文本摘要键，移除来源后无法从缓存召回。
        self._documents: OrderedDict[bytes, np.ndarray] = OrderedDict()

    def _load(self) -> None:
        if self._attempted:
            return
        self._attempted = True
        directory = resolve_cached_bge_dir() if self._directory is None else Path(self._directory)
        if directory is None:
            self._reason = 'model_not_found'
            return
        loader = None
        try:
            # 纯 PyTorch 路径不依赖 transformers/sentence-transformers 或网络。
            model = _TorchBge(directory)
            loader = model.encode
            self._validate(loader(['检索']), 1)
            digest = hashlib.sha256()
            for filename in ('config.json', 'vocab.txt', '1_Pooling/config.json', model.weights.name):
                with (directory / filename).open('rb') as stream:
                    digest.update(hashlib.file_digest(stream, 'sha256').digest())
            self._space_id = 'bge-small-zh-v1.5:torch-cls:v1:' + digest.hexdigest()
        except Exception as exc:
            self._reason = 'bge_load_failed:' + type(exc).__name__
        else:
            self._encode, self._reason = loader, None

    def health(self) -> dict[str, Any]:
        with self._lock:
            self._load()
            enabled = self._encode is not None
            backend = 'bge-small-zh-v1.5' if enabled else 'keyword-only'
            return {'backend': backend, 'backend_name': backend, 'space_id': self._space_id if enabled else None,
                    'semantic': enabled, 'reason': self._reason}

    @property
    def backend_name(self) -> str:
        return self.health()['backend_name']

    @staticmethod
    def _validate(result: Any, count: int) -> np.ndarray:
        vecs = np.asarray(result, dtype=np.float32)
        if (vecs.shape != (count, EMBED_DIM) or not np.isfinite(vecs).all()
                or not np.allclose(np.linalg.norm(vecs, axis=1), 1, atol=1e-3)):
            raise ValueError('Invalid local BGE vectors')
        return vecs

    def _vectors(self, texts: list[str]) -> np.ndarray:
        self._load()
        if self._encode is None:
            raise EmbeddingUnavailable('本地 BGE 不可用。')
        try:
            return self._validate(self._encode(texts), len(texts))
        except Exception as exc:
            self._encode = None
            self._reason = 'bge_inference_failed:' + type(exc).__name__
            self._documents.clear()
            raise EmbeddingUnavailable('本地 BGE 推理失败。') from None

    def encode_query(self, text: str) -> np.ndarray:
        with self._lock:
            return self._vectors([BGE_QUERY_PREFIX + text.strip()[:1000]])[0]

    def encode_documents(self, texts: list[str]) -> np.ndarray:
        if not texts:
            return np.empty((0, EMBED_DIM), dtype=np.float32)
        clipped = [text[:1000] for text in texts]
        keys = [hashlib.sha256(text.encode('utf-8')).digest() for text in clipped]
        with self._lock:
            result = {key: self._documents[key] for key in keys if key in self._documents}
            missing = {key: text for key, text in zip(keys, clipped) if key not in result}
            tasks = list(missing.items())
            for start in range(0, len(tasks), 16):
                batch = tasks[start:start + 16]
                vectors = self._vectors([text for _, text in batch])
                result.update((key, vec) for (key, _), vec in zip(batch, vectors))
            for key in dict.fromkeys(keys):
                self._documents[key] = result[key]
                self._documents.move_to_end(key)
            while len(self._documents) > 2048:
                self._documents.popitem(last=False)
            return np.stack([result[key] for key in keys])


@lru_cache(maxsize=1)
def default_embedder() -> LabBgeEmbedder:
    return LabBgeEmbedder()
