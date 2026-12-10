from __future__ import annotations

from collections import OrderedDict
import hashlib
import json
from math import prod
import os
from pathlib import Path
from threading import RLock
from typing import Any
import unicodedata

import numpy as np

EMBED_DIM = 512


def _load_safetensors(path: Path, torch: Any) -> dict[str, Any]:
    """Read the F32 weights and I64 buffers of the stock BGE checkpoint."""
    with path.open('rb') as stream:
        header_size = int.from_bytes(stream.read(8), 'little')
        if not 0 < header_size <= 100_000_000:
            raise ValueError('Invalid safetensors header length')
        header = json.loads(stream.read(header_size))
        if not isinstance(header, dict):
            raise ValueError('Invalid safetensors header')
        data = bytearray(os.fstat(stream.fileno()).st_size - stream.tell())
        if stream.readinto(data) != len(data):
            raise ValueError('Truncated safetensors data')
    dtypes = {'F32': (torch.float32, 4), 'I64': (torch.int64, 8)}
    state = {}
    spans = []
    for name, info in header.items():
        if name == '__metadata__':
            continue
        dtype, size = dtypes[info['dtype']]
        shape = info['shape']
        start, end = info['data_offsets']
        if (not all(type(dim) is int and dim >= 0 for dim in shape)
                or type(start) is not int or type(end) is not int
                or not 0 <= start <= end <= len(data) or end - start != prod(shape) * size):
            raise ValueError('Invalid safetensors data offsets or shape')
        spans.append((start, end))
        if end == start:
            state[name] = torch.empty(shape, dtype=dtype, device='cpu')
        else:
            state[name] = torch.frombuffer(data, dtype=dtype, count=prod(shape), offset=start).reshape(shape)
    offset = 0
    for start, end in sorted(spans):
        if start != offset:
            raise ValueError('Overlapping or non-contiguous safetensors data offsets')
        offset = end
    if offset != len(data):
        raise ValueError('Unexpected safetensors trailing data')
    return state


class TorchBgeEncoder:
    """从 CPU 权重执行 BERT/CLS 前向；无需 Transformers 或网络。"""

    def __init__(self, model_dir: Path):
        import torch
        import torch.nn.functional as func

        directory = Path(model_dir)
        self.torch, self.func = torch, func
        self._lock = RLock()
        self._documents: OrderedDict[bytes, np.ndarray] = OrderedDict()
        cfg = json.loads((directory / 'config.json').read_text(encoding='utf-8'))
        pooling = json.loads((directory / '1_Pooling' / 'config.json').read_text(encoding='utf-8'))
        self.width, self.heads, self.layers = (int(cfg[key]) for key in
                                              ('hidden_size', 'num_attention_heads', 'num_hidden_layers'))
        self.eps = float(cfg['layer_norm_eps'])
        self.max_tokens = int(cfg['max_position_embeddings'])
        if (cfg['model_type'] != 'bert' or cfg['hidden_act'] != 'gelu' or self.width != EMBED_DIM
                or self.heads <= 0 or self.width % self.heads or self.max_tokens < 2
                or cfg.get('position_embedding_type', 'absolute') != 'absolute' or not pooling['pooling_mode_cls_token']):
            raise ValueError('Unsupported local BGE configuration')
        self.vocab = {word: idx for idx, word in enumerate(
            (directory / 'vocab.txt').read_text(encoding='utf-8').splitlines())}
        self.cls, self.sep, self.pad, self.unk = (self.vocab[t] for t in ('[CLS]', '[SEP]', '[PAD]', '[UNK]'))
        weights = directory / 'model.safetensors'
        fallback = directory / 'pytorch_model.bin'
        if weights.is_file():
            try:
                self.state = _load_safetensors(weights, torch)
            except (OSError, ValueError, RuntimeError, TypeError, KeyError, OverflowError):
                if not fallback.is_file():
                    raise
                weights = fallback
        else:
            weights = fallback
        if weights == fallback:
            self.state = torch.load(weights, map_location='cpu', weights_only=True)
        digest = hashlib.sha256()
        for path in (directory / 'config.json', directory / 'vocab.txt',
                     directory / '1_Pooling' / 'config.json', weights):
            with path.open('rb') as stream:
                digest.update(hashlib.file_digest(stream, 'sha256').digest())
        self._space_id = 'bge-small-zh-v1.5:torch-cls:v1:' + digest.hexdigest()[:32]

    @property
    def space_id(self) -> str:
        return self._space_id

    def encode_one(self, text: str) -> np.ndarray:
        return self.encode_batch([text])[0]

    def encode_batch(self, texts: list[str]) -> np.ndarray:
        if not texts:
            return np.empty((0, EMBED_DIM), dtype=np.float32)
        keys = [hashlib.sha256(text.encode('utf-8')).digest() for text in texts]
        with self._lock:
            found = {key: self._documents[key] for key in keys if key in self._documents}
            missing = list({key: text for key, text in zip(keys, texts) if key not in found}.items())
            for start in range(0, len(missing), 16):
                chunk = missing[start:start + 16]
                vectors = self._forward([text for _, text in chunk])
                if (vectors.shape != (len(chunk), EMBED_DIM) or not np.isfinite(vectors).all()
                        or not np.allclose(np.linalg.norm(vectors, axis=1), 1.0, atol=1e-3)):
                    raise ValueError('Invalid normalized BGE vectors')
                found.update((key, vec.copy()) for (key, _), vec in zip(chunk, vectors))
            for key in keys:
                self._documents[key] = found[key]
                self._documents.move_to_end(key)
                if len(self._documents) > 2048:
                    self._documents.popitem(last=False)
            return np.stack([found[key] for key in keys])

    def _tokenize(self, text: str) -> list[int]:
        # BGE 的 BERT 风格中文切字、小写、去音调字母及贪心 WordPiece。
        text = ''.join(c for c in unicodedata.normalize('NFD', text.lower())
                       if unicodedata.category(c) != 'Mn'
                       and (not unicodedata.category(c).startswith('C') or c in '\t\n\r'))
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

    def _forward(self, texts: list[str]) -> np.ndarray:
        torch, f, state = self.torch, self.func, self.state
        seqs = [self._tokenize(text) for text in texts]
        length = max(map(len, seqs))
        ids = torch.tensor([seq + [self.pad] * (length - len(seq)) for seq in seqs], dtype=torch.long, device='cpu')
        positions = torch.arange(length, device='cpu')
        mask = positions.unsqueeze(0) < torch.tensor([len(seq) for seq in seqs], device='cpu').unsqueeze(1)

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
