"""Derived FTS5 and BGE recall for a caller-authorized snapshot of one space."""
from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from hashlib import sha256
import re
import sqlite3
from threading import RLock
from typing import Any, Literal, NamedTuple
import unicodedata

import numpy as np

from db.connection import SQLiteConnection
from ml.embedder import EMBED_DIM, MemoryEmbedder

_Key = tuple[str, str]
_Mode = Literal['hybrid', 'keyword', 'none']
_KINDS = {'episode', 'note_section', 'document_chunk'}
_BLOB_SIZE = EMBED_DIM * 4
_EMBED_BATCH = 32
_LEXICAL_VERSION = b'v1\0'
_HAN = re.compile(r'[\u3400-\u4dbf\u4e00-\u9fff\uf900-\ufaff\U00020000-\U000323af]+')
_TECH = re.compile(r'[a-z0-9_./~][a-z0-9_+.#:/~@%-]*', re.ASCII)
_ATOM = re.compile(r'[a-z0-9]+', re.ASCII)
_EMBED_ERRORS = (RuntimeError, OSError, ValueError, TypeError, ArithmeticError)


def _scope(space_id: str) -> str:
    return 's' + sha256(space_id.encode('utf-8')).hexdigest()


def _exact(word: str) -> str:
    return 'x' + word.encode('ascii').hex()


def _terms(text: str, *, document: bool = False) -> tuple[set[str], ...]:
    text = unicodedata.normalize('NFKC', text).casefold().replace('\\', '/')
    exact, atoms, pairs, singles = set(), set(), set(), set()
    for word in _HAN.findall(text):
        # Hex preserves even Han extensions unknown to unicode61's Unicode tables.
        chars = [f'{ord(char):06x}' for char in word]
        pairs.update('g' + left + right for left, right in zip(chars, chars[1:]))
        if document or len(word) == 1:
            singles.update('h' + char for char in chars)
    for match in _TECH.finditer(text):
        word = match.group().rstrip('.:')
        if not 2 <= len(word) <= 240 or not (parts := _ATOM.findall(word)):
            continue
        exact.add(_exact(word))  # Includes all-letter error codes, e.g. EADDRINUSE.
        atoms.update('a' + part for part in parts if 2 <= len(part) <= 80)
        if document:
            exact.update(_exact(part) for part in parts if part.isdecimal() and 2 <= len(part) <= 8)
            path = [part for part in word.split('/') if part]
            if '/' in word:
                for count in range(1, min(3, len(path)) + 1):
                    suffix = '/'.join(path[-count:])
                    if len(suffix) >= 2:
                        exact.add(_exact(suffix))
    return exact, atoms, pairs, singles


@dataclass(slots=True)
class _Candidate:
    item: dict[str, Any]
    lexical_text: str
    lexical_digest: bytes
    vector_text: str
    vector_digest: bytes


def _candidates(space_id: str, items: Sequence[Mapping[str, Any]]) -> dict[_Key, _Candidate]:
    result = {}
    for source in items:
        item = dict(source)
        if item.get('space_id', space_id) != space_id or item['kind'] not in _KINDS:
            continue
        content = item['content']
        if not content.strip():
            continue
        title = item.get('title') or ''
        lexical_text = '\n'.join((title, item.get('path') or '', content, item.get('lexical_content') or ''))
        vector_text = title + '\n' + content
        result[item['kind'], item['id']] = _Candidate(
            item, lexical_text, sha256(_LEXICAL_VERSION + lexical_text.encode('utf-8')).digest(),
            vector_text, sha256(vector_text.encode('utf-8')).digest(),
        )
    return result


class _Stored(NamedTuple):
    row_id: int
    lexical_digest: bytes
    vector_digest: bytes | None
    fingerprint: str | None
    size: int | None

    def vector_matches(self, candidate: _Candidate, fingerprint: str) -> bool:
        return (self.size == _BLOB_SIZE and self.fingerprint == fingerprint
                and self.vector_digest == candidate.vector_digest)


def _metadata(db: sqlite3.Connection, space_id: str) -> dict[_Key, _Stored]:
    # Read digests (not vector payloads) in the same snapshot used by FTS. Other
    # connections may have replaced or pruned a row since this instance warmed up.
    rows = db.execute('''SELECT kind, item_id, cache_id, lexical_digest, vector_digest,
        vector_fingerprint, length(vector) FROM recall_index_cache WHERE space_id=?''', (space_id,))
    return {(kind, item_id): _Stored(row_id, lexical, vector, fingerprint, size)
            for kind, item_id, row_id, lexical, vector, fingerprint, size in rows}


def _unit_rows(matrix: np.ndarray) -> np.ndarray:
    with np.errstate(over='ignore', invalid='ignore'):
        squared_norms = np.einsum('ij,ij->i', matrix, matrix)
    return np.isclose(squared_norms, 1.0, atol=2e-3)


@dataclass(slots=True)
class _Matrix:
    vectors: np.ndarray
    key_to_row: dict[_Key, int]
    keys: tuple[_Key, ...]
    versions: dict[_Key, tuple[int, bytes]]
    rows: dict[_Key, _Stored]


class SpaceHybridIndex:
    """Never derives access from SQLite or the matrix; callers own authorization."""

    def __init__(self, conn: SQLiteConnection, embedder: MemoryEmbedder):
        self._conn = conn
        self._embedder = embedder
        self._lock = RLock()
        self._matrices: dict[tuple[str, str], _Matrix] = {}

    def _fingerprint(self) -> str | None:
        health = self._embedder.health()
        value = health.get('space_id')
        return value if health.get('semantic') is True and isinstance(value, str) and value else None

    def _encode(self, texts: list[str], fingerprint: str, *, is_query: bool = False) -> np.ndarray | None:
        try:
            vectors = self._embedder.encode_batch(texts, is_query=is_query)
            # MemoryEmbedder can fall back to hash during inference, even in mid-batch.
            if getattr(vectors, 'space_id', fingerprint) != fingerprint or self._fingerprint() != fingerprint:
                return None
            vectors = np.asarray(vectors, dtype='<f4', order='C')
            return vectors if vectors.shape == (len(texts), EMBED_DIM) and _unit_rows(vectors).all() else None
        except _EMBED_ERRORS:
            return None

    def invalidate_space_cache(self, space_id: str | None = None) -> None:
        """Drop one space's in-memory matrices, or all matrices if omitted."""
        with self._lock:
            if space_id is None:
                self._matrices.clear()
            else:
                for key in tuple(self._matrices):
                    if key[0] == space_id:
                        del self._matrices[key]

    def _write(self, db: sqlite3.Connection, space_id: str, candidates: dict[_Key, _Candidate],
               rows: dict[_Key, _Stored], fingerprint: str | None) -> tuple[bool, bool]:
        missing_vectors = [key for key, item in candidates.items()
                           if fingerprint and (key not in rows or not rows[key].vector_matches(item, fingerprint))]
        vectors = {}
        if fingerprint:
            for start in range(0, len(missing_vectors), _EMBED_BATCH):
                batch = missing_vectors[start:start + _EMBED_BATCH]
                encoded = self._encode([candidates[key].vector_text for key in batch], fingerprint)
                if encoded is None:
                    vectors.clear()  # Don't publish a partially re-encoded batch sequence.
                    break
                vectors.update((key, vector.tobytes()) for key, vector in zip(batch, encoded))
        scope = _scope(space_id)
        changed = False
        for key, item in candidates.items():
            row = rows.get(key)
            if row is None:
                row_id = db.execute('''INSERT INTO recall_index_cache(space_id, kind, item_id, lexical_digest)
                    VALUES (?,?,?,?)''', (space_id, *key, item.lexical_digest)).lastrowid
            else:
                row_id = row.row_id
            if row is None or row.lexical_digest != item.lexical_digest:
                if row is not None:
                    db.execute('UPDATE recall_index_cache SET lexical_digest=? WHERE cache_id=?',
                               (item.lexical_digest, row_id))
                    db.execute('DELETE FROM recall_fts WHERE rowid=?', (row_id,))
                tokens = ' '.join(sorted(set().union(*_terms(item.lexical_text, document=True))))
                db.execute('INSERT INTO recall_fts(rowid, scope, tokens) VALUES (?,?,?)', (row_id, scope, tokens))
                changed = True
            if key in vectors:
                db.execute('''UPDATE recall_index_cache SET vector_digest=?, vector_fingerprint=?, vector=?
                    WHERE cache_id=?''', (item.vector_digest, fingerprint, vectors[key], row_id))
                changed = True
            elif row is not None and row.vector_digest is not None and row.vector_digest != item.vector_digest:
                db.execute('''UPDATE recall_index_cache SET vector_digest=NULL, vector_fingerprint=NULL, vector=NULL
                    WHERE cache_id=?''', (row_id,))
                changed = True
        return changed, len(vectors) == len(missing_vectors)

    def _sync(self, space_id: str, candidates: dict[_Key, _Candidate], fingerprint: str | None) -> bool:
        # Caller holds _lock. Drop snapshots only after a successful transaction commit.
        with self._conn._connect(write=True) as db:
            changed, semantic_ok = self._write(db, space_id, candidates, _metadata(db, space_id), fingerprint)
        if changed:
            self.invalidate_space_cache(space_id)
        return semantic_ok

    def sync_items(self, space_id: str, items: Sequence[Mapping[str, Any]]) -> None:
        """Upsert only the supplied items. An incomplete list is not a prune request."""
        candidates = _candidates(space_id, items)
        if candidates:
            with self._lock:
                self._sync(space_id, candidates, self._fingerprint())

    def prune_space(self, space_id: str, valid_keys: set[tuple[str, str]]) -> int:
        """Delete only this space's orphans, using a complete caller-provided key set."""
        with self._lock:
            with self._conn._connect(write=True) as db:
                stale = [(row_id,) for row_id, kind, item_id in db.execute('''
                    SELECT cache_id, kind, item_id FROM recall_index_cache WHERE space_id=?''', (space_id,))
                         if (kind, item_id) not in valid_keys]
                db.executemany('DELETE FROM recall_fts WHERE rowid=?', stale)
                db.executemany('DELETE FROM recall_index_cache WHERE cache_id=?', stale)
            self.invalidate_space_cache(space_id)
            return len(stale)

    def _matrix(self, db: sqlite3.Connection, space_id: str, fingerprint: str,
                rows: dict[_Key, _Stored]) -> _Matrix:
        cache_key = (space_id, fingerprint)
        cached = self._matrices.get(cache_key)
        if cached is not None and cached.rows is rows:
            return cached
        versions = {key: (row.row_id, row.vector_digest) for key, row in rows.items()
                    if row.fingerprint == fingerprint and row.size == _BLOB_SIZE and row.vector_digest is not None}
        if cached is not None and cached.versions == versions:
            cached.rows = rows
            return cached  # Equality checks count, row identity and vector-input digest.

        keys, blobs = [], []
        for kind, item_id, blob in db.execute('''SELECT kind, item_id, vector FROM recall_index_cache
                WHERE space_id=? AND vector_fingerprint=? AND length(vector)=?''',
                                               (space_id, fingerprint, _BLOB_SIZE)):
            key = kind, item_id
            if key in versions and isinstance(blob, bytes):
                keys.append(key)
                blobs.append(blob)
        matrix = np.frombuffer(b''.join(blobs), dtype='<f4').reshape(-1, EMBED_DIM)
        valid = _unit_rows(matrix)
        if not valid.all():
            matrix = matrix[valid]
            keys = [key for key, ok in zip(keys, valid) if ok]
        matrix = np.ascontiguousarray(matrix, dtype=np.float32)
        matrix.setflags(write=False)
        cached = _Matrix(matrix, {key: i for i, key in enumerate(keys)}, tuple(keys), versions, rows)
        self.invalidate_space_cache(space_id)  # Keep only the active fingerprint for this space.
        self._matrices[cache_key] = cached
        return cached

    @staticmethod
    def _lexical(db: sqlite3.Connection, space_id: str, query: str, candidates: dict[_Key, _Candidate],
                 order: dict[_Key, int], top_k: int) -> list[tuple[_Key, int]]:
        if top_k <= 0:
            return []
        groups = [set(sorted(group)[:48]) for group in _terms(query[:2000])]
        terms = sorted(set().union(*groups))
        if not terms:
            return []
        match = f'scope : "{_scope(space_id)}" AND tokens : (' + ' OR '.join(f'"{term}"' for term in terms) + ')'
        hits = []
        # The FTS scan is space-scoped. Do not score or truncate until after intersecting
        # with authorized inputs; global BM25 statistics would also let excluded rows affect rank.
        rows = db.execute('''SELECT cache.kind, cache.item_id, tokens, lexical_digest FROM recall_fts
            JOIN recall_index_cache AS cache ON cache.cache_id = recall_fts.rowid
            WHERE recall_fts MATCH ? AND cache.space_id=?''', (match, space_id))
        for kind, item_id, tokens, digest in rows:
            key = kind, item_id
            candidate = candidates.get(key)
            if candidate is None or candidate.lexical_digest != digest:
                continue
            document = set(tokens.split())
            exact, atoms, pairs, singles = (len(group & document) for group in groups)
            if exact or atoms or pairs >= 2 or (pairs == 1 and len(groups[2]) == 1) or (singles and not groups[2]):
                hits.append((key, exact, 5 * atoms + 4 * pairs + singles))
        hits.sort(key=lambda hit: (-hit[1], -hit[2], order[hit[0]]))
        return [(key, exact) for key, exact, _ in hits[:top_k]]

    def _rank_current(self, db: sqlite3.Connection, space_id: str, query: str,
                      candidates: dict[_Key, _Candidate], rows: dict[_Key, _Stored], *, limit: int,
                      fts_top_k: int, vec_top_k: int, semantic_floor: float,
                      fingerprint: str | None, query_vector: np.ndarray | None
                      ) -> tuple[list[tuple[dict[str, Any], float]], _Mode]:
        order = {key: i for i, key in enumerate(candidates)}
        lexical = self._lexical(db, space_id, query, candidates, order, fts_top_k)
        scores = {key: 1 / (12 + rank) + (0.14 + 0.01 * min(4, exact) if exact else 0.0)
                  for rank, (key, exact) in enumerate(lexical, start=1)}
        semantic = fingerprint is not None and query_vector is not None and self._fingerprint() == fingerprint
        if semantic and vec_top_k > 0:
            cached = self._matrix(db, space_id, fingerprint, rows)
            indices = [i for key, item in candidates.items()
                       if (i := cached.key_to_row.get(key)) is not None and rows[key].vector_matches(item, fingerprint)]
            if indices:
                if len(indices) == len(cached.keys):
                    matrix, keys = cached.vectors, cached.keys
                else:
                    matrix = cached.vectors[indices]
                    keys = [cached.keys[i] for i in indices]
                neighbors = MemoryEmbedder.rank_matrix(query_vector, matrix, vec_top_k, semantic_floor)
                for rank, (i, _) in enumerate(neighbors, start=1):
                    key = keys[i]
                    scores[key] = scores.get(key, 0.0) + 1 / (12 + rank)
        ranked = sorted(scores, key=lambda key: (-scores[key], order[key]))[:limit]
        return [(candidates[key].item, scores[key]) for key in ranked], 'hybrid' if semantic else 'keyword'

    @staticmethod
    def _needs_sync(candidates: dict[_Key, _Candidate], rows: dict[_Key, _Stored], fingerprint: str | None) -> bool:
        return any((row := rows.get(key)) is None or row.lexical_digest != item.lexical_digest
                   or (fingerprint is not None and not row.vector_matches(item, fingerprint))
                   for key, item in candidates.items())

    def rank(self, space_id: str, query: str, authorized_items: Sequence[Mapping[str, Any]], *, limit: int = 5,
             fts_top_k: int = 20, vec_top_k: int = 20, semantic_floor: float = 0.56
             ) -> tuple[list[tuple[dict[str, Any], float]], _Mode]:
        """Rank the current authorized snapshot; a cache hit is not authorization."""
        if limit <= 0 or not query.strip() or not authorized_items:
            return [], 'none'
        candidates = _candidates(space_id, authorized_items)
        if not candidates:
            return [], 'none'
        fingerprint = self._fingerprint()
        query_batch = self._encode([query], fingerprint, is_query=True) if fingerprint else None
        query_vector = query_batch[0] if query_batch is not None else None
        if query_vector is None:
            fingerprint = None
        vector_fingerprint = fingerprint if vec_top_k > 0 else None
        with self._lock:
            # Warm reads only need the covering index for the count. The vector matrix
            # already represents these exact authorized input digests; each FTS hit
            # additionally checks the live row's lexical digest in the read snapshot.
            with self._conn._connect() as db:
                cached = self._matrices.get((space_id, vector_fingerprint)) if vector_fingerprint else None
                if (cached is not None
                        and not self._needs_sync(candidates, cached.rows, vector_fingerprint)
                        and db.execute('SELECT count(*) FROM recall_index_cache WHERE space_id=?',
                                       (space_id,)).fetchone()[0] == len(cached.rows)):
                    rows, dirty = cached.rows, False
                else:
                    rows = _metadata(db, space_id)
                    dirty = self._needs_sync(candidates, rows, vector_fingerprint)
                if not dirty:
                    return self._rank_current(db, space_id, query, candidates, rows, limit=limit,
                                              fts_top_k=fts_top_k, vec_top_k=vec_top_k, semantic_floor=semantic_floor,
                                              fingerprint=fingerprint, query_vector=query_vector)
            if not self._sync(space_id, candidates, vector_fingerprint):
                fingerprint = None
            with self._conn._connect() as db:
                return self._rank_current(db, space_id, query, candidates, _metadata(db, space_id), limit=limit,
                                          fts_top_k=fts_top_k, vec_top_k=vec_top_k, semantic_floor=semantic_floor,
                                          fingerprint=fingerprint, query_vector=query_vector)


