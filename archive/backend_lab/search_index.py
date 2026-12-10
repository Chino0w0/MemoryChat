from __future__ import annotations

from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from hashlib import sha256
import json
import math
import re
import struct
import unicodedata


# 只由实验库初始化调用。FTS 保留检索词，不复制正式正文或聊天回执。
INDEX_SCHEMA = '''
CREATE TABLE lab_recall_cache (
    cache_id INTEGER PRIMARY KEY,
    space_id TEXT NOT NULL,
    kind TEXT NOT NULL,
    item_id TEXT NOT NULL,
    lexical_digest BLOB NOT NULL,
    vector_digest BLOB,
    vector_fingerprint TEXT,
    vector BLOB CHECK (vector IS NULL OR length(vector) = 2048),
    UNIQUE (space_id, kind, item_id)
);
CREATE VIRTUAL TABLE lab_recall_fts USING fts5(scope, tokens, tokenize='unicode61');
'''

_DIM = 512
_VECTOR = struct.Struct('<512f')
_LEXICAL_VERSION = 1
_SEMANTIC_FLOOR = 0.62
_SQL_BATCH = 200               # 低于默认 SQLite 绑定参数上限。
_EMBED_BATCH = 32
_HAN = re.compile(r'[\u3400-\u4dbf\u4e00-\u9fff\uf900-\ufaff\U00020000-\U000323af]+')
_TECH = re.compile(r'[a-z0-9_./~][a-z0-9_+.#:/~@%-]*', re.ASCII)
_ATOM = re.compile(r'[a-z0-9]+', re.ASCII)
_CONTENT_KEYS = ('title', 'path', 'content', 'lexical_content')
_SOURCE_KEYS = ('source_turn_id', 'source_message_id', 'source_session_id', 'document_id', 'suggestion_id', 'revision')


def _key(item: Mapping) -> tuple[str, str]:
    return item['kind'], item['id']


def _bits(item: Mapping) -> tuple[str, ...]:
    return tuple(item.get(key) or '' for key in _CONTENT_KEYS)


def _scope(space_id: str) -> str:
    return 's' + sha256(space_id.encode('utf-8')).hexdigest()


def _exact(value: str) -> str:
    # 转成一个安全 FTS token，使大小写折叠后的路径和标点仍须精确相等。
    return 'x' + value.encode('ascii').hex()


def _terms(text: str, *, document: bool = False) -> tuple[set[str], set[str], set[str], set[str]]:
    text = unicodedata.normalize('NFKC', text).casefold().replace('\\', '/')
    exact, atoms, pairs, single = set(), set(), set(), set()
    for word in _HAN.findall(text):
        pairs.update('g' + word[i:i + 2] for i in range(len(word) - 1))
        if document or len(word) == 1:
            single.update('h' + char for char in word)
    for match in _TECH.finditer(text):
        value = match.group().rstrip('.:')
        if not value or len(value) > 240:
            continue
        parts = _ATOM.findall(value)
        atoms.update('a' + part for part in parts if 2 <= len(part) <= 80)
        if len(value) >= 2 and parts and (any(c in value for c in '_+.#:/~@%-') or any(c.isdigit() for c in value)):
            exact.add(_exact(value))
            if document and '/' in value:
                path = [part for part in value.split('/') if part]
                for count in (1, 2, 3):
                    if len(path) >= count and len(suffix := '/'.join(path[-count:])) >= 2:
                        exact.add(_exact(suffix))
        if document:
            exact.update(_exact(part) for part in parts if 2 <= len(part) <= 8 and part.isdecimal())
    return exact, atoms, pairs, single


def _lexical_text(bits: tuple[str, ...]) -> str:
    return ' '.join(sorted(set().union(*_terms('\n'.join(bits), document=True))))


def _lexical_score(query_terms, document: set[str]) -> tuple[int, int, int, int, int] | None:
    exact, atoms, pairs, single = (len(terms & document) for terms in query_terms)
    # 两字短查询可直接查词；长问题里恰好撞中一个泛用双字词，不算可靠词面命中。
    reliable_pairs = pairs >= 2 or (pairs == 1 and len(query_terms[2]) == 1)
    if not (exact or atoms or reliable_pairs or (single and not query_terms[2])):
        return None
    return exact, 5 * atoms + 4 * pairs + single, atoms, pairs, single


def _batches(values, length: int):
    for start in range(0, len(values), length):
        yield values[start:start + length]


@dataclass(slots=True)
class _Candidate:
    item: dict
    bits: tuple[str, ...]
    lexical_digest: bytes
    vector_text: str
    vector_digest: bytes

    @classmethod
    def from_item(cls, item: dict):
        bits = _bits(item)
        vector_text = bits[0] + '\n' + bits[2]
        digest = sha256(json.dumps((_LEXICAL_VERSION, bits), ensure_ascii=False).encode('utf-8')).digest()
        return cls(item, bits, digest, vector_text, sha256(vector_text.encode('utf-8')).digest())


def _cached(db, space_id: str, keys, *, vectors: bool = False) -> dict:
    rows = {}
    for batch in _batches(list(keys), _SQL_BATCH):
        values = ','.join('(?,?)' for _ in batch)
        fields = ', vector_digest, vector_fingerprint, vector' if vectors else ''
        args = (space_id, *(part for key in batch for part in key))
        result = db.execute(f'''SELECT kind, item_id, cache_id, lexical_digest{fields}
            FROM lab_recall_cache WHERE space_id=? AND (kind, item_id) IN (VALUES {values})''', args)
        rows.update(((kind, item_id), data) for kind, item_id, *data in result)
    return rows


def _unit(value) -> tuple[float, ...]:
    data = tuple(float(part) for part in value)
    if not data or len(data) > 4096 or not all(math.isfinite(part) for part in data):
        raise ValueError('Invalid embedding')
    norm = math.hypot(*data)
    if not math.isfinite(norm) or norm < 1e-6:
        raise ValueError('Invalid embedding norm')
    return tuple(part / norm for part in data)


def _decode(blob) -> tuple[float, ...] | None:
    if not isinstance(blob, bytes) or len(blob) != _VECTOR.size:
        return None
    data = _VECTOR.unpack(blob)
    if abs(math.hypot(*data) - 1.0) > 1e-3 or not all(math.isfinite(part) for part in data):
        return None
    return data


def _semantic(query, candidates, cached, embedder):
    if embedder is None:
        return None, {}, None
    try:
        health = getattr(embedder, 'health', None)
        info = health() if callable(health) else None
        fingerprint = None
        if isinstance(info, Mapping):
            if info.get('semantic') is False or info.get('backend') == 'keyword-only':
                return None, {}, None
            reported = info.get('space_id')
            if info.get('semantic') is True and isinstance(reported, str) and 0 < len(reported.strip()) <= 256:
                fingerprint = reported
        query_vector = _unit(embedder.encode_query(query))
        if len(query_vector) != _DIM:
            fingerprint = None  # 注入的小向量只供本轮使用，绝不写进 BGE 缓存。
        ready, missing = {}, []
        for key, candidate in candidates.items():
            row = cached.get(key)
            if (fingerprint and row and row[2] == candidate.vector_digest and row[3] == fingerprint
                    and (decoded := _decode(row[4])) is not None):
                ready[key] = decoded
            else:
                missing.append(key)
        writes = {}
        for batch in _batches(missing, _EMBED_BATCH):
            vectors = [_unit(vec) for vec in embedder.encode_documents([candidates[key].vector_text for key in batch])]
            if len(vectors) != len(batch) or any(len(vec) != len(query_vector) for vec in vectors):
                raise ValueError('Invalid embedding dimension')
            for key, vector in zip(batch, vectors):
                if fingerprint:
                    blob = _VECTOR.pack(*vector)
                    writes[key] = blob
                    ready[key] = _VECTOR.unpack(blob)
                else:
                    ready[key] = vector
        return {key: math.fsum(a * b for a, b in zip(query_vector, vector))
                for key, vector in ready.items()}, writes, fingerprint
    except (AttributeError, ImportError, OSError, RuntimeError, TypeError, ValueError, ArithmeticError):
        # 任一新编码失败时不发布部分批次；已知故障和未知模型都不能生成伪持久向量。
        return None, {}, None


class ScopedIndex:
    """派生缓存；只有调用方选中的当前获准项可以排名，缓存不是授权来源。"""

    def __init__(self, store):
        self.store = store

    def _authorized(self, db, space_id: str, items: dict) -> dict:
        # 实际 LabStore 在 SQLite 事务中重验，较早的输入快照不能复活刚撤回的内容。
        # 只实现 _db 的最小测试适配器以其调用方的快照为唯一授权来源。
        current_rows = getattr(self.store, '_retrievable_rows', None)
        if current_rows is None:
            return items
        allowed = set()
        for row in current_rows(db, space_id):
            key = _key(row)
            item = items.get(key)
            if (item is not None and _bits(item) == _bits(row)
                    and all(item.get(field) == row.get(field) for field in _SOURCE_KEYS)):
                allowed.add(key)
        return {key: item for key, item in items.items() if key in allowed}

    @staticmethod
    def prune(db, space_id: str, items: Iterable[Mapping]) -> None:
        """在拥有完整授权视图的事务中清除孤儿；子集查询绝不调用此方法。"""
        allowed = {_key(item) for item in items}
        rows = [(cache_id,) for cache_id, kind, item_id in db.execute(
            'SELECT cache_id,kind,item_id FROM lab_recall_cache WHERE space_id=?', (space_id,))
            if (kind, item_id) not in allowed]
        db.executemany('DELETE FROM lab_recall_fts WHERE rowid=?', rows)
        db.executemany('DELETE FROM lab_recall_cache WHERE cache_id=? AND space_id=?',
                       ((cache_id, space_id) for (cache_id,) in rows))

    @staticmethod
    def _sync(db, space_id, scope, candidates, cached, writes, fingerprint) -> dict:
        row_ids = {}
        for key, item in candidates.items():
            row = cached.get(key)
            if row is None:
                cache_id = db.execute('''INSERT INTO lab_recall_cache(space_id,kind,item_id,lexical_digest)
                    VALUES (?,?,?,?)''', (space_id, *key, item.lexical_digest)).lastrowid
            else:
                cache_id, digest = row
                if digest != item.lexical_digest:
                    db.execute('''UPDATE lab_recall_cache SET lexical_digest=?,
                        vector=CASE WHEN vector_digest=? THEN vector END,
                        vector_fingerprint=CASE WHEN vector_digest=? THEN vector_fingerprint END,
                        vector_digest=CASE WHEN vector_digest=? THEN vector_digest END
                        WHERE cache_id=? AND space_id=?''',
                        (item.lexical_digest, *[item.vector_digest] * 3, cache_id, space_id))
                    db.execute('DELETE FROM lab_recall_fts WHERE rowid=?', (cache_id,))
            if row is None or row[1] != item.lexical_digest:
                db.execute('INSERT INTO lab_recall_fts(rowid,scope,tokens) VALUES (?,?,?)',
                           (cache_id, scope, _lexical_text(item.bits)))
            if key in writes:
                db.execute('''UPDATE lab_recall_cache SET vector_digest=?,vector_fingerprint=?,vector=?
                    WHERE cache_id=? AND space_id=?''',
                    (item.vector_digest, fingerprint, writes[key], cache_id, space_id))
            row_ids[cache_id] = key
        return row_ids

    @staticmethod
    def _lexical(db, scope, query_terms, row_ids) -> dict:
        # 统计只用本次获准命中，不用全库 BM25；其他空间/当前排除项不会挤占排序。
        terms = sorted(set().union(*query_terms))
        if not terms:
            return {}
        match = f'scope : "{scope}" AND tokens : (' + ' OR '.join(f'"{term}"' for term in terms) + ')'
        hits = {}
        for batch in _batches(list(row_ids), _SQL_BATCH):
            marks = ','.join('?' for _ in batch)
            for rowid, raw in db.execute(f'''SELECT rowid,tokens FROM lab_recall_fts
                    WHERE lab_recall_fts MATCH ? AND rowid IN ({marks})''', (match, *batch)):
                if (score := _lexical_score(query_terms, set(raw.split()))) is not None:
                    hits[row_ids[rowid]] = score
        return hits

    def rank(self, space_id: str, query: str, items: Iterable[dict], embedder, limit: int = 8
             ) -> tuple[list[tuple[dict, float]], str]:
        """排序已获准的当前空间子集，返回原项目对象和 none/keyword/hybrid。"""
        if not limit or not query.strip():
            return [], 'none'
        if limit < 0:
            raise ValueError('limit must be nonnegative')
        approved = {_key(item): item for item in items if item['content'].strip()
                    and item.get('space_id', space_id) == space_id}
        if not approved:
            return [], 'none'
        with self.store._db() as db:
            approved = self._authorized(db, space_id, approved)
            candidates = {key: _Candidate.from_item(item) for key, item in approved.items()}
            if not candidates:
                return [], 'none'
            cached = _cached(db, space_id, candidates, vectors=embedder is not None)

        similarities, writes, fingerprint = _semantic(query, candidates, cached, embedder)
        dirty = bool(writes) or any(key not in cached or cached[key][1] != item.lexical_digest
                                    for key, item in candidates.items())
        scope = _scope(space_id)
        source_terms = _terms(query[:2000])
        # 限制用户输入组成的 MATCH 表达式复杂度，并优先保留完整技术词。
        query_terms = tuple(set(sorted(group)[:64]) for group in source_terms)
        with self.store._db(write=dirty) as db:
            latest = self._authorized(db, space_id, approved)
            candidates = {key: candidates[key] for key in latest}
            if not candidates:
                return [], 'none'
            current = _cached(db, space_id, candidates)
            if dirty:
                row_ids = self._sync(db, space_id, scope, candidates, current, writes, fingerprint)
            else:
                row_ids = {row[0]: key for key, row in current.items() if row[1] == candidates[key].lexical_digest}
            lexical = self._lexical(db, scope, query_terms, row_ids)

        order = {key: i for i, key in enumerate(candidates)}
        shortlist = max(20, 2 * limit)
        sorted_lexical = sorted(lexical, key=lambda k: (lexical[k], -order[k]), reverse=True)[:shortlist]
        scores = {key: 1 / (12 + i) + (0.14 + 0.01 * min(4, lexical[key][0]) if lexical[key][0] else 0.0)
                  for i, key in enumerate(sorted_lexical)}
        if similarities is not None:
            semantic = [key for key in candidates if similarities[key] >= _SEMANTIC_FLOOR]
            semantic.sort(key=lambda k: (similarities[k], -order[k]), reverse=True)
            for i, key in enumerate(semantic[:shortlist]):
                scores[key] = scores.get(key, 0.0) + 1 / (12 + i)
        ranked = sorted(scores, key=lambda k: (scores[k], -order[k]), reverse=True)[:limit]
        return [(approved[key], scores[key]) for key in ranked], 'hybrid' if similarities is not None else 'keyword'
