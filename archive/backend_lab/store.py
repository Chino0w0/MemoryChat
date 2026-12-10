from __future__ import annotations

import json
import re
import sqlite3
import unicodedata
from collections.abc import Iterable, Mapping
from contextlib import contextmanager
from difflib import SequenceMatcher
from hashlib import sha256
from pathlib import Path
from urllib.parse import urlsplit
from uuid import uuid4

from .search_index import INDEX_SCHEMA, ScopedIndex


class LabDatabaseError(RuntimeError):
    """不是可打开的本实验数据库。"""


class LabNotFoundError(KeyError):
    """实体不存在，或不属于指定的空间/会话。"""


class LabConflictError(RuntimeError):
    """对象已变化，需刷新后重新操作。"""


_APPLICATION_ID = 0x4D434C42  # MCLB
_VERSION = 1
_POSTPROCESS_ERROR = '本轮记忆整理未完成。'
_RETRACTED_REPLY = '（本轮助手答复含已撤回来源，未纳入记忆上下文。）'
_NOW = "strftime('%Y-%m-%dT%H:%M:%fZ','now')"
_SCHEMA = f'''
CREATE TABLE spaces (
    id TEXT PRIMARY KEY, name TEXT NOT NULL,
    markdown TEXT NOT NULL DEFAULT '', revision INTEGER NOT NULL DEFAULT 0,
    recall_revision INTEGER NOT NULL DEFAULT 0,
    created_at TEXT NOT NULL DEFAULT ({_NOW}), updated_at TEXT
);
CREATE TABLE sessions (
    id TEXT PRIMARY KEY, space_id TEXT NOT NULL REFERENCES spaces(id), title TEXT NOT NULL,
    summary TEXT NOT NULL DEFAULT '', covered_through INTEGER NOT NULL DEFAULT 0,
    created_at TEXT NOT NULL DEFAULT ({_NOW})
);
CREATE INDEX sessions_space ON sessions(space_id, created_at, id);
CREATE TABLE turns (
    id TEXT PRIMARY KEY, session_id TEXT NOT NULL REFERENCES sessions(id) ON DELETE CASCADE,
    seq INTEGER NOT NULL, user TEXT NOT NULL, assistant TEXT NOT NULL,
    memory_allowed INTEGER NOT NULL CHECK (memory_allowed IN (0,1)),
    refs_json TEXT NOT NULL, context_json TEXT, model_json TEXT,
    retracted INTEGER NOT NULL DEFAULT 0 CHECK (retracted IN (0,1)),
    postprocess_status TEXT CHECK (postprocess_status IN ('pending','working','complete','failed')),
    created_at TEXT NOT NULL DEFAULT ({_NOW}), UNIQUE(session_id, seq)
);
CREATE INDEX turns_pending ON turns(postprocess_status, created_at);
CREATE TABLE experiences (
    id TEXT PRIMARY KEY, turn_id TEXT NOT NULL REFERENCES turns(id) ON DELETE CASCADE,
    position INTEGER NOT NULL, title TEXT NOT NULL, content TEXT NOT NULL, original TEXT NOT NULL,
    enabled INTEGER NOT NULL DEFAULT 1, created_at TEXT NOT NULL DEFAULT ({_NOW}),
    UNIQUE(turn_id, position)
);
CREATE TABLE suggestions (
    id TEXT PRIMARY KEY, space_id TEXT NOT NULL REFERENCES spaces(id),
    source_turn_id TEXT REFERENCES turns(id) ON DELETE SET NULL,
    source_quote TEXT NOT NULL, target TEXT NOT NULL, replacement TEXT NOT NULL,
    base_revision INTEGER NOT NULL, expected_recall_revision INTEGER,
    status TEXT NOT NULL DEFAULT 'pending',
    spans TEXT NOT NULL DEFAULT '[]', enabled INTEGER NOT NULL DEFAULT 1,
    deleted INTEGER NOT NULL DEFAULT 0, created_at TEXT NOT NULL DEFAULT ({_NOW})
);
CREATE INDEX suggestions_space ON suggestions(space_id, status);
CREATE INDEX suggestions_source ON suggestions(source_turn_id);
CREATE TABLE documents (
    id TEXT PRIMARY KEY, space_id TEXT NOT NULL REFERENCES spaces(id), name TEXT NOT NULL,
    path TEXT NOT NULL, enabled INTEGER NOT NULL DEFAULT 1, created_at TEXT NOT NULL DEFAULT ({_NOW})
);
CREATE INDEX documents_space ON documents(space_id);
CREATE TABLE document_chunks (
    document_id TEXT NOT NULL REFERENCES documents(id) ON DELETE CASCADE,
    position INTEGER NOT NULL, heading TEXT NOT NULL, content TEXT NOT NULL,
    PRIMARY KEY(document_id, position)
);
CREATE TABLE settings (key TEXT PRIMARY KEY, value TEXT NOT NULL);
INSERT INTO spaces(id,name) VALUES ('coding','编程'), ('journal','树洞');
{INDEX_SCHEMA}
PRAGMA application_id = {_APPLICATION_ID};
PRAGMA user_version = {_VERSION};
'''


def _text(value: str, label: str, *, nonempty: bool = False) -> str:
    if not isinstance(value, str) or '\x00' in value or (nonempty and not value.strip()):
        raise ValueError(f'{label} 无效。')
    return value


def _boolean(value: bool) -> bool:
    if type(value) is not bool:
        raise ValueError('需要布尔值。')
    return value


def _nonnegative(value: int, label: str) -> int:
    if type(value) is not int or not 0 <= value <= 2**63 - 1:
        raise ValueError(f'{label} 必须是非负整数。')
    return value


def _json(value) -> str:
    return json.dumps(value, ensure_ascii=False, allow_nan=False, separators=(',', ':'))


def _model(base_url: str, model: str) -> dict:
    base_url = _text(base_url, '模型地址', nonempty=True).strip()
    model = _text(model, '模型名', nonempty=True).strip()
    try:
        url = urlsplit(base_url)
        valid = (url.scheme in {'http', 'https'} and url.hostname and url.username is None
                 and url.password is None and '?' not in base_url and '#' not in base_url
                 and not any(ch.isspace() or ch == chr(92) for ch in base_url))
        _ = url.port
    except ValueError:
        valid = False
    if not valid:
        raise ValueError('模型地址必须为不含凭据、查询或片段的 HTTP(S) URL。')
    return {'base_url': base_url, 'model': model}


def _required(row, entity):
    if row is None:
        raise LabNotFoundError(f'{entity}不存在。')
    return row


def _message_id(turn_id, role):
    return f'{turn_id}:{role}'


def _message(turn, role):
    return {
        'id': _message_id(turn['id'], role), 'turn_id': turn['id'],
        'space_id': turn['space_id'], 'session_id': turn['session_id'], 'seq': turn['seq'],
        'role': role, 'content': turn[role], 'memory_allowed': bool(turn['memory_allowed']),
        'created_at': turn['created_at'],
    }


def _turn(row, *, for_model=False):
    data = dict(row)
    data['memory_allowed'] = bool(data['memory_allowed'])
    data['user_message_id'] = _message_id(data['id'], 'user')
    data['assistant_message_id'] = _message_id(data['id'], 'assistant')
    data['references'] = json.loads(data.pop('refs_json'))
    data['references_valid'] = not data.pop('retracted')
    if for_model and not data['references_valid']:
        data['assistant'] = _RETRACTED_REPLY
        data['references'] = []
    for key in ('context', 'model'):
        raw = data.pop(f'{key}_json')
        data['context_info' if key == 'context' else 'model_binding'] = json.loads(raw) if raw else None
    data['postprocess_error'] = _POSTPROCESS_ERROR if data['postprocess_status'] == 'failed' else None
    return data


_TURNS = '''SELECT t.*, s.space_id FROM turns t JOIN sessions s ON s.id=t.session_id'''
_EXPERIENCES = '''SELECT e.id, e.turn_id, e.position, e.title, e.content, e.enabled, e.created_at,
                         t.session_id, s.space_id
                  FROM experiences e JOIN turns t ON t.id=e.turn_id
                  JOIN sessions s ON s.id=t.session_id'''


class LabStore:
    """实验专用 SQLite。未标记的已有文件只探测，不初始化、不升级。"""

    def __init__(self, path: str | Path):
        raw_path = str(path)
        if not raw_path.strip() or raw_path.startswith(('file:', ':memory:')):
            raise ValueError('请提供显式的实验 SQLite 文件路径。')
        self.path = Path(path).absolute()
        if self.path.is_dir():
            raise ValueError('实验 SQLite 路径必须指向文件。')
        self._uri = self.path.as_uri()
        try:
            # 独占创建区分真正的新路径与空文件、旧主库以及符号链接。
            with self.path.open('xb'):
                pass
        except FileExistsError:
            try:
                with self._connection('ro&immutable=1') as db:
                    self._check_marker(db)
            except sqlite3.DatabaseError as exc:
                raise LabDatabaseError('现有文件不是受支持的实验数据库。') from exc
        else:
            with self._connection('rw') as db:
                db.executescript('BEGIN IMMEDIATE;\n' + _SCHEMA + '\nCOMMIT;')

    @contextmanager
    def _connection(self, mode):
        db = sqlite3.connect(f'{self._uri}?mode={mode}', uri=True, isolation_level=None)
        try:
            db.row_factory = sqlite3.Row
            db.execute('PRAGMA foreign_keys=ON')
            yield db
        finally:
            db.close()

    @staticmethod
    def _check_marker(db):
        if (db.execute('PRAGMA application_id').fetchone()[0] != _APPLICATION_ID
                or db.execute('PRAGMA user_version').fetchone()[0] != _VERSION):
            raise LabDatabaseError('拒绝打开非实验库或不受支持的实验库版本。')

    @contextmanager
    def _db(self, *, write=False):
        with self._connection('rw' if write else 'ro') as db:
            db.execute('BEGIN IMMEDIATE' if write else 'BEGIN')
            self._check_marker(db)
            yield db
            db.commit()

    @staticmethod
    def _space(db, space_id):
        return _required(db.execute('SELECT * FROM spaces WHERE id=?', (space_id,)).fetchone(), '空间')

    @staticmethod
    def _session(db, space_id, session_id):
        return _required(db.execute('SELECT * FROM sessions WHERE space_id=? AND id=?',
                                    (space_id, session_id)).fetchone(), '会话')

    @staticmethod
    def _turn_row(db, space_id, session_id, turn_id):
        return _required(db.execute(_TURNS + ' WHERE s.space_id=? AND s.id=? AND t.id=?',
                                    (space_id, session_id, turn_id)).fetchone(), '轮次')

    def list_spaces(self) -> list[dict]:
        with self._db() as db:
            return [dict(row) for row in db.execute('SELECT id,name,created_at FROM spaces ORDER BY rowid')]

    def create_space(self, space_id: str, name: str) -> dict:
        space_id = _text(space_id, '空间 ID', nonempty=True).strip()
        name = _text(name, '空间名称', nonempty=True).strip()
        with self._db(write=True) as db:
            if db.execute('INSERT INTO spaces(id,name) VALUES (?,?) ON CONFLICT(id) DO NOTHING',
                          (space_id, name)).rowcount != 1:
                raise LabConflictError('空间 ID 已存在。')
            return self._space_info(db, space_id)

    def rename_space(self, space_id: str, name: str) -> dict:
        name = _text(name, '空间名称', nonempty=True).strip()
        with self._db(write=True) as db:
            self._space(db, space_id)
            db.execute('UPDATE spaces SET name=? WHERE id=?', (name, space_id))
            return self._space_info(db, space_id)

    def _space_info(self, db, space_id):
        row = self._space(db, space_id)
        return {key: row[key] for key in ('id', 'name', 'created_at')}

    def create_session(self, space_id: str, title: str = '') -> dict:
        title = _text(title, '会话标题').strip()
        with self._db(write=True) as db:
            self._space(db, space_id)
            session_id = uuid4().hex
            db.execute('INSERT INTO sessions(id,space_id,title) VALUES (?,?,?)', (session_id, space_id, title))
            return dict(self._session(db, space_id, session_id))

    def get_session(self, space_id: str, session_id: str) -> dict:
        with self._db() as db:
            return dict(self._session(db, space_id, session_id))

    def get_session_by_id(self, session_id: str) -> dict:
        with self._db() as db:
            return dict(_required(db.execute('SELECT * FROM sessions WHERE id=?', (session_id,)).fetchone(), '会话'))

    def list_sessions(self, space_id: str) -> list[dict]:
        with self._db() as db:
            self._space(db, space_id)
            return [dict(row) for row in db.execute('SELECT * FROM sessions WHERE space_id=? ORDER BY rowid', (space_id,))]

    def rename_session(self, space_id: str, session_id: str, title: str) -> dict:
        title = _text(title, '会话标题').strip()
        with self._db(write=True) as db:
            self._session(db, space_id, session_id)
            db.execute('UPDATE sessions SET title=? WHERE id=?', (title, session_id))
            return dict(self._session(db, space_id, session_id))

    def delete_session(self, space_id: str, session_id: str) -> None:
        with self._db(write=True) as db:
            self._session(db, space_id, session_id)
            db.execute('''UPDATE suggestions SET deleted=1,enabled=0,source_quote='',target='',replacement=''
                          WHERE source_turn_id IN (SELECT id FROM turns WHERE session_id=?)''', (session_id,))
            db.execute('DELETE FROM settings WHERE key=?', ('summary-source:' + session_id,))
            db.execute('DELETE FROM sessions WHERE id=?', (session_id,))
            self._retract_sources(db, space_id)

    def commit_turn(self, space_id: str, session_id: str, user: str, assistant: str, *,
                    memory_allowed: bool, experiences: Iterable[Mapping] = (), references: Iterable[Mapping] = (),
                    context_info: Mapping | None = None, model_binding: Mapping | None = None,
                    schedule_organizer: bool = True) -> dict:
        _text(user, '用户原文', nonempty=True)
        _text(assistant, '助手原文', nonempty=True)
        _boolean(memory_allowed)
        # 两条消息和合格经历只作为一个成功单元写入；不录入失败或部分回复。
        items = [(_text(item.get('title', ''), '经历标题'), _text(item['content'], '经历原文', nonempty=True))
                 for item in experiences] if memory_allowed else []
        refs = [dict(ref) for ref in references] if memory_allowed else []
        ctx = _json(dict(context_info)) if context_info is not None else None
        binding = _json(_model(model_binding['base_url'], model_binding['model'])) if model_binding is not None else None
        with self._db(write=True) as db:
            self._session(db, space_id, session_id)
            sequence = db.execute('SELECT COALESCE(MAX(seq),0)+1 FROM turns WHERE session_id=?',
                                  (session_id,)).fetchone()[0]
            turn_id = uuid4().hex
            epoch = context_info.get('recall_revision') if context_info is not None else None
            stale = memory_allowed and epoch is not None and epoch != self._space(db, space_id)['recall_revision']
            invalid = refs and not _valid_refs(refs, self._available_sources(db, space_id, include_experiences=True))
            db.execute('''INSERT INTO turns(id,session_id,seq,user,assistant,memory_allowed,refs_json,context_json,
                                            model_json,postprocess_status,retracted) VALUES (?,?,?,?,?,?,?,?,?,?,?)''',
                       (turn_id, session_id, sequence, user, assistant, memory_allowed, _json(refs), ctx, binding,
                        'pending' if memory_allowed and schedule_organizer else None, bool(stale or invalid)))
            db.executemany('INSERT INTO experiences(id,turn_id,position,title,content,original) VALUES (?,?,?,?,?,?)',
                           ((uuid4().hex, turn_id, pos, title, text, text) for pos, (title, text) in enumerate(items, 1)))
            # 首轮普通对话用用户输入起短标题，不额外调用模型；临时内容不会跑上侧栏。
            if sequence == 1 and memory_allowed:
                title = ' '.join(user.split())[:26]
                db.execute("UPDATE sessions SET title=? WHERE id=? AND title='新对话'", (title, session_id))
            row = _turn(self._turn_row(db, space_id, session_id, turn_id))
            row['experiences'] = self._experience_rows(db, space_id, turn_id=turn_id)
            return row

    def get_turn(self, space_id: str, session_id: str, turn_id: str) -> dict:
        with self._db() as db:
            data = _turn(self._turn_row(db, space_id, session_id, turn_id))
            data['experiences'] = self._experience_rows(db, space_id, turn_id=turn_id)
            return data

    def list_turns(self, space_id: str, session_id: str, *, after_seq: int = 0, limit: int | None = None,
                   last: int | None = None, eligible_only: bool = False) -> list[dict]:
        _nonnegative(after_seq, 'after_seq')
        if last is not None and limit is not None:
            raise ValueError('limit 和 last 不能同时指定。')
        count = last if last is not None else limit
        if count is not None:
            _nonnegative(count, '轮数')
        with self._db() as db:
            self._session(db, space_id, session_id)
            sql = _TURNS + ' WHERE s.space_id=? AND s.id=? AND t.seq>?' + (' AND t.memory_allowed=1' if eligible_only else '')
            sql += ' ORDER BY t.seq ' + ('DESC' if last is not None else 'ASC') + ' LIMIT ?'
            rows = [_turn(row, for_model=eligible_only) for row in db.execute(
                sql, (space_id, session_id, after_seq, -1 if count is None else count))]
            return rows if last is None else rows[::-1]

    def older_turns(self, space_id: str, session_id: str, before_seq: int, limit: int = 100) -> list[dict]:
        with self._db() as db:
            self._session(db, space_id, session_id)
            rows = db.execute(_TURNS + ' WHERE s.space_id=? AND s.id=? AND t.seq<? ORDER BY t.seq DESC LIMIT ?',
                              (space_id, session_id, before_seq, limit)).fetchall()
            return [_turn(row) for row in reversed(rows)]

    def list_messages(self, space_id: str, session_id: str, *, after_seq: int = 0, limit: int | None = None,
                      last: int | None = None, eligible_only: bool = False) -> list[dict]:
        """排序及容量按完整轮次，而非按单条消息截断。"""
        turns = self.list_turns(space_id, session_id, after_seq=after_seq, limit=limit, last=last, eligible_only=eligible_only)
        return [_message(turn, role) for turn in turns for role in ('user', 'assistant')]

    def get_message(self, space_id: str, session_id: str, message_id: str) -> dict:
        turn_id, _, role = message_id.rpartition(':')
        if role not in ('user', 'assistant'):
            raise LabNotFoundError('消息不存在。')
        with self._db() as db:
            return _message(self._turn_row(db, space_id, session_id, turn_id), role)

    def list_private_tail(self, space_id: str, session_id: str, *, limit: int) -> list[dict]:
        _nonnegative(limit, 'limit')
        with self._db() as db:
            self._session(db, space_id, session_id)
            rows = db.execute(_TURNS + ''' WHERE s.space_id=? AND s.id=? AND t.memory_allowed=0
                AND t.seq>COALESCE((SELECT MAX(seq) FROM turns WHERE session_id=? AND memory_allowed=1),0)
                ORDER BY t.seq DESC LIMIT ?''', (space_id, session_id, session_id, limit)).fetchall()
            return [_turn(row) for row in reversed(rows)]

    def get_context(self, space_id: str, session_id: str, *, recent_limit: int = 8,
                    include_covered: bool = True) -> dict:
        _nonnegative(recent_limit, 'recent_limit')
        with self._db() as db:
            session = self._session(db, space_id, session_id)
            cursor = session['covered_through']
            sql = _TURNS + ' WHERE s.space_id=? AND s.id=? AND t.memory_allowed=1 AND t.seq>? ORDER BY t.seq'
            eligible = [_turn(row, for_model=True) for row in db.execute(
                sql, (space_id, session_id, 0 if include_covered else cursor))]
            covered = [row for row in eligible if row['seq'] <= cursor]
            uncovered = [row for row in eligible if row['seq'] > cursor]
            covered_count = len(covered) if include_covered else db.execute(
                'SELECT count(*) FROM turns WHERE session_id=? AND memory_allowed=1 AND seq<=?',
                (session_id, cursor)).fetchone()[0]
            source = db.execute('SELECT value FROM settings WHERE key=?', ('summary-source:' + session_id,)).fetchone() if cursor else None
            return {'summary': session['summary'], 'summary_binding': json.loads(source[0]) if source else None,
                    'covered_through': cursor, 'covered_turns': covered,
                    'recent_turns': uncovered[-recent_limit:] if recent_limit else [], 'uncovered_turns': uncovered,
                    'covered_turn_count': covered_count, 'recall_revision': self._space(db, space_id)['recall_revision']}

    def context_stats(self, space_id: str, session_id: str, recent_limit: int = 4) -> dict:
        _nonnegative(recent_limit, 'recent_limit')
        with self._db() as db:
            session = self._session(db, space_id, session_id)
            cursor = session['covered_through']
            covered, uncovered = db.execute('''SELECT count(CASE WHEN seq<=? THEN 1 END),
                                                     count(CASE WHEN seq>? THEN 1 END)
                                              FROM turns WHERE session_id=? AND memory_allowed=1''',
                                             (cursor, cursor, session_id)).fetchone()
            return {'summary': session['summary'], 'covered_through': cursor, 'covered_turns': covered,
                    'uncovered_turns': uncovered, 'recent_count': min(uncovered, recent_limit)}

    def save_summary(self, space_id: str, session_id: str, summary: str, through_seq: int, *,
                     expected_through_seq: int, expected_recall_revision: int | None = None,
                     summary_binding: Mapping | None = None) -> dict:
        _text(summary, '摘要', nonempty=True)
        _nonnegative(through_seq, 'through_seq')
        _nonnegative(expected_through_seq, 'expected_through_seq')
        with self._db(write=True) as db:
            session = self._session(db, space_id, session_id)
            if (expected_recall_revision is not None
                    and expected_recall_revision != self._space(db, space_id)['recall_revision']):
                raise LabConflictError('检索来源已改变，须重新整理摘要。')
            if session['covered_through'] != expected_through_seq:
                raise LabConflictError('摘要已更新，请按最新游标重试。')
            if through_seq <= expected_through_seq or db.execute(
                'SELECT 1 FROM turns WHERE session_id=? AND seq=? AND memory_allowed=1', (session_id, through_seq)
            ).fetchone() is None:
                raise ValueError('游标必须向前推进到当前会话允许记忆的轮次。')
            db.execute('UPDATE sessions SET summary=?,covered_through=? WHERE id=?', (summary, through_seq, session_id))
            key = 'summary-source:' + session_id
            if summary_binding:
                # 和摘要一同记录哪个获准的服务已经见过这版；标记中不保存凭据。
                record = _model(summary_binding['base_url'], summary_binding['model'])
                db.execute('INSERT OR REPLACE INTO settings(key,value) VALUES (?,?)', (key, _json(record)))
            else:
                db.execute('DELETE FROM settings WHERE key=?', (key,))
            return {'summary': summary, 'covered_through': through_seq}

    def list_pending_turns(self) -> list[dict]:
        with self._db() as db:
            return [_turn(row) for row in db.execute(_TURNS + " WHERE t.postprocess_status IN ('pending','working') ORDER BY t.rowid")]

    def mark_processing(self, space_id: str, session_id: str, turn_id: str) -> bool:
        return self._change_processing(space_id, session_id, turn_id, 'pending', 'working')

    def retry_failed(self, space_id: str, session_id: str, turn_id: str) -> bool:
        return self._change_processing(space_id, session_id, turn_id, 'failed', 'pending')

    def _change_processing(self, space_id, session_id, turn_id, before, after):
        with self._db(write=True) as db:
            self._turn_row(db, space_id, session_id, turn_id)
            return db.execute('UPDATE turns SET postprocess_status=? WHERE id=? AND postprocess_status=?',
                              (after, turn_id, before)).rowcount == 1

    def mark_processed(self, space_id: str, session_id: str, turn_id: str, error: str | None = None) -> dict:
        with self._db(write=True) as db:
            self._turn_row(db, space_id, session_id, turn_id)
            db.execute("UPDATE turns SET postprocess_status=? WHERE id=? AND postprocess_status IN ('pending','working')",
                       ('complete' if error is None else 'failed', turn_id))
            return _turn(self._turn_row(db, space_id, session_id, turn_id))

    def put_model(self, base_url: str, model: str) -> dict:
        config = _model(base_url, model)
        with self._db(write=True) as db:
            db.execute("INSERT INTO settings(key,value) VALUES ('model',?) ON CONFLICT(key) DO UPDATE SET value=excluded.value",
                       (_json(config),))
        return config

    def get_model(self) -> dict | None:
        with self._db() as db:
            row = db.execute("SELECT value FROM settings WHERE key='model'").fetchone()
            return json.loads(row['value']) if row else None


    def _experience_rows(self, db, space_id, *, turn_id=None, include_disabled=False):
        sql = _EXPERIENCES + ' WHERE s.space_id=? AND t.memory_allowed=1'
        args = (space_id,)
        if turn_id is not None:
            sql += ' AND t.id=?'
            args += (turn_id,)
        if not include_disabled:
            sql += ' AND e.enabled=1 AND t.retracted=0'
        return [_experience(row) for row in db.execute(sql + ' ORDER BY e.rowid', args)]

    def list_experiences(self, space_id: str, *, include_disabled: bool = False) -> list[dict]:
        with self._db() as db:
            self._space(db, space_id)
            return self._experience_rows(db, space_id, include_disabled=include_disabled)

    @staticmethod
    def _experience_row(db, space_id, experience_id):
        return _required(db.execute(_EXPERIENCES + ' WHERE s.space_id=? AND e.id=?',
                                    (space_id, experience_id)).fetchone(), '经历')

    def set_experience_enabled(self, space_id: str, experience_id: str, *, enabled: bool) -> dict:
        _boolean(enabled)
        with self._db(write=True) as db:
            self._experience_row(db, space_id, experience_id)
            db.execute('UPDATE experiences SET enabled=? WHERE id=?', (enabled, experience_id))
            if not enabled:
                self._retract_sources(db, space_id)
            return _experience(self._experience_row(db, space_id, experience_id))

    def delete_experience(self, space_id: str, experience_id: str) -> None:
        with self._db(write=True) as db:
            self._experience_row(db, space_id, experience_id)
            db.execute('DELETE FROM experiences WHERE id=?', (experience_id,))
            self._retract_sources(db, space_id)

    def update_experience_for_turn(self, space_id: str, session_id: str, turn_id: str, content: str) -> dict | None:
        """只压缩仍启用的首条经历；原有摘录只用于词面命中。"""
        _text(content, '经历正文', nonempty=True)
        with self._db(write=True) as db:
            if self._turn_row(db, space_id, session_id, turn_id)['retracted']:
                return None
            row = db.execute('SELECT id FROM experiences WHERE turn_id=? AND enabled=1 ORDER BY position LIMIT 1',
                             (turn_id,)).fetchone()
            if row is None:
                return None
            db.execute('UPDATE experiences SET content=? WHERE id=?', (content, row['id']))
            return _experience(self._experience_row(db, space_id, row['id']))

    def get_note(self, space_id: str, *, retrievable_only: bool = False) -> dict:
        with self._db() as db:
            space = self._space(db, space_id)
            note = _note(space)
            if retrievable_only:
                note['markdown'] = self._note_parts(db, space)[0]
                note['recall_revision'] = space['recall_revision']
            return note

    def save_note(self, space_id: str, markdown: str, *, expected_revision: int) -> dict:
        _text(markdown, '笔记正文')
        _nonnegative(expected_revision, 'expected_revision')
        with self._db(write=True) as db:
            space = self._space(db, space_id)
            if space['revision'] != expected_revision:
                raise LabConflictError('笔记已更新，请刷新后再编辑。')
            before = space['markdown']
            if before != markdown:
                # 手改后移动未改的模型来源；重写的字符按人工内容处理。
                self._track_note_edit(db, space_id, lambda: _matching_blocks(before, markdown), moved=(before, markdown))
                self._write_note(db, space_id, markdown)
                self._retract_sources(db, space_id)
            return _note(self._space(db, space_id))

    @staticmethod
    def _write_note(db, space_id, markdown):
        db.execute(f'UPDATE spaces SET markdown=?,revision=revision+1,updated_at={_NOW} WHERE id=?', (markdown, space_id))

    @staticmethod
    def _track_note_edit(db, space_id, blocks, *, moved=None):
        rows = db.execute("SELECT id,spans FROM suggestions WHERE space_id=? AND spans<>'[]'", (space_id,)).fetchall()
        if not rows:
            return
        transform = list(blocks())
        for row in rows:
            mapped = []
            for start, end in json.loads(row['spans']):
                for old, new, size in transform:
                    lo, hi = max(start, old), min(end, old + size)
                    if lo < hi:
                        mapped.append((new + lo - old, new + hi - old))
                if moved is not None:
                    before, after = moved
                    # Markdown 整段换位置或被复制时，逐字保留的生成内容继续有来源。
                    fragment = before[start:end].strip()
                    if len(fragment) >= 4:
                        mapped.extend((match.start(), match.end()) for match in re.finditer(re.escape(fragment), after))
            db.execute('UPDATE suggestions SET spans=? WHERE id=?', (_json(_merge_ranges(mapped)), row['id']))

    def create_suggestion(self, space_id: str, session_id: str, source_message_id: str, *, replacement: str,
                          source_quote: str, target: str = '', expected_revision: int | None = None,
                          expected_recall_revision: int | None = None) -> dict:
        _text(target, '笔记锚点')
        _text(replacement, '建议正文', nonempty=not target)
        _text(source_quote, '来源引用', nonempty=True)
        source_turn_id, _, role = source_message_id.rpartition(':')
        if role != 'user':
            raise LabNotFoundError('建议必须来自用户原文。')
        if expected_revision is not None:
            _nonnegative(expected_revision, 'expected_revision')
        with self._db(write=True) as db:
            source = self._turn_row(db, space_id, session_id, source_turn_id)
            if not source['memory_allowed'] or source_quote not in source['user']:
                raise ValueError('建议需要从允许记忆的本轮用户原文逐字引用。')
            space = self._space(db, space_id)
            if expected_recall_revision is not None and space['recall_revision'] != expected_recall_revision:
                raise LabConflictError('生成建议期间检索来源改变。')
            if expected_revision is not None and space['revision'] != expected_revision:
                raise LabConflictError('生成建议期间笔记发生变化。')
            start, end = _locate_target(space['markdown'], target)
            if target and self._note_parts(db, space)[0][start:end] != target:
                raise LabConflictError('建议锚点含已撤回内容。')
            if target and space['markdown'][start:end] == replacement:
                raise ValueError('建议未改变笔记。')
            suggestion_id = uuid4().hex
            db.execute('''INSERT INTO suggestions(id,space_id,source_turn_id,source_quote,target,replacement,
                                                  base_revision,expected_recall_revision) VALUES (?,?,?,?,?,?,?,?)''',
                       (suggestion_id, space_id, source_turn_id, source_quote, target, replacement,
                        space['revision'], expected_recall_revision))
            return _suggestion(self._suggestion_row(db, space_id, suggestion_id))

    @staticmethod
    def _suggestion_row(db, space_id, suggestion_id):
        return _required(db.execute('''SELECT g.*,t.session_id FROM suggestions g JOIN turns t ON t.id=g.source_turn_id
                                       WHERE g.space_id=? AND g.id=? AND g.deleted=0''',
                                    (space_id, suggestion_id)).fetchone(), '建议')

    def list_suggestions(self, space_id: str, *, status: str | None = None) -> list[dict]:
        if status is not None and status not in ('pending', 'accepted', 'rejected'):
            raise ValueError('不支持的建议状态。')
        with self._db() as db:
            self._space(db, space_id)
            rows = db.execute('''SELECT g.*,t.session_id FROM suggestions g JOIN turns t ON t.id=g.source_turn_id
                                 WHERE g.space_id=? AND g.deleted=0 AND (? IS NULL OR g.status=?) ORDER BY g.rowid''',
                              (space_id, status, status))
            return [_suggestion(row) for row in rows]

    def accept_suggestion(self, space_id: str, suggestion_id: str) -> dict:
        with self._db(write=True) as db:
            item = self._suggestion_row(db, space_id, suggestion_id)
            space = self._space(db, space_id)
            if item['status'] != 'pending' or not item['enabled']:
                raise LabConflictError('建议不是尚待接受的启用状态。')
            if space['revision'] != item['base_revision']:
                raise LabConflictError('笔记已改变，请复核并重做这条建议。')
            if (item['expected_recall_revision'] is not None
                    and space['recall_revision'] != item['expected_recall_revision']):
                raise LabConflictError('检索来源已改变，请复核并重做这条建议。')
            before, replacement = space['markdown'], item['replacement']
            start, end = _locate_target(before, item['target'])
            if item['target'] and self._note_parts(db, space)[0][start:end] != item['target']:
                raise LabConflictError('建议锚点含已撤回内容。')
            prefix = '' if item['target'] or not before else ('\n' if before.endswith('\n') else '\n\n')
            insert = prefix + replacement
            after = before[:start] + insert + before[end:]
            self._track_note_edit(db, space_id, lambda: ((0, 0, start), (end, start + len(insert), len(before) - end)))
            spans = [(start + len(prefix), start + len(insert))] if replacement else []
            db.execute("UPDATE suggestions SET status='accepted',spans=? WHERE id=?", (_json(spans), suggestion_id))
            self._write_note(db, space_id, after)
            self._retract_sources(db, space_id)
            result = _suggestion(self._suggestion_row(db, space_id, suggestion_id))
            result['note'] = _note(self._space(db, space_id))
            return result

    def reject_suggestion(self, space_id: str, suggestion_id: str) -> dict:
        with self._db(write=True) as db:
            item = self._suggestion_row(db, space_id, suggestion_id)
            if item['status'] != 'pending':
                raise LabConflictError('仅可拒绝待处理建议。')
            db.execute("UPDATE suggestions SET status='rejected' WHERE id=?", (suggestion_id,))
            return _suggestion(self._suggestion_row(db, space_id, suggestion_id))

    def set_suggestion_enabled(self, space_id: str, suggestion_id: str, *, enabled: bool) -> dict:
        _boolean(enabled)
        with self._db(write=True) as db:
            self._suggestion_row(db, space_id, suggestion_id)
            db.execute('UPDATE suggestions SET enabled=? WHERE id=?', (enabled, suggestion_id))
            if not enabled:
                self._retract_sources(db, space_id)
            return _suggestion(self._suggestion_row(db, space_id, suggestion_id))

    def delete_suggestion(self, space_id: str, suggestion_id: str) -> None:
        with self._db(write=True) as db:
            self._suggestion_row(db, space_id, suggestion_id)
            # 保留孤儿范围标记，防止仍留在笔记中的段落被重新召回。
            db.execute("UPDATE suggestions SET deleted=1,enabled=0,source_quote='',target='',replacement='' WHERE id=?",
                       (suggestion_id,))
            self._retract_sources(db, space_id)

    def import_document(self, space_id: str, name: str, content: str, *, path: str | None = None) -> dict:
        name = _text(name, '资料名称', nonempty=True).strip()
        _text(content, '资料正文', nonempty=True)
        path = name if path is None else _text(path, '资料来源路径', nonempty=True)
        with self._db(write=True) as db:
            self._space(db, space_id)
            document_id = uuid4().hex
            db.execute('INSERT INTO documents(id,space_id,name,path) VALUES (?,?,?,?)', (document_id, space_id, name, path))
            db.executemany('INSERT INTO document_chunks(document_id,position,heading,content) VALUES (?,?,?,?)',
                           ((document_id, i, heading, text)
                            for i, (heading, text, _, _) in enumerate(_segments(content), 1)))
            return self._document_row(db, space_id, document_id)

    @staticmethod
    def _document_row(db, space_id, document_id):
        return _document(_required(db.execute(_DOCUMENTS + ' WHERE d.space_id=? AND d.id=?',
                                              (space_id, document_id)).fetchone(), '资料'))

    def list_documents(self, space_id: str, *, include_disabled: bool = False) -> list[dict]:
        with self._db() as db:
            self._space(db, space_id)
            sql = _DOCUMENTS + ' WHERE d.space_id=?' + ('' if include_disabled else ' AND d.enabled=1')
            return [_document(row) for row in db.execute(sql + ' ORDER BY d.rowid', (space_id,))]

    def set_document_enabled(self, space_id: str, document_id: str, *, enabled: bool) -> dict:
        _boolean(enabled)
        with self._db(write=True) as db:
            self._document_row(db, space_id, document_id)
            db.execute('UPDATE documents SET enabled=? WHERE id=?', (enabled, document_id))
            if not enabled:
                self._retract_sources(db, space_id)
            return self._document_row(db, space_id, document_id)

    def delete_document(self, space_id: str, document_id: str) -> None:
        with self._db(write=True) as db:
            self._document_row(db, space_id, document_id)
            db.execute('DELETE FROM documents WHERE id=?', (document_id,))
            self._retract_sources(db, space_id)

    def list_retrievable(self, space_id: str, *, before_turn_id: str | None = None) -> list[dict]:
        with self._db() as db:
            return list(self._retrievable_rows(db, space_id, before_turn_id=before_turn_id))

    def search(self, space_id: str, query: str, *, limit: int = 8) -> list[dict]:
        _text(query, '检索词')
        _nonnegative(limit, 'limit')
        exact = _fold(query.strip())
        terms = _search_terms(exact)
        hits = []
        with self._db() as db:
            self._space(db, space_id)
            if not exact or not limit:
                return hits
            for row in self._retrievable_rows(db, space_id):
                title = _fold(row['title'])
                body = _fold('\n'.join(filter(None, (row['path'], row['content'], row.get('lexical_content')))))
                score = 8 * (exact in title) + 5 * (exact in body)
                score += sum(2 if term in title else 1 if term in body else 0 for term in terms)
                if score:
                    row.pop('lexical_content', None)
                    hits.append(dict(row, score=score))
        hits.sort(key=lambda hit: (-hit['score'], hit['kind'], hit['id']))
        return hits[:limit]

    def _available_sources(self, db, space_id, *, include_experiences=False):
        available = {('document', f"{item['id']}:{item['position']}") for item in db.execute(
            """SELECT d.id,c.position FROM documents d JOIN document_chunks c ON c.document_id=d.id
               WHERE d.space_id=? AND d.enabled=1""", (space_id,))}
        available.update(('note', hit['id']) for hit in self._note_items(db, self._space(db, space_id)))
        if include_experiences:
            available.update(('experience', item[0]) for item in db.execute(
                """SELECT e.id FROM experiences e JOIN turns t ON t.id=e.turn_id JOIN sessions s ON s.id=t.session_id
                   WHERE s.space_id=? AND e.enabled=1 AND t.memory_allowed=1 AND t.retracted=0""", (space_id,)))
        return available

    def _retract_sources(self, db, space_id):
        # 已撤回的实际引用会污染当时已存在的会话后续答复（可能间接复述），
        # 新发送的消息仍可从清洁上下文恢复。不同会话的已撤经历沿提交顺序传播。
        available = self._available_sources(db, space_id)
        episodes = {}
        for item in db.execute("""SELECT e.id,e.turn_id FROM experiences e JOIN turns t ON t.id=e.turn_id
                                  JOIN sessions s ON s.id=t.session_id WHERE s.space_id=? AND e.enabled=1""",
                               (space_id,)):
            episodes.setdefault(item['turn_id'], []).append(('experience', item['id']))
        dirty_from = {}
        retracted = []
        for row in db.execute("""SELECT t.id,t.session_id,t.seq,t.retracted,t.refs_json
                               FROM turns t JOIN sessions s ON s.id=t.session_id
                               WHERE s.space_id=? AND t.memory_allowed=1 ORDER BY t.rowid""", (space_id,)):
            if row['retracted']:
                continue
            session_id = row['session_id']
            if session_id in dirty_from or not _valid_refs(json.loads(row['refs_json']), available):
                dirty_from.setdefault(session_id, row['seq'])
                retracted.append((row['id'],))
            else:
                available.update(episodes.get(row['id'], ()))
        db.executemany('UPDATE turns SET retracted=1 WHERE id=?', retracted)
        db.executemany("UPDATE sessions SET summary='',covered_through=0 WHERE id=? AND covered_through>=?",
                       dirty_from.items())
        db.execute('UPDATE spaces SET recall_revision=recall_revision+1 WHERE id=?', (space_id,))
        ScopedIndex.prune(db, space_id, self._retrievable_rows(db, space_id))

    def _retrievable_rows(self, db, space_id, *, before_turn_id=None):
        space = self._space(db, space_id)
        cutoff = None
        if before_turn_id is not None:
            cutoff = _required(db.execute('SELECT t.rowid FROM turns t JOIN sessions s ON s.id=t.session_id'
                                         ' WHERE t.id=? AND s.space_id=?', (before_turn_id, space_id)).fetchone(), '轮次')[0]
        for row in db.execute('''SELECT e.id,e.title,e.content,e.original,e.turn_id,t.session_id
            FROM experiences e JOIN turns t ON t.id=e.turn_id JOIN sessions s ON s.id=t.session_id
            WHERE s.space_id=? AND e.enabled=1 AND t.memory_allowed=1 AND t.retracted=0 AND (? IS NULL OR t.rowid<?)
            ORDER BY e.rowid''', (space_id, cutoff, cutoff)):
            yield _hit('experience', row['id'], row['title'], row['content'], source_turn_id=row['turn_id'],
                       source_session_id=row['session_id'], source_message_id=_message_id(row['turn_id'], 'user'),
                       **({'lexical_content': row['original']} if row['original'] != row['content'] else {}))
        for row in db.execute('''SELECT d.id,d.name,d.path,c.position,c.heading,c.content FROM documents d
            JOIN document_chunks c ON d.id=c.document_id WHERE d.space_id=? AND d.enabled=1 ORDER BY d.rowid,c.position''',
                              (space_id,)):
            title = f"{row['name']} / {row['heading']}" if row['heading'] else row['name']
            yield _hit('document', f"{row['id']}:{row['position']}", title, row['content'], path=row['path'],
                       document_id=row['id'])
        yield from self._note_items(db, space)

    def _note_items(self, db, space):
        markdown, active = self._note_parts(db, space)
        for heading, text, start, end in _segments(markdown):
            origins = {(sid, turn, session) for lo, hi, sid, turn, session in active if lo < end and hi > start}
            fields = {'revision': space['revision']}
            if len(origins) == 1:
                fields['suggestion_id'], fields['source_turn_id'], fields['source_session_id'] = next(iter(origins))
                fields['source_message_id'] = _message_id(fields['source_turn_id'], 'user')
            fingerprint = sha256(_json([heading, text]).encode('utf-8')).hexdigest()[:24]
            yield _hit('note', f"{space['id']}:{fingerprint}", heading or '空间笔记', text,
                       path='notebook.md', **fields)

    @staticmethod
    def _note_parts(db, space):
        space_id = space['id']
        hidden, active = [], []
        for row in db.execute('''SELECT g.id,g.spans,g.source_turn_id,t.session_id,
                (g.deleted=0 AND g.enabled=1 AND t.memory_allowed=1 AND s.space_id=g.space_id) AS valid
                FROM suggestions g LEFT JOIN turns t ON t.id=g.source_turn_id LEFT JOIN sessions s ON s.id=t.session_id
                WHERE g.space_id=? AND g.status='accepted' AND g.spans<>'[]' ''', (space_id,)):
            spans = json.loads(row['spans'])
            if row['valid']:
                active.extend((lo, hi, row['id'], row['source_turn_id'], row['session_id']) for lo, hi in spans)
            else:
                hidden.extend(spans)
        markdown = space['markdown']
        if hidden:
            visible, pos = [], 0
            for lo, hi in _merge_ranges(hidden):
                visible.extend((markdown[pos:lo], re.sub(r'[^\r\n]', ' ', markdown[lo:hi])))
                pos = hi
            visible.append(markdown[pos:])
            markdown = ''.join(visible)
        return markdown, active


_DOCUMENTS = '''SELECT d.*,(SELECT COUNT(*) FROM document_chunks c WHERE c.document_id=d.id) AS chunk_count
                FROM documents d'''


def _valid_refs(refs, available):
    # references 是实际发给模型的引用回执；未知/缺失的引用不当作有效来源。
    return all(isinstance(ref.get('kind'), str) and isinstance(ref.get('id'), str)
               and (ref['kind'], ref['id']) in available for ref in refs)


def _document(row):
    result = dict(row)
    result['enabled'] = bool(result['enabled'])
    result['title'] = result['name']
    return result


def _experience(row):
    result = dict(row)
    result['enabled'] = bool(result['enabled'])
    result['source_turn_id'] = result['turn_id']
    result['source_message_id'] = _message_id(result['turn_id'], 'user')
    return result


def _suggestion(row):
    result = dict(row)
    del result['spans'], result['deleted'], result['expected_recall_revision']
    result['enabled'] = bool(result['enabled'])
    result['source_message_id'] = _message_id(result['source_turn_id'], 'user')
    return result


def _note(space):
    return {'space_id': space['id'], 'markdown': space['markdown'], 'revision': space['revision'],
            'updated_at': space['updated_at']}


def _hit(kind, item_id, title, content, *, path=None, source_turn_id=None, **extra):
    return {'kind': kind, 'id': item_id, 'title': title, 'content': content, 'path': path,
            'source_turn_id': source_turn_id, **extra}


def _locate_target(markdown, target):
    if not target:
        return len(markdown), len(markdown)
    start = markdown.find(target)
    if start < 0 or markdown.find(target, start + 1) >= 0:
        raise LabConflictError('锚点必须在当前笔记中恰好出现一次。')
    return start, start + len(target)


def _merge_ranges(ranges):
    merged = []
    for start, end in sorted(ranges):
        if merged and start <= merged[-1][1]:
            merged[-1] = (merged[-1][0], max(merged[-1][1], end))
        else:
            merged.append((start, end))
    return merged


def _matching_blocks(old, new):
    prefix = 0
    for a, b in zip(old, new):
        if a != b:
            break
        prefix += 1
    end = 0
    for a, b in zip(reversed(old[prefix:]), reversed(new[prefix:])):
        if a != b:
            break
        end += 1
    old_end, new_end = len(old) - end, len(new) - end
    yield 0, 0, prefix
    a, b = old[prefix:old_end], new[prefix:new_end]
    for i, j, size in SequenceMatcher(None, a, b, autojunk=len(a) * len(b) > 1_000_000).get_matching_blocks():
        yield i + prefix, j + prefix, size
    yield old_end, new_end, end


_HEADING = re.compile(r'^ {0,3}#{1,6}[ \t]+(.+?)\s*#*\s*$')
_FENCE = re.compile(r'^ {0,3}(\x60{3,}|~{3,})')
_CJK = r'\u3400-\u9fff\uf900-\ufaff\U00020000-\U000323af'
_TOKENS = re.compile(rf'[{_CJK}]+|[^\W{_CJK}]+', re.UNICODE)


def _segments(text, max_chars=1400):
    """从原文切段，保留标题、普通代码块和精确字符位置。"""
    heading, fence, start, position = '', '', 0, 0
    for line in text.splitlines(keepends=True):
        bare = line.rstrip('\r\n')
        marker = _FENCE.match(bare)
        section = _HEADING.match(bare) if not fence else None
        if section or (not fence and not bare.strip()):
            yield from _split_segment(text, heading, start, position, max_chars)
            start = position if section else position + len(line)
        if section:
            heading = section[1]
        if marker:
            token = marker[1]
            if not fence:
                fence = token
            elif token.startswith(fence) and not bare[marker.end():].strip():
                fence = ''
        position += len(line)
    yield from _split_segment(text, heading, start, position, max_chars)


def _split_segment(text, heading, start, end, max_chars):
    while start < end:
        split = min(start + max_chars, end)
        if split < end:
            newline = max(text.rfind('\n', start + max_chars // 2, split),
                          text.rfind(' ', start + max_chars // 2, split))
            if newline >= 0:
                split = newline + 1
        raw = text[start:split]
        body = raw.strip()
        if body:
            lo = start + len(raw) - len(raw.lstrip())
            yield heading, body, lo, lo + len(body)
        start = split


def _fold(text):
    return unicodedata.normalize('NFKC', text).casefold()


def _search_terms(query):
    terms = set()
    for token in _TOKENS.findall(query):
        if re.match(rf'[{_CJK}]', token):
            terms.update(token[i:i + 2] for i in range(max(1, len(token) - 1)))
        elif len(token) > 1:
            terms.add(token)
    return terms
