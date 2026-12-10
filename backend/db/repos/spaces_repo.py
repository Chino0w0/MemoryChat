from __future__ import annotations

import sqlite3
from uuid import uuid4

from contracts import PresetRecord, SpaceRecord

from ..connection import SQLiteConnection, utc_now
from ._space_ops import bump_space


def _space(row: sqlite3.Row) -> SpaceRecord:
    return SpaceRecord(**(dict(row) | {'allow_cross_session_recall': bool(row['allow_cross_session_recall'])}))


def _preset(row: sqlite3.Row) -> PresetRecord:
    return PresetRecord(**(dict(row) | {'default_memory_enabled': bool(row['default_memory_enabled']),
                                       'is_builtin': bool(row['is_builtin'])}))


class SpacesRepo(SQLiteConnection):
    def list_spaces(self) -> list[SpaceRecord]:
        with self._connect() as conn:
            if self._schema_status(conn) != 'current':
                return []
            return [_space(r) for r in conn.execute('SELECT * FROM memory_spaces ORDER BY created_at, id')]

    def get_space(self, space_id: str) -> SpaceRecord | None:
        with self._connect() as conn:
            if self._schema_status(conn) != 'current':
                return None
            row = conn.execute('SELECT * FROM memory_spaces WHERE id = ?', (space_id,)).fetchone()
            return _space(row) if row else None

    def create_space(self, name: str, description: str = '', allow_cross_session_recall: bool = True,
                     *, space_id: str | None = None) -> SpaceRecord:
        name = name.strip()
        if not name or type(allow_cross_session_recall) is not bool:
            raise ValueError('A name and a boolean recall policy are required')
        now = utc_now()
        with self._connect(write=True) as conn:
            row = conn.execute('''INSERT INTO memory_spaces
                (id, name, description, allow_cross_session_recall, created_at, updated_at)
                VALUES (?, ?, ?, ?, ?, ?) RETURNING *''',
                (space_id or f'space_{uuid4().hex}', name, description, allow_cross_session_recall, now, now)).fetchone()
            return _space(row)

    def update_space(self, space_id: str, *, name: str | None = None, description: str | None = None,
                     allow_cross_session_recall: bool | None = None) -> SpaceRecord | None:
        if name is not None and not name.strip():
            raise ValueError('A nonempty name is required')
        if allow_cross_session_recall is not None and type(allow_cross_session_recall) is not bool:
            raise ValueError('Expected a boolean recall policy')
        with self._connect(write=True) as conn:
            old = conn.execute('SELECT * FROM memory_spaces WHERE id = ?', (space_id,)).fetchone()
            if old is None:
                return None
            values = (name.strip() if name is not None else old['name'],
                      description if description is not None else old['description'],
                      allow_cross_session_recall if allow_cross_session_recall is not None else old['allow_cross_session_recall'])
            previous = (old['name'], old['description'], old['allow_cross_session_recall'])
            if previous == values:
                return _space(old)
            now = utc_now()
            conn.execute('''UPDATE memory_spaces SET name = ?, description = ?, allow_cross_session_recall = ?, updated_at = ?
                            WHERE id = ?''', (*values, now, space_id))
            if previous[2] != values[2]:
                bump_space(conn, space_id, now=now)
            return _space(conn.execute('SELECT * FROM memory_spaces WHERE id = ?', (space_id,)).fetchone())

    def list_presets(self, space_id: str | None = None) -> list[PresetRecord]:
        with self._connect() as conn:
            if self._schema_status(conn) != 'current':
                return []
            where, args = (' WHERE space_id = ?', (space_id,)) if space_id is not None else ('', ())
            return [_preset(r) for r in conn.execute(f'SELECT * FROM presets{where} ORDER BY created_at, id', args)]

    def get_preset(self, preset_id: str) -> PresetRecord | None:
        with self._connect() as conn:
            if self._schema_status(conn) != 'current':
                return None
            row = conn.execute('SELECT * FROM presets WHERE id = ?', (preset_id,)).fetchone()
            return _preset(row) if row else None

    def create_preset(self, name: str, space_id: str, system_style: str = '',
                      default_memory_enabled: bool = True, *, preset_id: str | None = None) -> PresetRecord:
        name = name.strip()
        if not name or type(default_memory_enabled) is not bool:
            raise ValueError('A name and a boolean default memory mode are required')
        with self._connect(write=True) as conn:
            row = conn.execute('''INSERT INTO presets (id, name, space_id, system_style, default_memory_enabled, created_at)
                                  VALUES (?, ?, ?, ?, ?, ?) RETURNING *''',
                               (preset_id or f'preset_{uuid4().hex}', name, space_id, system_style,
                                default_memory_enabled, utc_now())).fetchone()
            return _preset(row)

    def update_preset(self, preset_id: str, *, name: str | None = None, system_style: str | None = None,
                      default_memory_enabled: bool | None = None) -> PresetRecord | None:
        if name is not None:
            name = name.strip()
            if not name:
                raise ValueError('A nonempty name is required')
        if default_memory_enabled is not None and type(default_memory_enabled) is not bool:
            raise ValueError('Expected a boolean default memory mode')
        with self._connect(write=True) as conn:
            row = conn.execute('''UPDATE presets SET name = COALESCE(?, name),
                                  system_style = COALESCE(?, system_style),
                                  default_memory_enabled = COALESCE(?, default_memory_enabled)
                                  WHERE id = ? RETURNING *''',
                               (name, system_style, default_memory_enabled, preset_id)).fetchone()
            return _preset(row) if row else None

    def delete_preset(self, preset_id: str) -> bool:
        with self._connect(write=True) as conn:
            row = conn.execute('SELECT is_builtin FROM presets WHERE id = ?', (preset_id,)).fetchone()
            if row is None:
                return False
            if row['is_builtin']:
                raise ValueError('Built-in presets cannot be deleted')
            conn.execute("UPDATE conversations SET preset_id = '' WHERE preset_id = ?", (preset_id,))
            conn.execute('DELETE FROM presets WHERE id = ?', (preset_id,))
            return True
