from __future__ import annotations

import sqlite3
from uuid import uuid4

from contracts import NoteOrigin, NoteSectionRecord, NoteSuggestionRecord, SuggestionAction, SuggestionStatus

from ..connection import SQLiteConnection, utc_now
from ._space_ops import bump_space, clear_recall_items, stale_note_targets


class NoteConflictError(ValueError):
    """The note version or source no longer matches a proposed change."""


def _section(row: sqlite3.Row) -> NoteSectionRecord:
    return NoteSectionRecord(**(dict(row) | {'is_pinned': bool(row['is_pinned'])}))


def _active_source(conn: sqlite3.Connection, space_id: str, episode_id: str | None) -> bool:
    return conn.execute('SELECT 1 FROM episodes WHERE space_id = ? AND id = ? AND retracted = 0',
                        (space_id, episode_id)).fetchone() is not None


def _check_version(row: sqlite3.Row, expected_version: int | None) -> None:
    if expected_version is not None and (type(expected_version) is not int or row['version'] != expected_version):
        raise NoteConflictError('The note has changed; reload its current version')


def _insert_section(conn: sqlite3.Connection, space_id: str, heading: str, content: str,
                    sort_order: int, is_pinned: bool, origin: NoteOrigin,
                    source_episode_id: str | None, source_quote: str, now: str) -> sqlite3.Row:
    return conn.execute('''INSERT INTO note_sections
        (id, space_id, heading, content, sort_order, is_pinned, origin, source_episode_id, source_quote, created_at, updated_at)
        VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?) RETURNING *''',
        (f'note_{uuid4().hex}', space_id, heading, content, sort_order, is_pinned, origin,
         source_episode_id, source_quote, now, now)).fetchone()


def _active_section(conn: sqlite3.Connection, section_id: str) -> sqlite3.Row | None:
    return conn.execute("SELECT * FROM note_sections WHERE id = ? AND status = 'active'", (section_id,)).fetchone()


def _record_change(conn: sqlite3.Connection, row: sqlite3.Row, now: str) -> NoteSectionRecord:
    stale_note_targets(conn, [row['id']], now=now)
    clear_recall_items(conn, 'note_section', [(row['space_id'], row['id'])])
    bump_space(conn, row['space_id'], notes=True, now=now)
    return _section(row)


class NotesRepo(SQLiteConnection):
    def list_note_sections(self, space_id: str, *, include_inactive: bool = False) -> list[NoteSectionRecord]:
        with self._connect() as conn:
            if self._schema_status(conn) != 'current':
                return []
            status = '' if include_inactive else " AND status = 'active'"
            return [_section(r) for r in conn.execute(f'''SELECT * FROM note_sections WHERE space_id = ?{status}
                                                           ORDER BY sort_order, created_at, rowid''', (space_id,))]

    def get_note_section(self, section_id: str) -> NoteSectionRecord | None:
        with self._connect() as conn:
            if self._schema_status(conn) != 'current':
                return None
            row = conn.execute('SELECT * FROM note_sections WHERE id = ?', (section_id,)).fetchone()
            return _section(row) if row else None

    def add_note_section(self, space_id: str, content: str, heading: str = '个人约定', *,
                         sort_order: int = 0, is_pinned: bool = False, origin: NoteOrigin = 'manual',
                         source_episode_id: str | None = None, source_quote: str = '') -> NoteSectionRecord:
        with self._connect(write=True) as conn:
            if origin == 'manual':
                source_episode_id = None
            elif origin != 'auto' or not _active_source(conn, space_id, source_episode_id):
                raise ValueError('An automatic note requires an active episode from the same space')
            now = utc_now()
            row = _insert_section(conn, space_id, heading, content, sort_order, is_pinned, origin,
                                  source_episode_id, source_quote, now)
            bump_space(conn, space_id, notes=True, now=now)
            return _section(row)

    def update_note_section(self, section_id: str, expected_version: int | None = None, *,
                            content: str | None = None, heading: str | None = None,
                            sort_order: int | None = None, is_pinned: bool | None = None) -> NoteSectionRecord | None:
        with self._connect(write=True) as conn:
            old = _active_section(conn, section_id)
            if old is None:
                return None
            _check_version(old, expected_version)
            body_changed = content is not None and content != old['content']
            fields = {'content': content, 'heading': heading, 'sort_order': sort_order, 'is_pinned': is_pinned}
            changes = {key: value for key, value in fields.items() if value is not None and value != old[key]}
            if not changes:
                return _section(old)
            if body_changed:
                changes['previous_content'] = old['content']
            now = utc_now()
            updates = ', '.join(f'{key} = ?' for key in changes)
            row = conn.execute(f'''UPDATE note_sections SET {updates}, version = version + 1, updated_at = ?
                                   WHERE id = ? RETURNING *''', (*changes.values(), now, section_id)).fetchone()
            return _record_change(conn, row, now)

    def undo_note_section(self, section_id: str, expected_version: int | None = None) -> NoteSectionRecord | None:
        with self._connect(write=True) as conn:
            old = _active_section(conn, section_id)
            if old is None or old['previous_content'] is None:
                return None
            _check_version(old, expected_version)
            now = utc_now()
            row = conn.execute('''UPDATE note_sections SET content = previous_content, previous_content = NULL,
                                  version = version + 1, updated_at = ? WHERE id = ? RETURNING *''',
                               (now, section_id)).fetchone()
            return _record_change(conn, row, now)

    def archive_note_section(self, section_id: str, expected_version: int | None = None) -> NoteSectionRecord | None:
        with self._connect(write=True) as conn:
            old = _active_section(conn, section_id)
            if old is None:
                return None
            _check_version(old, expected_version)
            now = utc_now()
            row = conn.execute('''UPDATE note_sections SET status = 'archived', version = version + 1, updated_at = ?
                                  WHERE id = ? RETURNING *''', (now, section_id)).fetchone()
            return _record_change(conn, row, now)

    def export_space_markdown(self, space_id: str) -> str:
        sections = self.list_note_sections(space_id)
        return '\n\n'.join(f'## {note.heading}\n\n{note.content}' for note in sections) + ('\n' if sections else '')

    def create_suggestion(self, space_id: str, source_episode_id: str, action: SuggestionAction, *,
                          target_section_id: str | None = None, base_version: int | None = None,
                          heading: str = '', proposed_content: str = '', source_quote: str = '') -> NoteSuggestionRecord:
        if action not in {'add', 'replace', 'remove'} or (action == 'add') != (target_section_id is None):
            raise ValueError('Replace/remove require a target; add must not have one')
        with self._connect(write=True) as conn:
            if not _active_source(conn, space_id, source_episode_id):
                raise NoteConflictError('The source episode is unavailable in this space')
            target = _active_section(conn, target_section_id) if target_section_id is not None else None
            if target_section_id is not None and (target is None or target['space_id'] != space_id):
                raise NoteConflictError('The target note is unavailable in this space')
            if target is not None:
                _check_version(target, base_version)
            elif base_version not in (0, None):
                raise ValueError('Add suggestions have no base version')
            # Ignore wording changes to the evidence quote when deduplicating a proposed edit.
            duplicate = conn.execute('''SELECT * FROM note_suggestions WHERE space_id = ? AND source_episode_id = ?
                    AND action = ? AND target_section_id IS ? AND heading = ? AND proposed_content = ?
                    AND status IN ('pending', 'rejected') ORDER BY rowid LIMIT 1''',
                (space_id, source_episode_id, action, target_section_id, heading, proposed_content)).fetchone()
            if duplicate is not None:
                return NoteSuggestionRecord(**dict(duplicate))
            now = utc_now()
            row = conn.execute('''INSERT INTO note_suggestions (id, space_id, source_episode_id, action,
                    target_section_id, base_version, heading, proposed_content, source_quote, created_at, updated_at)
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?) RETURNING *''',
                (f'sug_{uuid4().hex}', space_id, source_episode_id, action, target_section_id,
                 target['version'] if target is not None else 0, heading, proposed_content, source_quote, now, now)).fetchone()
            return NoteSuggestionRecord(**dict(row))

    def list_suggestions(self, space_id: str, status: SuggestionStatus | None = 'pending') -> list[NoteSuggestionRecord]:
        with self._connect() as conn:
            if self._schema_status(conn) != 'current':
                return []
            where, args = (' AND status = ?', (space_id, status)) if status is not None else ('', (space_id,))
            return [NoteSuggestionRecord(**dict(r)) for r in conn.execute(
                f'SELECT * FROM note_suggestions WHERE space_id = ?{where} ORDER BY created_at, rowid', args)]

    def accept_suggestion(self, suggestion_id: str) -> NoteSectionRecord | None:
        with self._connect(write=True) as conn:
            s = conn.execute('SELECT * FROM note_suggestions WHERE id = ?', (suggestion_id,)).fetchone()
            if s is None or s['status'] in {'accepted', 'rejected'}:
                return None
            if s['status'] == 'stale':
                raise NoteConflictError('The suggestion is stale')
            now = utc_now()
            space_id, source, action = s['space_id'], s['source_episode_id'], s['action']
            target = _active_section(conn, s['target_section_id']) if action != 'add' else None
            valid_target = (action == 'add' or (target is not None and target['space_id'] == space_id
                                                and target['version'] == s['base_version']))
            if not valid_target or not _active_source(conn, space_id, source):
                conn.execute("UPDATE note_suggestions SET status = 'stale', updated_at = ? WHERE id = ?",
                             (now, suggestion_id))
            else:
                conn.execute("UPDATE note_suggestions SET status = 'accepted', updated_at = ? WHERE id = ?",
                             (now, suggestion_id))
                if action == 'add':
                    row = _insert_section(conn, space_id, s['heading'] or '个人约定', s['proposed_content'],
                                          0, False, 'auto', source, s['source_quote'], now)
                elif action == 'remove':
                    row = conn.execute('''UPDATE note_sections SET status = 'archived', version = version + 1,
                                          updated_at = ? WHERE id = ? RETURNING *''', (now, target['id'])).fetchone()
                else:
                    manual = target['origin'] == 'manual'
                    previous = target['content'] if manual or target['source_episode_id'] == source else None
                    row = conn.execute('''UPDATE note_sections SET heading = ?, content = ?, previous_content = ?,
                            source_episode_id = ?, source_quote = ?, version = version + 1, updated_at = ?
                            WHERE id = ? RETURNING *''', (s['heading'] or target['heading'], s['proposed_content'],
                            previous, None if manual else source, s['source_quote'], now, target['id'])).fetchone()
                return _record_change(conn, row, now)
        # Commit stale status before reporting the conflict to the caller.
        raise NoteConflictError('The target version or source no longer matches the suggestion')

    def reject_suggestion(self, suggestion_id: str) -> NoteSuggestionRecord | None:
        with self._connect(write=True) as conn:
            row = conn.execute('''UPDATE note_suggestions SET status = 'rejected', updated_at = ?
                                  WHERE id = ? AND status = 'pending' RETURNING *''',
                               (utc_now(), suggestion_id)).fetchone()
            return NoteSuggestionRecord(**dict(row)) if row else None
