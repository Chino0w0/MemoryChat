from __future__ import annotations

from collections.abc import Iterable
import sqlite3
from typing import Literal

from ..connection import utc_now


CacheKind = Literal['episode', 'note_section', 'document_chunk']


def bump_space(conn: sqlite3.Connection, space_id: str, *, notes: bool = False, now: str) -> None:
    conn.execute('''UPDATE memory_spaces SET recall_revision = recall_revision + 1,
                    note_revision = note_revision + ?, updated_at = ? WHERE id = ?''',
                 (int(notes), now, space_id))


def clear_recall_items(conn: sqlite3.Connection, kind: CacheKind,
                       items: Iterable[tuple[str, str]]) -> None:
    # The FTS rowid is the cache_id, not the source item's identifier.
    keys = [(space, kind, item_id) for space, item_id in items]
    selection = 'SELECT cache_id FROM recall_index_cache WHERE space_id = ? AND kind = ? AND item_id = ?'
    conn.executemany(f'DELETE FROM recall_fts WHERE rowid IN ({selection})', keys)
    conn.executemany('DELETE FROM recall_index_cache WHERE space_id = ? AND kind = ? AND item_id = ?', keys)


def stale_note_targets(conn: sqlite3.Connection, section_ids: Iterable[str], *, now: str) -> None:
    conn.executemany('''UPDATE note_suggestions SET status = 'stale', updated_at = ?
                        WHERE target_section_id = ? AND status = 'pending' ''',
                     ((now, section_id) for section_id in section_ids))


def retract_episode_dependents(conn: sqlite3.Connection, episodes: Iterable[tuple[str, str]]) -> None:
    """Withdraw derived data before episode or conversation FK actions unlink its source."""
    episodes = list(episodes)  # (space_id, episode_id), collected inside the write transaction.
    now = utc_now()
    spaces = {space_id for space_id, _ in episodes}
    sections: list[tuple[str, str]] = []
    for _, episode_id in episodes:
        rows = conn.execute('''UPDATE note_sections SET status = 'retracted', version = version + 1, updated_at = ?
                               WHERE source_episode_id = ? AND origin = 'auto' AND status = 'active'
                               RETURNING space_id, id''', (now, episode_id)).fetchall()
        sections.extend((row['space_id'], row['id']) for row in rows)
        conn.execute('''UPDATE note_suggestions SET status = 'stale', updated_at = ?
                        WHERE source_episode_id = ? AND status = 'pending' ''', (now, episode_id))
    stale_note_targets(conn, (section_id for _, section_id in sections), now=now)
    clear_recall_items(conn, 'episode', episodes)
    clear_recall_items(conn, 'note_section', sections)
    spaces.update(space_id for space_id, _ in sections)
    for space_id in spaces:
        bump_space(conn, space_id, notes=True, now=now)
