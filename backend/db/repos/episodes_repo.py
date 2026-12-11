from __future__ import annotations

from collections.abc import Mapping
import json
import sqlite3
from uuid import uuid4

from contracts import EpisodeRecord, EpisodeStatus
from security import redact_secrets, validate_provider_base_url

from ..connection import SQLiteConnection, utc_now
from ._space_ops import bump_space, clear_recall_items, retract_episode_dependents


def _episode(row: sqlite3.Row) -> EpisodeRecord:
    values = dict(row)
    binding = values.pop('model_binding_json')
    return EpisodeRecord(**(values | {'is_verbatim': bool(row['is_verbatim']),
                                     'retracted': bool(row['retracted']),
                                     'model_binding': json.loads(binding) if binding else None}))


class EpisodesRepo(SQLiteConnection):
    def create_episode(
        self, conversation_id: str, turn_id: str, title: str, content: str, *, space_id: str | None = None,
        user_message_id: str | None = None, assistant_message_id: str | None = None,
        status: EpisodeStatus = 'verbatim', model_binding: Mapping[str, str] | None = None,
    ) -> EpisodeRecord:
        with self._connect(write=True) as conn:
            return self.register_turn_episode_in_tx(
                conn, conversation_id, turn_id, title, content, space_id=space_id, user_message_id=user_message_id,
                assistant_message_id=assistant_message_id, status=status, model_binding=model_binding,
            )

    @staticmethod
    def register_turn_episode_in_tx(
        conn: sqlite3.Connection, conversation_id: str, turn_id: str, title: str, content: str, *,
        space_id: str | None = None, user_message_id: str | None = None, assistant_message_id: str | None = None,
        status: EpisodeStatus = 'verbatim', model_binding: Mapping[str, str] | None = None,
    ) -> EpisodeRecord:
        """Register only a completed, consented pair in its conversation's space. Caller owns the transaction."""
        if not conn.in_transaction:
            raise ValueError('Episode registration requires a write transaction')
        if not turn_id or status not in {'verbatim', 'pending'}:
            raise ValueError('A turn ID and an initial verbatim or pending status are required')
        conv = conn.execute('SELECT space_id FROM conversations WHERE id = ?', (conversation_id,)).fetchone()
        if conv is None or (space_id is not None and conv['space_id'] != space_id):
            raise ValueError('Episode and conversation must belong to the same space')
        space_id = conv['space_id']
        messages = conn.execute('''SELECT id, role, memory_allowed, delivery_status FROM messages
                                   WHERE conversation_id = ? AND turn_id = ? AND role IN ('user', 'assistant')''',
                                (conversation_id, turn_id)).fetchall()
        pair = {r['role']: r['id'] for r in messages}
        if (len(messages) != 2 or len(pair) != 2
                or any(r['memory_allowed'] != 1 or r['delivery_status'] != 'complete' for r in messages)
                or (user_message_id is not None and user_message_id != pair.get('user'))
                or (assistant_message_id is not None and assistant_message_id != pair.get('assistant'))):
            raise ValueError('Episode sources must be this turn’s completed, memory-enabled message pair')
        # Bind only routing identifiers; never serialize a provider configuration or its API key.
        binding = ({key: value for key, value in model_binding.items()
                    if key in {'provider_id', 'model', 'protocol', 'base_url'} and isinstance(value, str)
                     or key == 'auto_apply_notes' and value in {'true', 'false'}}
                   if model_binding else {})
        if binding.get('base_url'):
            binding['base_url'] = validate_provider_base_url(binding['base_url'])
        now = utc_now()
        row = conn.execute('''INSERT INTO episodes
            (id, space_id, conversation_id, turn_id, user_message_id, assistant_message_id, title, content,
             status, model_binding_json, created_at, updated_at)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?) ON CONFLICT(conversation_id, turn_id) DO NOTHING RETURNING *''',
            (f'ep_{uuid4().hex}', space_id, conversation_id, turn_id, pair['user'], pair['assistant'], title, content,
             status, json.dumps(binding, ensure_ascii=False) if binding else '', now, now)).fetchone()
        if row is not None:
            bump_space(conn, space_id, now=now)
        else:
            row = conn.execute('SELECT * FROM episodes WHERE conversation_id = ? AND turn_id = ?',
                               (conversation_id, turn_id)).fetchone()
        return _episode(row)

    def list_episodes(self, space_id: str, conversation_id: str | None = None, *,
                      include_retracted: bool = False, limit: int | None = None) -> list[EpisodeRecord]:
        sql, args = 'SELECT * FROM episodes WHERE space_id = ?', [space_id]
        if conversation_id is not None:
            sql += ' AND conversation_id = ?'
            args.append(conversation_id)
        if not include_retracted:
            sql += ' AND retracted = 0'
        sql += ' ORDER BY created_at DESC, rowid DESC'
        if limit is not None:
            if limit < 0:
                raise ValueError('limit must be nonnegative')
            sql += ' LIMIT ?'
            args.append(limit)
        with self._connect() as conn:
            if self._schema_status(conn) != 'current':
                return []
            return [_episode(row) for row in conn.execute(sql, args)]

    def get_episode(self, episode_id: str) -> EpisodeRecord | None:
        with self._connect() as conn:
            if self._schema_status(conn) != 'current':
                return None
            row = conn.execute('SELECT * FROM episodes WHERE id = ?', (episode_id,)).fetchone()
            return _episode(row) if row else None

    def list_pending_episodes(self, limit: int = 50) -> list[EpisodeRecord]:
        if limit < 0:
            raise ValueError('limit must be nonnegative')
        with self._connect() as conn:
            if self._schema_status(conn) != 'current':
                return []
            return [_episode(row) for row in conn.execute('''SELECT * FROM episodes
                WHERE status = 'pending' AND retracted = 0 ORDER BY created_at, rowid LIMIT ?''', (limit,))]

    def claim_episode_for_processing(self, episode_id: str) -> EpisodeRecord | None:
        return self._transition_episode(episode_id, 'pending', 'working')

    def retry_episode(self, episode_id: str) -> EpisodeRecord | None:
        return self._transition_episode(episode_id, 'failed', 'pending')

    def mark_episode_failed(self, episode_id: str, error_message: str, *,
                            expected_updated_at: str | None = None) -> EpisodeRecord | None:
        return self._transition_episode(episode_id, 'working', 'failed', redact_secrets(error_message), expected_updated_at)

    def _transition_episode(self, episode_id: str, old_status: EpisodeStatus, new_status: EpisodeStatus, error_message: str = '',
                            expected_updated_at: str | None = None) -> EpisodeRecord | None:
        with self._connect(write=True) as conn:
            row = conn.execute('''UPDATE episodes SET status = ?, error_message = ?, updated_at = ?
                                  WHERE id = ? AND status = ? AND retracted = 0
                                  AND (? IS NULL OR updated_at = ?) RETURNING *''',
                               (new_status, error_message, utc_now(), episode_id, old_status,
                                expected_updated_at, expected_updated_at)).fetchone()
            return _episode(row) if row else None

    def update_episode_compressed(self, episode_id: str, title: str, content: str,
                                  embedding_blob: bytes | None = None, vector_fingerprint: str = '', *,
                                  expected_updated_at: str | None = None) -> EpisodeRecord | None:
        now = utc_now()
        with self._connect(write=True) as conn:
            row = conn.execute('''UPDATE episodes SET title = ?, content = ?, is_verbatim = 0,
                    status = 'compressed', error_message = '', embedding_blob = ?, vector_fingerprint = ?, updated_at = ?
                    WHERE id = ? AND status = 'working' AND retracted = 0
                    AND (? IS NULL OR updated_at = ?) RETURNING *''',
                (title, content, embedding_blob, vector_fingerprint, now, episode_id,
                 expected_updated_at, expected_updated_at)).fetchone()
            if row is None:
                return None
            clear_recall_items(conn, 'episode', [(row['space_id'], episode_id)])
            bump_space(conn, row['space_id'], now=now)
            return _episode(row)

    def delete_or_retract_episode(self, episode_id: str, *, hard_delete: bool = False) -> bool:
        with self._connect(write=True) as conn:
            row = conn.execute('SELECT space_id, retracted FROM episodes WHERE id = ?', (episode_id,)).fetchone()
            if row is None or (row['retracted'] and not hard_delete):
                return False
            retract_episode_dependents(conn, [(row['space_id'], episode_id)])
            if hard_delete:
                conn.execute('DELETE FROM episodes WHERE id = ?', (episode_id,))
            else:
                conn.execute('''UPDATE episodes SET retracted = 1, embedding_blob = NULL, vector_fingerprint = '',
                                model_binding_json = '', updated_at = ? WHERE id = ?''', (utc_now(), episode_id))
        return True

    def mark_episode_verbatim(self, episode_id: str, *, embedding_blob: bytes | None = None,
                              vector_fingerprint: str = '') -> EpisodeRecord | None:
        """Complete a short turn without changing its title or original text."""
        now = utc_now()
        with self._connect(write=True) as conn:
            row = conn.execute('''UPDATE episodes SET status = 'verbatim', is_verbatim = 1, error_message = '',
                    embedding_blob = ?, vector_fingerprint = ?, updated_at = ?
                    WHERE id = ? AND status IN ('pending', 'working') AND retracted = 0 RETURNING *''',
                (embedding_blob, vector_fingerprint, now, episode_id)).fetchone()
            if row is None:
                return None
            clear_recall_items(conn, 'episode', [(row['space_id'], episode_id)])
            bump_space(conn, row['space_id'], now=now)
            return _episode(row)

    def reclaim_stale_working_episodes(self) -> list[EpisodeRecord]:
        """At worker startup, recover only the interrupted jobs bound to loopback."""
        from llm.provider import _is_loopback, normalize_base_url

        recovered = []
        with self._connect(write=True) as conn:
            now = utc_now()
            rows = conn.execute("SELECT * FROM episodes WHERE status = 'working' AND retracted = 0 "
                                'ORDER BY created_at, rowid').fetchall()
            for row in rows:
                binding = _episode(row).model_binding or {}
                try:
                    local = bool(binding.get('base_url') and _is_loopback(normalize_base_url(binding['base_url'])))
                except ValueError:
                    local = False
                error = '' if local else '上次整理中断，未自动续发至云端，可手动重试。'
                updated = conn.execute('''UPDATE episodes SET status = ?, error_message = ?, updated_at = ?
                                          WHERE id = ? RETURNING *''',
                                       ('pending' if local else 'failed', error, now, row['id'])).fetchone()
                if local:
                    recovered.append(_episode(updated))
        return recovered
