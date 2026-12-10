from __future__ import annotations

from collections.abc import Iterable, Mapping
from pathlib import PureWindowsPath
import sqlite3
from typing import Any, Protocol
from uuid import uuid4

from contracts import DocumentChunkRecord, DocumentRecord

from ..connection import SQLiteConnection, utc_now
from ._space_ops import bump_space, clear_recall_items


class _Chunk(Protocol):
    chunk_index: int
    heading_path: str
    content: str


def _document(row: sqlite3.Row, chunk_count: int | None = None) -> DocumentRecord:
    values = dict(row)
    if chunk_count is not None:
        values['chunk_count'] = int(chunk_count)
    values.setdefault('chunk_count', 0)
    values['is_enabled'] = bool(row['is_enabled'])
    return DocumentRecord(**values)


def _clear_document_cache(conn: sqlite3.Connection, document_id: str) -> None:
    clear_recall_items(conn, 'document_chunk', conn.execute(
        'SELECT space_id, id FROM document_chunks WHERE document_id = ?', (document_id,),
    ))


class DocumentsRepo(SQLiteConnection):
    def import_document(self, space_id: str, filename: str, chunks: Iterable[_Chunk | Mapping[str, Any]], *,
                        file_format: str | None = None) -> DocumentRecord:
        """Persist already parsed chunks together with their document metadata."""
        filename = PureWindowsPath(filename).name.strip()
        file_format = (file_format if file_format is not None else PureWindowsPath(filename).suffix).lower().lstrip('.')
        if file_format == 'markdown':
            file_format = 'md'
        if not filename or file_format not in {'md', 'txt'}:
            raise ValueError('A Markdown or plain text filename is required')
        doc_id = f'doc_{uuid4().hex}'
        now = utc_now()
        chunk_rows = []
        for chunk in chunks:
            if isinstance(chunk, Mapping):
                index, path, content = chunk['chunk_index'], chunk.get('heading_path', ''), chunk['content']
                blob, fingerprint = chunk.get('embedding_blob'), chunk.get('vector_fingerprint', '')
            else:
                index, path, content = chunk.chunk_index, chunk.heading_path, chunk.content
                blob, fingerprint = getattr(chunk, 'embedding_blob', None), getattr(chunk, 'vector_fingerprint', '')
            if type(index) is not int or index < 0 or not isinstance(content, str) or not content.strip():
                raise ValueError('Each document chunk requires a nonnegative index and nonempty text')
            chunk_rows.append((f'chunk_{uuid4().hex}', doc_id, space_id, index, path, content, blob, fingerprint))
        if not chunk_rows:
            raise ValueError('No document chunks to import')
        with self._connect(write=True) as conn:
            row = conn.execute('''INSERT INTO documents (id, space_id, filename, file_format, created_at, updated_at)
                                  VALUES (?, ?, ?, ?, ?, ?) RETURNING *''',
                               (doc_id, space_id, filename, file_format, now, now)).fetchone()
            conn.executemany('''INSERT INTO document_chunks (id, document_id, space_id, chunk_index, heading_path,
                                content, embedding_blob, vector_fingerprint) VALUES (?, ?, ?, ?, ?, ?, ?, ?)''', chunk_rows)
            bump_space(conn, space_id, now=now)
            return _document(row, len(chunk_rows))

    def list_documents(self, space_id: str) -> list[DocumentRecord]:
        with self._connect() as conn:
            if self._schema_status(conn) != 'current':
                return []
            return [_document(r, r['chunk_count']) for r in conn.execute('''
                SELECT d.*, COUNT(c.id) AS chunk_count
                FROM documents d LEFT JOIN document_chunks c ON c.document_id = d.id
                WHERE d.space_id = ?
                GROUP BY d.id
                ORDER BY d.created_at DESC, d.rowid DESC''', (space_id,))]

    def get_document(self, document_id: str) -> DocumentRecord | None:
        with self._connect() as conn:
            if self._schema_status(conn) != 'current':
                return None
            row = conn.execute('''SELECT d.*, COUNT(c.id) AS chunk_count
                                  FROM documents d LEFT JOIN document_chunks c ON c.document_id = d.id
                                  WHERE d.id = ? GROUP BY d.id''', (document_id,)).fetchone()
            return _document(row, row['chunk_count']) if row else None

    def list_enabled_document_chunks(self, space_id: str) -> list[DocumentChunkRecord]:
        with self._connect() as conn:
            if self._schema_status(conn) != 'current':
                return []
            return [DocumentChunkRecord(**dict(r)) for r in conn.execute('''SELECT c.* FROM document_chunks c
                JOIN documents d ON d.id = c.document_id AND c.space_id = d.space_id
                WHERE c.space_id = ? AND d.is_enabled = 1 ORDER BY d.created_at, d.rowid, c.chunk_index''', (space_id,))]

    def set_document_enabled(self, document_id: str, is_enabled: bool) -> DocumentRecord | None:
        if type(is_enabled) is not bool:
            raise ValueError('Expected a boolean document visibility')
        with self._connect(write=True) as conn:
            row = conn.execute('''SELECT d.*, COUNT(c.id) AS chunk_count
                                  FROM documents d LEFT JOIN document_chunks c ON c.document_id = d.id
                                  WHERE d.id = ? GROUP BY d.id''', (document_id,)).fetchone()
            if row is None or row['is_enabled'] == is_enabled:
                return _document(row, row['chunk_count']) if row else None
            now = utc_now()
            row = conn.execute('UPDATE documents SET is_enabled = ?, updated_at = ? WHERE id = ? RETURNING *',
                               (is_enabled, now, document_id)).fetchone()
            if not is_enabled:
                _clear_document_cache(conn, document_id)
            bump_space(conn, row['space_id'], now=now)
            count = conn.execute('SELECT COUNT(*) AS n FROM document_chunks WHERE document_id = ?',
                                 (document_id,)).fetchone()['n']
            return _document(row, count)

    def delete_document(self, document_id: str) -> bool:
        with self._connect(write=True) as conn:
            row = conn.execute('SELECT space_id FROM documents WHERE id = ?', (document_id,)).fetchone()
            if row is None:
                return False
            _clear_document_cache(conn, document_id)
            conn.execute('DELETE FROM documents WHERE id = ?', (document_id,))
            bump_space(conn, row['space_id'], now=utc_now())
        return True
