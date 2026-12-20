from __future__ import annotations

from contextlib import closing
from datetime import datetime, timezone
import io
import json
from pathlib import Path
import sqlite3
import tempfile
from zipfile import ZIP_DEFLATED, ZipFile

from fastapi import APIRouter, HTTPException
from fastapi.responses import Response

from db.attachments_store import AttachmentStore
from db.repository import Repository


def _sqlite_backup(source_path: Path, destination_path: Path) -> None:
    """通过 SQLite backup API 快照，避免直接复制 WAL 中正在写入的数据库。"""
    with (
        closing(sqlite3.connect(source_path, timeout=15.0)) as source,
        closing(sqlite3.connect(destination_path, timeout=15.0)) as destination,
    ):
        source.execute('PRAGMA busy_timeout = 15000')
        source.backup(destination)
        destination.commit()


def _safe_attachment_path(root: Path, rel_path: str, *, db_path: Path) -> tuple[str, Path] | None:
    if not rel_path or Path(rel_path).name.endswith('.tmp'):
        return None
    resolved_root = root.resolve()
    candidate = (resolved_root / rel_path).resolve()
    try:
        safe_rel = candidate.relative_to(resolved_root).as_posix()
    except ValueError:
        return None
    if candidate == db_path.resolve() or not candidate.is_file():
        return None
    return safe_rel, candidate


def _build_backup(repo: Repository, attachment_store: AttachmentStore | None) -> tuple[bytes, str]:
    if not repo.db_path.is_file():
        raise HTTPException(status_code=404, detail='数据库文件不存在，暂无法导出备份。')
    exported_at = datetime.now(timezone.utc).isoformat()
    stamp = datetime.now().strftime('%Y%m%d-%H%M%S')
    filename = f'memorychat-backup-{stamp}.zip'

    with tempfile.TemporaryDirectory(prefix='memorychat-backup-') as temp_dir:
        temp_root = Path(temp_dir)
        memory_db = temp_root / 'memorychat.db'
        _sqlite_backup(repo.db_path, memory_db)
        with closing(sqlite3.connect(memory_db)) as conn:
            user_version = int(conn.execute('PRAGMA user_version').fetchone()[0])

        attachment_db = attachment_store.db_path if attachment_store is not None else repo.db_path.parent / 'attachments' / 'attachments.db'
        attachment_root = attachment_store.root_dir if attachment_store is not None else attachment_db.parent
        attachment_db_copy = temp_root / 'attachments.db'
        attachment_map: dict[str, Path] = {}
        has_attachments_db = attachment_db.is_file()
        if has_attachments_db:
            _sqlite_backup(attachment_db, attachment_db_copy)
            with closing(sqlite3.connect(attachment_db_copy)) as conn:
                rows = conn.execute('SELECT rel_path FROM attachments').fetchall()
            for (rel_path,) in rows:
                resolved = _safe_attachment_path(attachment_root, str(rel_path), db_path=attachment_db)
                if resolved is not None:
                    safe_rel, safe_path = resolved
                    attachment_map.setdefault(safe_rel, safe_path)

        manifest = {
            'exported_at': exported_at,
            'db_user_version': user_version,
            'attachment_count': len(attachment_map),
            'has_attachments_db': has_attachments_db,
        }
        output = io.BytesIO()
        with ZipFile(output, 'w', compression=ZIP_DEFLATED) as archive:
            archive.write(memory_db, 'memorychat.db')
            if has_attachments_db:
                archive.write(attachment_db_copy, 'attachments/attachments.db')
                for safe_rel, path in attachment_map.items():
                    archive.write(path, f'attachments/{safe_rel}')
            archive.writestr('manifest.json', json.dumps(manifest, ensure_ascii=False, indent=2))
        return output.getvalue(), filename


def build_backup_router(repo: Repository, attachment_store: AttachmentStore | None = None) -> APIRouter:
    router = APIRouter(prefix='/backup')

    @router.get('/export')
    def export_backup() -> Response:
        payload, filename = _build_backup(repo, attachment_store)
        return Response(
            content=payload,
            media_type='application/zip',
            headers={
                'Content-Disposition': f'attachment; filename="{filename}"',
                'Cache-Control': 'no-store',
                'X-Content-Type-Options': 'nosniff',
            },
        )

    return router
