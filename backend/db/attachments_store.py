from __future__ import annotations

import base64
from collections.abc import Iterator, Sequence
from contextlib import closing, contextmanager
from datetime import datetime, timedelta, timezone
import re
import sqlite3
from pathlib import Path
from uuid import uuid4

from contracts import AttachmentRecord

MAX_IMAGE_BYTES = 8 * 1024 * 1024
_ATTACHMENT_ID_RE = re.compile(r"^att_[0-9a-f]{16}$")
_SAFE_FOLDER_RE = re.compile(r"[^0-9A-Za-z._-]+")


def detect_image_mime(data: bytes) -> tuple[str, str] | None:
    """Return the trusted MIME type and extension for supported image bytes."""
    if data.startswith(b"\x89PNG\r\n\x1a\n"):
        return "image/png", ".png"
    if data.startswith(b"\xff\xd8\xff"):
        return "image/jpeg", ".jpg"
    if len(data) >= 12 and data[:4] == b"RIFF" and data[8:12] == b"WEBP":
        return "image/webp", ".webp"
    if data.startswith((b"GIF87a", b"GIF89a")):
        return "image/gif", ".gif"
    return None


class AttachmentStore:
    """Isolated local image storage, deliberately separate from memorychat.db."""

    def __init__(self, root_dir: str | Path):
        self.root_dir = Path(root_dir)
        self.db_path = self.root_dir / "attachments.db"
        self._initialized = False

    def _ensure_initialized(self) -> None:
        if self._initialized and self.db_path.exists():
            return
        self.root_dir.mkdir(parents=True, exist_ok=True)
        self._initialize_db()
        self._initialized = True

    @contextmanager
    def _connect(self, *, write: bool = False) -> Iterator[sqlite3.Connection]:
        with closing(sqlite3.connect(self.db_path, timeout=15.0)) as conn, conn:
            conn.row_factory = sqlite3.Row
            conn.execute("PRAGMA busy_timeout = 15000")
            conn.execute("PRAGMA journal_mode = WAL")
            if write:
                conn.execute("BEGIN IMMEDIATE")
            yield conn

    def _initialize_db(self) -> None:
        with self._connect() as conn:
            conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS attachments (
                    id TEXT PRIMARY KEY,
                    conversation_id TEXT NOT NULL DEFAULT '',
                    message_id TEXT NOT NULL DEFAULT '',
                    filename TEXT NOT NULL,
                    mime_type TEXT NOT NULL,
                    size_bytes INTEGER NOT NULL,
                    width INTEGER NOT NULL DEFAULT 0,
                    height INTEGER NOT NULL DEFAULT 0,
                    rel_path TEXT NOT NULL,
                    created_at TEXT NOT NULL
                );
                CREATE INDEX IF NOT EXISTS idx_attachments_conversation
                    ON attachments(conversation_id);
                CREATE INDEX IF NOT EXISTS idx_attachments_message
                    ON attachments(message_id);
                """
            )

    @staticmethod
    def _record(row: sqlite3.Row) -> AttachmentRecord:
        return AttachmentRecord(
            id=str(row["id"]),
            conversation_id=str(row["conversation_id"]),
            message_id=str(row["message_id"]),
            filename=str(row["filename"]),
            mime_type=str(row["mime_type"]),
            size_bytes=int(row["size_bytes"]),
            width=int(row["width"]),
            height=int(row["height"]),
            rel_path=str(row["rel_path"]),
            created_at=str(row["created_at"]),
        )

    @staticmethod
    def _clean_filename(filename: str) -> str:
        # Treat both POSIX and Windows separators as untrusted input.
        candidate = re.split(r"[\\/]", str(filename))[-1].strip()
        candidate = "".join(ch for ch in candidate if ord(ch) >= 32 and ch != "\x7f")
        if not candidate or candidate in {".", ".."}:
            raise ValueError("文件名不能为空。")
        return candidate[:255]

    @staticmethod
    def _safe_folder(conversation_id: str) -> str:
        if not conversation_id:
            return "_staging"
        folder = _SAFE_FOLDER_RE.sub("_", str(conversation_id)).strip("._")
        return folder[:128] or "_staging"

    def _safe_path(self, rel_path: str) -> Path:
        root = self.root_dir.resolve()
        candidate = (self.root_dir / rel_path).resolve()
        if not candidate.is_relative_to(root):
            raise ValueError("附件路径无效。")
        return candidate

    @staticmethod
    def _validate_id(att_id: str) -> None:
        if not _ATTACHMENT_ID_RE.fullmatch(str(att_id)):
            raise ValueError("附件不存在。")

    def save_image(
        self,
        data: bytes,
        filename: str,
        *,
        width: int = 0,
        height: int = 0,
        conversation_id: str = "",
    ) -> AttachmentRecord:
        if not data:
            raise ValueError("图片不能为空。")
        if len(data) > MAX_IMAGE_BYTES:
            raise ValueError("图片大小不能超过 8MB。")
        detected = detect_image_mime(data)
        if detected is None:
            raise ValueError("仅支持 PNG、JPEG、WebP 或 GIF 图片。")
        mime_type, extension = detected
        safe_filename = self._clean_filename(filename)
        self._ensure_initialized()
        att_id = f"att_{uuid4().hex[:16]}"
        folder = self._safe_folder(conversation_id)
        rel_path = Path(folder, f"{att_id}{extension}").as_posix()
        file_path = self._safe_path(rel_path)
        file_path.parent.mkdir(parents=True, exist_ok=True)
        file_path.write_bytes(data)
        created_at = datetime.now(timezone.utc).isoformat()
        try:
            with self._connect() as conn:
                conn.execute(
                    """
                    INSERT INTO attachments
                    (id, conversation_id, message_id, filename, mime_type, size_bytes,
                     width, height, rel_path, created_at)
                    VALUES (?, ?, '', ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        att_id,
                        str(conversation_id or ""),
                        safe_filename,
                        mime_type,
                        len(data),
                        max(0, int(width)),
                        max(0, int(height)),
                        rel_path,
                        created_at,
                    ),
                )
        except Exception:
            try:
                file_path.unlink(missing_ok=True)
            except OSError:
                pass
            raise
        return AttachmentRecord(
            id=att_id,
            conversation_id=str(conversation_id or ""),
            message_id="",
            filename=safe_filename,
            mime_type=mime_type,
            size_bytes=len(data),
            width=max(0, int(width)),
            height=max(0, int(height)),
            rel_path=rel_path,
            created_at=created_at,
        )

    def get(self, att_id: str) -> AttachmentRecord | None:
        if not _ATTACHMENT_ID_RE.fullmatch(str(att_id)) or not self.db_path.exists():
            return None
        with self._connect() as conn:
            row = conn.execute("SELECT * FROM attachments WHERE id = ?", (att_id,)).fetchone()
        return self._record(row) if row is not None else None

    def read_bytes(self, att_id: str) -> tuple[AttachmentRecord, bytes] | None:
        record = self.get(att_id)
        if record is None:
            return None
        path = self._safe_path(record.rel_path)
        try:
            return record, path.read_bytes()
        except (FileNotFoundError, OSError):
            return None

    def to_data_url(self, att_id: str) -> str | None:
        item = self.read_bytes(att_id)
        if item is None:
            return None
        record, data = item
        encoded = base64.b64encode(data).decode("ascii")
        return f"data:{record.mime_type};base64,{encoded}"

    def validate_for_conversation(
        self, att_ids: Sequence[str], conversation_id: str
    ) -> list[AttachmentRecord]:
        result: list[AttachmentRecord] = []
        seen: set[str] = set()
        for att_id in att_ids:
            if att_id in seen:
                continue
            seen.add(att_id)
            record = self.get(att_id)
            if (
                record is None
                or record.message_id != ""
                or record.conversation_id not in {"", conversation_id}
            ):
                raise ValueError("附件不存在或不属于当前会话。")
            result.append(record)
        return result

    def bind_to_message(
        self,
        att_ids: Sequence[str],
        *,
        conversation_id: str,
        message_id: str,
    ) -> list[AttachmentRecord]:
        unique_ids = list(dict.fromkeys(att_ids))
        if not unique_ids:
            return []
        if not self.db_path.exists():
            raise ValueError("附件不存在或不属于当前会话。")
        with self._connect(write=True) as conn:
            try:
                rows: list[sqlite3.Row] = []
                for att_id in unique_ids:
                    self._validate_id(att_id)
                    row = conn.execute(
                        "SELECT * FROM attachments WHERE id = ?", (att_id,)
                    ).fetchone()
                    if (
                        row is None
                        or str(row["message_id"])
                        or str(row["conversation_id"]) not in {"", conversation_id}
                    ):
                        raise ValueError("附件不存在或不属于当前会话。")
                    rows.append(row)
                conn.executemany(
                    "UPDATE attachments SET conversation_id = ?, message_id = ? WHERE id = ?",
                    [(conversation_id, message_id, att_id) for att_id in unique_ids],
                )
                return [
                    AttachmentRecord(
                        id=record.id,
                        conversation_id=conversation_id,
                        message_id=message_id,
                        filename=record.filename,
                        mime_type=record.mime_type,
                        size_bytes=record.size_bytes,
                        width=record.width,
                        height=record.height,
                        rel_path=record.rel_path,
                        created_at=record.created_at,
                    )
                    for record in (self._record(row) for row in rows)
                ]
            except Exception:
                conn.rollback()
                raise

    def list_for_conversation(self, conversation_id: str) -> dict[str, list[AttachmentRecord]]:
        if not self.db_path.exists():
            return {}
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT * FROM attachments WHERE conversation_id = ? AND message_id != '' ORDER BY created_at ASC, id ASC",
                (conversation_id,),
            ).fetchall()
        grouped: dict[str, list[AttachmentRecord]] = {}
        for row in rows:
            record = self._record(row)
            grouped.setdefault(record.message_id, []).append(record)
        return grouped

    def _delete_records(self, records: Sequence[AttachmentRecord]) -> int:
        if not records:
            return 0
        with self._connect() as conn:
            conn.executemany("DELETE FROM attachments WHERE id = ?", [(r.id,) for r in records])
        for record in records:
            try:
                path = self._safe_path(record.rel_path)
                parent = path.parent
                path.unlink(missing_ok=True)
                while parent != self.root_dir.resolve() and parent.is_relative_to(self.root_dir.resolve()):
                    try:
                        parent.rmdir()
                    except OSError:
                        break
                    parent = parent.parent
            except (OSError, ValueError):
                continue
        return len(records)

    def unbind_for_message(self, conversation_id: str, message_id: str) -> list[str]:
        """解绑单条用户消息的附件供编辑/重发复用，保留 conversation_id 归属。"""
        if not message_id or not self.db_path.exists():
            return []
        with self._connect(write=True) as conn:
            rows = conn.execute(
                "SELECT id FROM attachments WHERE conversation_id = ? AND message_id = ? ORDER BY created_at ASC, id ASC",
                (conversation_id, message_id),
            ).fetchall()
            att_ids = [str(row["id"]) for row in rows]
            if att_ids:
                # 刷新时间戳避免超过 1 小时的旧消息附件在重发间隙被 cleanup_orphans 误清，并保持原有顺序。
                now = datetime.now(timezone.utc)
                conn.executemany(
                    "UPDATE attachments SET message_id = '', created_at = ? WHERE conversation_id = ? AND id = ?",
                    [
                        ((now + timedelta(microseconds=idx)).isoformat(), conversation_id, att_id)
                        for idx, att_id in enumerate(att_ids)
                    ],
                )
        return att_ids

    def delete_for_messages(self, conversation_id: str, message_ids: Sequence[str]) -> int:
        ids = [mid for mid in dict.fromkeys(message_ids) if mid]
        if not ids or not self.db_path.exists():
            return 0
        placeholders = ",".join("?" for _ in ids)
        with self._connect() as conn:
            rows = conn.execute(
                f"SELECT * FROM attachments WHERE conversation_id = ? AND message_id IN ({placeholders})",
                [conversation_id, *ids],
            ).fetchall()
        return self._delete_records([self._record(row) for row in rows])

    def delete_for_conversation(self, conversation_id: str) -> int:
        if not self.db_path.exists():
            return 0
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT * FROM attachments WHERE conversation_id = ?", (conversation_id,)
            ).fetchall()
        return self._delete_records([self._record(row) for row in rows])

    def delete_unbound(self, att_id: str) -> bool:
        if not _ATTACHMENT_ID_RE.fullmatch(str(att_id)) or not self.db_path.exists():
            return False
        with self._connect() as conn:
            row = conn.execute(
                "SELECT * FROM attachments WHERE id = ? AND message_id = ''", (att_id,)
            ).fetchone()
        if row is None:
            return False
        return self._delete_records([self._record(row)]) > 0

    def cleanup_orphans(self, max_age_seconds: int = 3600) -> int:
        if not self.db_path.exists():
            return 0
        cutoff = datetime.now(timezone.utc) - timedelta(seconds=max(0, int(max_age_seconds)))
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT * FROM attachments WHERE message_id = '' AND created_at < ?",
                (cutoff.isoformat(),),
            ).fetchall()
        return self._delete_records([self._record(row) for row in rows])
