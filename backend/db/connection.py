from __future__ import annotations

from collections.abc import Iterator
from contextlib import closing, contextmanager
from datetime import datetime, timezone
from pathlib import Path
import sqlite3
from typing import Literal

SchemaStatus = Literal["empty", "legacy", "legacy_v2", "current", "unsupported"]
SCHEMA_PATH = Path(__file__).with_name("schema.sql")
_BASE_COLUMNS = {
    "model_providers": "id name base_url api_key models_json is_enabled created_at",
    "conversations": "id title active_provider_id active_model memory_enabled active_skills_json created_at updated_at",
    "messages": "id conversation_id role content model_used tool_calls_json memory_refs_json memory_events_json created_at",
    "memories": "id layer category content source_message_id source_quote confidence embedding_blob is_pinned is_enabled status replaced_by_id created_at updated_at",
    "session_summaries": "id conversation_id summary_text key_topics_json covered_until_msg_id embedding_blob updated_at",
}
_PRIVACY_COLUMNS = {
    "messages": {"memory_allowed", "turn_id", "delivery_status", "postprocess_error_flags"},
    "session_summaries": {"trusted"},
    "memories": {"recall_origin", "change_undone", "publication_state", "pending_target_id"},
}
_V3_COLUMNS = {
    "model_providers": "protocol",
    "conversations": "space_id preset_id",
}
_V3_TABLES = {
    "memory_spaces": "id name description allow_cross_session_recall note_revision recall_revision created_at updated_at",
    "presets": "id name space_id system_style default_memory_enabled is_builtin created_at",
    "episodes": ("id space_id conversation_id turn_id user_message_id assistant_message_id title content is_verbatim "
                 "status error_message embedding_blob vector_fingerprint retracted model_binding_json created_at updated_at"),
    "note_sections": ("id space_id heading content sort_order is_pinned origin source_episode_id source_quote version "
                      "previous_content status created_at updated_at"),
    "note_suggestions": ("id space_id source_episode_id action target_section_id base_version heading proposed_content "
                         "source_quote status created_at updated_at"),
    "documents": "id space_id filename file_format doc_version is_enabled created_at updated_at",
    "document_chunks": "id document_id space_id chunk_index heading_path content embedding_blob vector_fingerprint",
    "recall_index_cache": "cache_id space_id kind item_id lexical_digest vector_digest vector_fingerprint vector",
    "recall_fts": "scope tokens",
}
_FTS_SHADOWS = {f"recall_fts_{suffix}" for suffix in ("data", "idx", "content", "docsize", "config")}


class PrivacySchemaError(RuntimeError):
    """The database cannot safely accept writes with the current privacy contract."""


def detect_schema(conn: sqlite3.Connection) -> SchemaStatus:
    version = conn.execute("PRAGMA user_version").fetchone()[0]
    objects = {(row[0], row[1]): row[2] for row in conn.execute(
        "SELECT type, name, sql FROM sqlite_master WHERE name NOT GLOB 'sqlite_*'"
    )}
    if not objects and version == 0:
        return "empty"
    if version not in (0, 2, 3):
        return "unsupported"
    required_tables = _BASE_COLUMNS | (_V3_TABLES if version == 3 else {})
    table_names = set(required_tables) | (_FTS_SHADOWS if version == 3 else set())
    if {name for kind, name in objects if kind == "table"} != table_names:
        return "unsupported"

    for table, required in required_tables.items():
        columns = {r[1] for r in conn.execute(f"PRAGMA table_info({table})")}
        privacy = _PRIVACY_COLUMNS.get(table, set())
        v3 = set(_V3_COLUMNS.get(table, "").split())
        if (not columns.issuperset(required.split())
                or (columns & privacy) != (privacy if version >= 2 else set())
                or (columns & v3) != (v3 if version == 3 else set())):
            return "unsupported"
    if version == 0:
        return "legacy"
    # 写操作依赖该触发器使过期候选失效。缺少它的半升级库只能只读。
    if ("trigger", "discard_stale_memory_replacements") not in objects:
        return "unsupported"
    if version == 2:
        return "legacy_v2"
    fts_sql = (objects.get(("table", "recall_fts")) or "").lower().split()
    if fts_sql[:3] != ["create", "virtual", "table"] or "fts5(" not in "".join(fts_sql):
        return "unsupported"
    return "current"


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


class SQLiteConnection:
    """Open SQLite transactions and cache only a verified current schema per instance."""

    def __init__(self, db_path: str | Path):
        self.db_path = Path(db_path)
        self._current_schema_signature: tuple[int, int, int, int] | None = None

    @contextmanager
    def _connect(self, *, write: bool = False, initialize: bool = False) -> Iterator[sqlite3.Connection]:
        mode = "rwc" if initialize else "rw" if write else "ro"
        uri = self.db_path.resolve().as_uri() + f"?mode={mode}"
        with closing(sqlite3.connect(uri, uri=True, timeout=15.0)) as conn, conn:
            conn.row_factory = sqlite3.Row
            conn.execute("PRAGMA busy_timeout = 15000")
            conn.execute("PRAGMA foreign_keys = ON")
            if write:
                # 格式检查、业务前置条件和实际写入使用同一写事务。
                conn.execute("BEGIN IMMEDIATE")
                if self._schema_status(conn) != "current":
                    raise PrivacySchemaError("当前数据库不支持安全写入；请先备份并离线升级，原聊天仍可查看。")
            elif not initialize:
                conn.execute("BEGIN")  # Pin the same snapshot for schema checks and reads.
            yield conn

    def _schema_status(self, conn: sqlite3.Connection) -> SchemaStatus:
        file_stat = self.db_path.stat()
        signature = (
            file_stat.st_dev, file_stat.st_ino,
            conn.execute("PRAGMA schema_version").fetchone()[0],
            conn.execute("PRAGMA user_version").fetchone()[0],
        )
        if signature == self._current_schema_signature:
            return "current"
        status = detect_schema(conn)
        self._current_schema_signature = signature if status == "current" else None
        return status

    def schema_status(self) -> SchemaStatus:
        if not self.db_path.exists():
            self._current_schema_signature = None
            return "empty"
        with self._connect() as conn:
            return self._schema_status(conn)

    def init_db(self) -> None:
        # 已有库只探测，不修改日志模式、表结构或历史数据。
        if self.schema_status() != "empty":
            return
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        with self._connect(initialize=True) as conn:
            if self._schema_status(conn) == "empty":
                conn.executescript(SCHEMA_PATH.read_text(encoding="utf-8"))
        if self.schema_status() != "current":
            raise PrivacySchemaError("新数据库格式验证失败。")
