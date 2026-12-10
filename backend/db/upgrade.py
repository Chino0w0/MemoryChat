"""离线升级：先关闭应用，在 backend 目录运行 python -m db.upgrade <数据库> --backup <新备份文件>。"""
from __future__ import annotations

import argparse
from contextlib import closing
import os
from pathlib import Path
import sqlite3

from .connection import SCHEMA_PATH, PrivacySchemaError, detect_schema


_ADDITIONS = (
    "ALTER TABLE messages ADD COLUMN memory_allowed INTEGER CHECK(memory_allowed IN (0, 1))",
    "ALTER TABLE messages ADD COLUMN turn_id TEXT",
    """ALTER TABLE messages ADD COLUMN postprocess_error_flags INTEGER NOT NULL DEFAULT 0
       CHECK(postprocess_error_flags IN (0, 1, 2, 3))""",
    """ALTER TABLE messages ADD COLUMN delivery_status TEXT NOT NULL DEFAULT 'complete'
       CHECK(delivery_status IN ('complete', 'pending', 'failed', 'cancelled'))""",
    "ALTER TABLE session_summaries ADD COLUMN trusted INTEGER NOT NULL DEFAULT 0 CHECK(trusted IN (0, 1))",
    """ALTER TABLE memories ADD COLUMN recall_origin TEXT NOT NULL DEFAULT 'unreviewed'
       CHECK(recall_origin IN ('unreviewed', 'manual', 'message'))""",
    "ALTER TABLE memories ADD COLUMN change_undone INTEGER NOT NULL DEFAULT 0 CHECK(change_undone IN (0, 1))",
    """ALTER TABLE memories ADD COLUMN publication_state TEXT NOT NULL DEFAULT 'published'
       CHECK(publication_state IN ('published', 'staged', 'discarded'))""",
    "ALTER TABLE memories ADD COLUMN pending_target_id TEXT",
    "CREATE INDEX staged_memory_source ON memories(source_message_id) WHERE publication_state = 'staged'",
    "CREATE INDEX staged_memory_target ON memories(pending_target_id) WHERE publication_state = 'staged'",
    """CREATE TRIGGER discard_stale_memory_replacements AFTER UPDATE ON memories WHEN OLD.publication_state = 'published'
       BEGIN
           UPDATE memories SET publication_state = 'discarded', pending_target_id = NULL
           WHERE pending_target_id = OLD.id AND publication_state = 'staged';
       END""",
    "CREATE INDEX IF NOT EXISTS messages_conversation ON messages(conversation_id)",
    "CREATE INDEX IF NOT EXISTS messages_turn ON messages(conversation_id, turn_id)",
)


_V3_COLUMNS = (
    "ALTER TABLE model_providers ADD COLUMN protocol TEXT NOT NULL DEFAULT 'openai'",
    "ALTER TABLE conversations ADD COLUMN space_id TEXT NOT NULL DEFAULT 'coding'",
    "ALTER TABLE conversations ADD COLUMN preset_id TEXT NOT NULL DEFAULT ''",
    "UPDATE conversations SET space_id = ''",  # Old conversations have no space assignment.
)


def _apply_v3(conn: sqlite3.Connection) -> None:
    for statement in _V3_COLUMNS:
        conn.execute(statement)
    _, _, remaining = SCHEMA_PATH.read_text(encoding="utf-8").partition("-- BEGIN V3 ADDITIONS")
    _, _, remaining = remaining.partition("\n")
    additions, marker, _ = remaining.partition("-- END V3 ADDITIONS")
    if not additions or not marker:
        raise PrivacySchemaError("缺少 v3 升级定义。")
    # executescript() would implicitly commit, breaking rollback of both schema and data changes.
    statement = ""
    for line in additions.splitlines(keepends=True):
        statement += line
        if sqlite3.complete_statement(statement):
            conn.execute(statement)
            statement = ""
    if statement.strip():
        raise PrivacySchemaError("v3 升级定义不完整。")
    conn.execute("PRAGMA user_version = 3")


def upgrade_database(database: Path, backup: Path) -> None:
    source = Path(database).resolve(strict=True)
    backup = Path(backup).resolve()
    sidecars = ("-wal", "-shm", "-journal")
    reserved = {source, *(source.with_name(source.name + suffix) for suffix in sidecars)}
    if backup in reserved or any(backup.with_name(backup.name + suffix).exists() for suffix in sidecars):
        raise ValueError("请选择独立、未使用的新备份路径。")
    source_uri = source.as_uri()
    with closing(sqlite3.connect(source_uri + "?mode=rw", uri=True)) as writer, writer:
        # 锁住其他写入后从独立读连接做 SQLite 在线备份；能包含已提交的 WAL 内容。
        writer.execute("PRAGMA foreign_keys = ON")
        writer.execute("BEGIN IMMEDIATE")
        original = detect_schema(writer)
        if original not in {"legacy", "legacy_v2"}:
            raise PrivacySchemaError("只支持升级已识别的旧格式库。")
        os.close(os.open(backup, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600))
        with closing(sqlite3.connect(source_uri + "?mode=ro", uri=True)) as reader, closing(
            sqlite3.connect(backup.as_uri() + "?mode=rw", uri=True)
        ) as copy:
            reader.backup(copy)
            # 交付单文件备份，不依赖临时 WAL 文件。
            copy.execute("PRAGMA journal_mode = DELETE")
            if copy.execute("PRAGMA integrity_check").fetchall() != [("ok",)] or detect_schema(copy) != original:
                raise PrivacySchemaError("备份未通过验证，未执行升级。")
        if original == "legacy":
            for statement in _ADDITIONS:
                writer.execute(statement)
        _apply_v3(writer)
        if detect_schema(writer) != "current":
            raise PrivacySchemaError("目标格式验证失败，升级已回滚。")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("database", type=Path)
    parser.add_argument("--backup", type=Path, required=True, help="未使用的新路径；备份含全部聊天和凭据，请妥善保管")
    args = parser.parse_args()
    try:
        upgrade_database(args.database, args.backup)
    except (OSError, ValueError, sqlite3.Error, PrivacySchemaError) as exc:
        parser.exit(1, f"升级未执行或已回滚：{exc}\n")
    print("已验证升级前备份并完成升级。历史会话未分配空间；已有的隐私许可保持不变。")


if __name__ == "__main__":
    main()
