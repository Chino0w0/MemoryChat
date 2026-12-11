from __future__ import annotations

import json
import sqlite3
from typing import Any
import uuid

from contracts import MemoryLayer, MemoryRecord, MemoryStatus, SessionSummaryRecord

from ..connection import SQLiteConnection, utc_now

VALID_LAYERS = frozenset({"profile", "episodic"})
_UNSET = object()

# 旧卡片即使 source_message_id 已清空也不会被误认为手工新建。
_INJECTABLE = """publication_state = 'published' AND status = 'active' AND is_enabled = 1 AND (
    recall_origin = 'manual' OR (recall_origin = 'message' AND EXISTS (
        SELECT 1 FROM messages AS src WHERE src.id = memories.source_message_id
        AND src.role = 'user' AND src.memory_allowed = 1 AND src.delivery_status = 'complete')))"""


class MemoriesRepo(SQLiteConnection):
    """Layered personal memories and session summaries."""

    @classmethod
    def _settle_memory_drafts(cls, conn: sqlite3.Connection, conv_id: str, turn_id: str, state: str) -> None:
        drafts = conn.execute(
            """SELECT m.id, m.pending_target_id, s.memory_allowed, s.role, s.delivery_status
               FROM memories m JOIN messages s ON s.id = m.source_message_id
               WHERE m.publication_state = 'staged' AND s.conversation_id = ? AND s.turn_id = ?
               ORDER BY m.rowid""", (conv_id, turn_id),
        ).fetchall()
        now = utc_now()
        for draft in drafts:
            target = draft["pending_target_id"]
            publish = (state == "complete" and draft["delivery_status"] == "complete"
                       and draft["role"] == "user" and draft["memory_allowed"] == 1)
            if publish and target is not None:
                publish = conn.execute(
                    f"SELECT 1 FROM memories WHERE id = ? AND {_INJECTABLE}", (target,),
                ).fetchone() is not None
            # 同一事务中前一个候选可能已使后续候选失效，逐行再检查 staged。
            updated = conn.execute(
                """UPDATE memories SET publication_state = ?, status = ?, pending_target_id = NULL, updated_at = ?
                   WHERE id = ? AND publication_state = 'staged'""",
                ("published" if publish else "discarded", "active" if publish else "archived", now, draft["id"]),
            )
            if publish and updated.rowcount and target is not None:
                cls._archive_replaced(conn, target, draft["id"], now)

    def add_memory(
        self,
        layer: MemoryLayer | str,
        content: str,
        category: str = "general",
        source_message_id: str | None = None,
        source_quote: str | None = None,
        confidence: float = 1.0,
        embedding_blob: bytes | None = None,
        is_pinned: bool = False,
        is_enabled: bool = True,
    ) -> MemoryRecord:
        with self._connect(write=True) as conn:
            return self._insert_memory(conn, layer, content, category, source_message_id, source_quote,
                                       confidence, embedding_blob, is_pinned, is_enabled)

    def replace_memory(self, target_id: str, **new_memory_fields: Any) -> MemoryRecord | None:
        with self._connect(write=True) as conn:
            # 写锁保证并发竞争者最多只有一个能看到旧条目仍启用且尚未被替代。
            target = conn.execute(
                f"SELECT 1 FROM memories WHERE id = ? AND {_INJECTABLE}", (target_id,),
            ).fetchone()
            if not target:
                return None
            replacement = self._insert_memory(conn, pending_target_id=target_id, **new_memory_fields)
            if replacement.status == "active":
                self._archive_replaced(conn, target_id, replacement.id, utc_now())
            return replacement

    @staticmethod
    def _archive_replaced(conn: sqlite3.Connection, target_id: str, replacement_id: str, now: str) -> None:
        archived = conn.execute(
            f"UPDATE memories SET status = 'archived', replaced_by_id = ?, updated_at = ? WHERE id = ? AND {_INJECTABLE}",
            (replacement_id, now, target_id),
        )
        if archived.rowcount != 1:
            raise sqlite3.IntegrityError("Memory replacement could not archive the original")

    def _insert_memory(
        self,
        conn: sqlite3.Connection,
        layer: MemoryLayer | str,
        content: str,
        category: str = "general",
        source_message_id: str | None = None,
        source_quote: str | None = None,
        confidence: float = 1.0,
        embedding_blob: bytes | None = None,
        is_pinned: bool = False,
        is_enabled: bool = True,
        *,
        pending_target_id: str | None = None,
    ) -> MemoryRecord:
        if layer not in VALID_LAYERS:
            raise ValueError(f"Unsupported memory layer: {layer!r}")
        origin = "manual" if source_message_id is None else "message"
        staged = False
        if origin == "message":
            source = conn.execute(
                """SELECT delivery_status, turn_id FROM messages WHERE id = ? AND role = 'user'
                   AND memory_allowed = 1 AND delivery_status IN ('pending', 'complete')""", (source_message_id,),
            ).fetchone()
            if not source:
                raise ValueError("Memory creation requires a permitted source message")
            staged = source["delivery_status"] == "pending"
            if staged and not source["turn_id"]:
                raise ValueError("Pending memory creation requires a turn ID")
        mem_id = f"mem_{uuid.uuid4().hex[:10]}"
        now = utc_now()
        conn.execute(
            """
            INSERT INTO memories (
                id, layer, category, content, source_message_id, source_quote,
                confidence, embedding_blob, is_pinned, is_enabled, status, created_at, updated_at, recall_origin,
                publication_state, pending_target_id
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                mem_id,
                layer,
                (category or "general").strip()[:40] or "general",
                content.strip(),
                source_message_id,
                source_quote,
                float(confidence),
                embedding_blob,
                int(is_pinned),
                int(is_enabled),
                "archived" if staged else "active",
                now,
                now,
                origin,
                "staged" if staged else "published",
                pending_target_id if staged else None,
            ),
        )
        row = conn.execute("SELECT * FROM memories WHERE id = ?", (mem_id,)).fetchone()
        return self._row_to_memory(row, include_blob=False)

    def get_memory(self, mem_id: str, include_blob: bool = False) -> MemoryRecord | None:
        with self._connect() as conn:
            row = conn.execute("SELECT * FROM memories WHERE id = ?", (mem_id,)).fetchone()
        return self._row_to_memory(row, include_blob=include_blob) if row else None

    def get_published_memory(self, mem_id: str) -> MemoryRecord | None:
        """仅供确认写入回执；是否允许模型召回须另走 get_injectable_memory。"""
        with self._connect() as conn:
            if self._schema_status(conn) != "current":
                return None
            row = conn.execute(
                "SELECT * FROM memories WHERE id = ? AND publication_state = 'published'", (mem_id,),
            ).fetchone()
        return self._row_to_memory(row) if row else None

    def list_memories(
        self,
        layer: str | None = None,
        active_only: bool = True,
        include_blob: bool = False,
    ) -> list[MemoryRecord]:
        clauses: list[str] = []
        params: list[Any] = []
        if active_only:
            clauses.append("status = 'active'")
        if layer:
            clauses.append("layer = ?")
            params.append(layer)
        with self._connect() as conn:
            if not active_only and self._schema_status(conn) in {"current", "legacy_v2"}:
                # 候选从未发布过，不能被当作已经使用过的归档记忆。
                clauses.append("publication_state = 'published'")
            where_sql = f"WHERE {' AND '.join(clauses)}" if clauses else ""
            rows = conn.execute(
                f"SELECT * FROM memories {where_sql} ORDER BY is_pinned DESC, updated_at DESC",
                params,
            ).fetchall()
        return [self._row_to_memory(r, include_blob=include_blob) for r in rows]

    def get_injectable_memory(self, mem_id: str, include_blob: bool = False) -> MemoryRecord | None:
        with self._connect() as conn:
            if self._schema_status(conn) != "current":
                return None
            row = conn.execute(f"SELECT * FROM memories WHERE id = ? AND {_INJECTABLE}", (mem_id,)).fetchone()
        return self._row_to_memory(row, include_blob) if row else None

    def list_injectable_memories(self, include_blob: bool = True) -> list[MemoryRecord]:
        with self._connect() as conn:
            if self._schema_status(conn) != "current":
                return []
            rows = conn.execute(
                f"SELECT * FROM memories WHERE {_INJECTABLE} ORDER BY is_pinned DESC, updated_at DESC"
            ).fetchall()
        return [self._row_to_memory(r, include_blob=include_blob) for r in rows]

    def update_memory(self, mem_id: str, **fields: Any) -> MemoryRecord | None:
        allowed = {"layer", "category", "content", "is_pinned", "is_enabled", "embedding_blob"}
        updates: list[str] = []
        values: list[Any] = []
        for k, v in fields.items():
            if k in allowed and v is not None:
                if k == "layer" and v not in VALID_LAYERS:
                    raise ValueError(f"Unsupported memory layer: {v!r}")
                updates.append(f"{k} = ?")
                values.append(int(bool(v)) if k in {"is_pinned", "is_enabled"} else v)
        if fields.get("is_enabled") is True:
            # 只有显式启用才审核旧卡；仅编辑内容或标签不能使旧来源可信。
            updates.append("recall_origin = CASE WHEN recall_origin = 'unreviewed' THEN 'manual' ELSE recall_origin END")
        if not updates:
            return self.get_memory(mem_id)
        updates.append("updated_at = ?")
        values.append(utc_now())
        values.append(mem_id)
        with self._connect(write=True) as conn:
            updated = conn.execute(f"UPDATE memories SET {', '.join(updates)} WHERE id = ? AND publication_state = 'published'", values)
            if not updated.rowcount:
                return None
            row = conn.execute("SELECT * FROM memories WHERE id = ?", (mem_id,)).fetchone()
        return self._row_to_memory(row, include_blob=False) if row else None

    def archive_memory(self, mem_id: str, replaced_by_id: str | None = None) -> MemoryRecord | None:
        with self._connect(write=True) as conn:
            conn.execute(
                """UPDATE memories SET status = 'archived', replaced_by_id = ?, updated_at = ?, pending_target_id = NULL,
                   publication_state = CASE WHEN publication_state = 'staged' THEN 'discarded' ELSE publication_state END
                   WHERE id = ?""", (replaced_by_id, utc_now(), mem_id),
            )
            row = conn.execute("SELECT * FROM memories WHERE id = ?", (mem_id,)).fetchone()
        return self._row_to_memory(row) if row else None

    def undo_memory_change(self, mem_id: str) -> MemoryRecord | None:
        now = utc_now()
        with self._connect(write=True) as conn:
            # 遇到不唯一的旧替代链宁可拒绝，也不猜测前驱、同时复活多个版本。
            parents = conn.execute(
                "SELECT id FROM memories WHERE status = 'archived' AND replaced_by_id = ? LIMIT 2", (mem_id,),
            ).fetchall()
            if len(parents) > 1:
                return None
            # 过期回执不能复活已经被替换/遗忘的版本；删除与撤销是两个不同操作。
            cur = conn.execute(
                """UPDATE memories SET status = 'archived', change_undone = 1, updated_at = ?
                   WHERE id = ? AND status = 'active' AND publication_state = 'published'
                   AND replaced_by_id IS NULL""", (now, mem_id),
            )
            if not cur.rowcount:
                return None
            conn.execute(
                """UPDATE memories SET status = 'active', replaced_by_id = NULL, updated_at = ?
                   WHERE status = 'archived' AND replaced_by_id = ?""", (now, mem_id),
            )
            row = conn.execute("SELECT * FROM memories WHERE id = ?", (mem_id,)).fetchone()
        return self._row_to_memory(row)

    @staticmethod
    def _row_to_memory(row: sqlite3.Row, include_blob: bool = False) -> MemoryRecord:
        layer_val: MemoryLayer = "profile" if row["layer"] == "profile" else "episodic"
        status_val: MemoryStatus = "archived" if row["status"] == "archived" else "active"
        return MemoryRecord(
            id=row["id"],
            layer=layer_val,
            category=row["category"],
            content=row["content"],
            source_message_id=row["source_message_id"],
            source_quote=row["source_quote"],
            recall_origin=row["recall_origin"] if "recall_origin" in row.keys() else "unreviewed",
            confidence=round(float(row["confidence"]), 3),
            is_pinned=bool(row["is_pinned"]),
            is_enabled=bool(row["is_enabled"]),
            status=status_val,
            replaced_by_id=row["replaced_by_id"],
            created_at=row["created_at"],
            updated_at=row["updated_at"],
            embedding_blob=row["embedding_blob"] if include_blob else None,
        )

    # ---- Session Summaries ----
    def upsert_summary(
        self,
        conversation_id: str,
        summary_text: str,
        key_topics: list[str] | None = None,
        covered_until_msg_id: str | None = None,
        embedding_blob: bytes | None = None,
        trusted: bool = False,
        *,
        expected_covered_until: str | None | object = _UNSET,
    ) -> SessionSummaryRecord | None:
        if type(trusted) is not bool:
            raise ValueError("trusted must be a boolean")
        now = utc_now()
        with self._connect(write=True) as conn:
            prev = conn.execute(
                "SELECT id, covered_until_msg_id FROM session_summaries WHERE conversation_id = ?",
                (conversation_id,),
            ).fetchone()
            if (expected_covered_until is not _UNSET
                    and (prev["covered_until_msg_id"] if prev else None) != expected_covered_until):
                return None
            sum_id = prev["id"] if prev else f"sum_{uuid.uuid4().hex[:10]}"
            conn.execute(
                """
                INSERT INTO session_summaries (id, conversation_id, summary_text, key_topics_json, covered_until_msg_id, embedding_blob, updated_at, trusted)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(conversation_id) DO UPDATE SET
                    summary_text = excluded.summary_text,
                    key_topics_json = excluded.key_topics_json,
                    covered_until_msg_id = excluded.covered_until_msg_id,
                    embedding_blob = excluded.embedding_blob,
                    updated_at = excluded.updated_at,
                    trusted = excluded.trusted
                """,
                (
                    sum_id,
                    conversation_id,
                    summary_text,
                    json.dumps(key_topics or [], ensure_ascii=False),
                    covered_until_msg_id,
                    embedding_blob,
                    now,
                    trusted,
                ),
            )
            row = conn.execute(
                "SELECT * FROM session_summaries WHERE conversation_id = ?",
                (conversation_id,),
            ).fetchone()
        return self._row_to_summary(row)

    def get_summary(self, conversation_id: str, include_blob: bool = False) -> SessionSummaryRecord | None:
        with self._connect() as conn:
            row = conn.execute(
                "SELECT * FROM session_summaries WHERE conversation_id = ?",
                (conversation_id,),
            ).fetchone()
        return self._row_to_summary(row, include_blob=include_blob) if row else None

    def list_summaries(self, include_blob: bool = False) -> list[SessionSummaryRecord]:
        with self._connect() as conn:
            rows = conn.execute("SELECT * FROM session_summaries ORDER BY updated_at DESC").fetchall()
        return [self._row_to_summary(r, include_blob=include_blob) for r in rows]

    def list_trusted_summaries(self, include_blob: bool = False) -> list[SessionSummaryRecord]:
        with self._connect() as conn:
            if self._schema_status(conn) != "current":
                return []
            rows = conn.execute("SELECT * FROM session_summaries WHERE trusted = 1 ORDER BY updated_at DESC").fetchall()
        return [self._row_to_summary(row, include_blob) for row in rows]

    def get_trusted_summary(self, conv_id: str, include_blob: bool = False) -> SessionSummaryRecord | None:
        with self._connect() as conn:
            if self._schema_status(conn) != "current":
                return None
            row = conn.execute(
                "SELECT * FROM session_summaries WHERE conversation_id = ? AND trusted = 1", (conv_id,),
            ).fetchone()
        return self._row_to_summary(row, include_blob) if row else None

    @staticmethod
    def _row_to_summary(row: sqlite3.Row, include_blob: bool = False) -> SessionSummaryRecord:
        return SessionSummaryRecord(
            id=row["id"],
            conversation_id=row["conversation_id"],
            summary_text=row["summary_text"],
            trusted="trusted" in row.keys() and row["trusted"] == 1,
            key_topics=json.loads(row["key_topics_json"] or "[]"),
            covered_until_msg_id=row["covered_until_msg_id"],
            updated_at=row["updated_at"],
            embedding_blob=row["embedding_blob"] if include_blob else None,
        )
