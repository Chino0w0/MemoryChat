from __future__ import annotations

from collections.abc import Iterable, Mapping
import json
import sqlite3
from typing import Any, Literal
import uuid

from contracts import ConversationRecord, MemoryRecord, MemoryUpdateEvent, MessageRecord, MessageRole, ToolCallEvent

from ..connection import SQLiteConnection, utc_now
from ._space_ops import retract_episode_dependents
from .episodes_repo import EpisodesRepo
from .memories_repo import MemoriesRepo

VALID_ROLES = frozenset({"user", "assistant", "tool"})
DeliveryStatus = Literal["complete", "pending", "failed", "cancelled"]
_FINAL_STATES = {"complete", "failed", "cancelled"}
# 只存阶段标志位；固定展示文案不含供应商错误、请求或凭据。
_POSTPROCESS_ERRORS = {"memory": (1, "本轮记忆整理失败。"), "summary": (2, "本轮摘要整理失败。")}


def _serialize_list_items(items: list[Any] | None) -> str:
    if not items:
        return "[]"
    normalized = [item.to_dict() if hasattr(item, "to_dict") else item for item in items]
    return json.dumps(normalized, ensure_ascii=False)


class ConversationsRepo(SQLiteConnection):
    """Conversations and turn transactions, including publication of memory drafts."""

    def create_conversation(
        self,
        title: str = "新对话",
        active_provider_id: str = "",
        active_model: str = "",
        memory_enabled: bool = True,
        active_skills: list[str] | None = None,
        space_id: str = "coding",
        preset_id: str = "",
    ) -> ConversationRecord:
        conv_id = f"conv_{uuid.uuid4().hex[:10]}"
        now = utc_now()
        clean_title = (title or "").strip() or "新对话"
        with self._connect(write=True) as conn:
            if conn.execute("SELECT 1 FROM memory_spaces WHERE id = ?", (space_id,)).fetchone() is None:
                raise ValueError("Unknown conversation space")
            if preset_id and conn.execute("SELECT 1 FROM presets WHERE id = ? AND space_id = ?",
                                          (preset_id, space_id)).fetchone() is None:
                raise ValueError("Preset must belong to the conversation's space")
            conn.execute(
                """
                INSERT INTO conversations (id, title, active_provider_id, active_model, memory_enabled,
                    active_skills_json, created_at, updated_at, space_id, preset_id)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    conv_id,
                    clean_title[:120],
                    active_provider_id,
                    active_model,
                    int(memory_enabled),
                    json.dumps(active_skills or [], ensure_ascii=False),
                    now,
                    now,
                    space_id,
                    preset_id,
                ),
            )
            row = conn.execute("SELECT * FROM conversations WHERE id = ?", (conv_id,)).fetchone()
        return self._row_to_conversation(row)

    def list_conversations(self, space_id: str | None = None) -> list[ConversationRecord]:
        with self._connect() as conn:
            if space_id is None:
                rows = conn.execute("SELECT * FROM conversations ORDER BY updated_at DESC").fetchall()
            elif self._schema_status(conn) == "current":
                rows = conn.execute("SELECT * FROM conversations WHERE space_id = ? ORDER BY updated_at DESC",
                                    (space_id,)).fetchall()
            else:
                # Read-only legacy conversations have no assigned space.
                rows = []
        return [self._row_to_conversation(r) for r in rows]

    def get_conversation(self, conv_id: str) -> ConversationRecord | None:
        with self._connect() as conn:
            row = conn.execute("SELECT * FROM conversations WHERE id = ?", (conv_id,)).fetchone()
        return self._row_to_conversation(row) if row else None

    def update_conversation(self, conv_id: str, **fields: Any) -> ConversationRecord | None:
        updates: list[str] = []
        values: list[Any] = []
        for k, v in fields.items():
            if v is None:
                continue
            if k in {"title", "active_provider_id", "active_model", "preset_id"}:
                updates.append(f"{k} = ?")
                values.append(str(v)[:120] if k == "title" else str(v))
            elif k == "memory_enabled":
                updates.append("memory_enabled = ?")
                values.append(int(bool(v)))
            elif k == "active_skills":
                updates.append("active_skills_json = ?")
                values.append(json.dumps(list(v), ensure_ascii=False))
        if not updates:
            return self.get_conversation(conv_id)
        updates.append("updated_at = ?")
        values.append(utc_now())
        values.append(conv_id)
        with self._connect(write=True) as conn:
            conn.execute(f"UPDATE conversations SET {', '.join(updates)} WHERE id = ?", values)
            row = conn.execute("SELECT * FROM conversations WHERE id = ?", (conv_id,)).fetchone()
        return self._row_to_conversation(row) if row else None

    def set_automatic_title(self, conv_id: str, title: str) -> None:
        # Do not overwrite a custom title (including one set during streaming) or a model route.
        with self._connect(write=True) as conn:
            conn.execute(
                "UPDATE conversations SET title = ? WHERE id = ? AND title = ?",
                (title[:120], conv_id, "新对话"),
            )

    def delete_conversation(self, conv_id: str) -> bool:
        with self._connect(write=True) as conn:
            episodes = conn.execute("SELECT space_id, id FROM episodes WHERE conversation_id = ?", (conv_id,))
            retract_episode_dependents(conn, episodes)
            cur = conn.execute("DELETE FROM conversations WHERE id = ?", (conv_id,))
        return cur.rowcount > 0

    def delete_message(self, conv_id: str, msg_id: str, *, include_following: bool = False) -> list[str]:
        """删除单条消息（或连同其后所有消息），同步撤回关联经历与派生自动笔记。"""
        with self._connect(write=True) as conn:
            target = conn.execute(
                "SELECT rowid, id, turn_id FROM messages WHERE conversation_id = ? AND id = ?",
                (conv_id, msg_id),
            ).fetchone()
            if target is None:
                return []
            if include_following:
                rows = conn.execute(
                    "SELECT id, turn_id FROM messages WHERE conversation_id = ? AND rowid >= ? ORDER BY rowid ASC",
                    (conv_id, target["rowid"]),
                ).fetchall()
            else:
                rows = [target]
            deleted_ids = [str(row["id"]) for row in rows]
            turn_ids = sorted({str(row["turn_id"]) for row in rows if row["turn_id"]})
            id_placeholders = ",".join("?" for _ in deleted_ids)

            if self._schema_status(conn) == "current":
                conditions = [
                    f"user_message_id IN ({id_placeholders})",
                    f"assistant_message_id IN ({id_placeholders})",
                ]
                ep_params: list[Any] = [conv_id, *deleted_ids, *deleted_ids]
                if turn_ids:
                    turn_placeholders = ",".join("?" for _ in turn_ids)
                    conditions.append(f"turn_id IN ({turn_placeholders})")
                    ep_params.extend(turn_ids)
                episodes = conn.execute(
                    f"SELECT space_id, id FROM episodes WHERE conversation_id = ? AND ({' OR '.join(conditions)})",
                    ep_params,
                ).fetchall()
                if episodes:
                    ep_pairs = [(str(row["space_id"]), str(row["id"])) for row in episodes]
                    retract_episode_dependents(conn, ep_pairs)
                    ep_placeholders = ",".join("?" for _ in ep_pairs)
                    conn.execute(
                        f"DELETE FROM episodes WHERE id IN ({ep_placeholders})",
                        [ep_id for _, ep_id in ep_pairs],
                    )

            # 若滚动摘要覆盖范围包含本次被删消息，直接清理该条摘要，避免后续窗口错位。
            conn.execute(
                """DELETE FROM session_summaries
                   WHERE conversation_id = ?
                     AND EXISTS (
                         SELECT 1 FROM messages m
                         WHERE m.id = session_summaries.covered_until_msg_id
                           AND m.conversation_id = session_summaries.conversation_id
                           AND m.rowid >= ?
                     )""",
                (conv_id, target["rowid"]),
            )
            conn.execute(
                f"UPDATE memories SET publication_state = 'discarded' "
                f"WHERE source_message_id IN ({id_placeholders}) AND publication_state = 'staged'",
                deleted_ids,
            )
            conn.execute(
                f"DELETE FROM messages WHERE conversation_id = ? AND id IN ({id_placeholders})",
                [conv_id, *deleted_ids],
            )
            conn.execute("UPDATE conversations SET updated_at = ? WHERE id = ?", (utc_now(), conv_id))
        return deleted_ids

    @staticmethod
    def _row_to_conversation(row: sqlite3.Row) -> ConversationRecord:
        return ConversationRecord(
            id=row["id"],
            title=row["title"],
            active_provider_id=row["active_provider_id"] or "",
            active_model=row["active_model"] or "",
            memory_enabled=bool(row["memory_enabled"]),
            active_skills=json.loads(row["active_skills_json"] or "[]"),
            created_at=row["created_at"],
            updated_at=row["updated_at"],
            space_id=row["space_id"] if "space_id" in row.keys() else "",
            preset_id=row["preset_id"] if "preset_id" in row.keys() else "",
        )

    def add_message(
        self,
        conversation_id: str,
        role: MessageRole | str,
        content: str,
        model_used: str | None = None,
        tool_calls: list[ToolCallEvent | dict[str, Any]] | None = None,
        memory_refs: list[MemoryRecord | dict[str, Any]] | None = None,
        memory_events: list[MemoryUpdateEvent | dict[str, Any]] | None = None,
        memory_allowed: bool | None = None,
        turn_id: str | None = None,
        delivery_status: DeliveryStatus = "complete",
    ) -> MessageRecord:
        if memory_allowed is not None and type(memory_allowed) is not bool:
            raise ValueError("memory_allowed must be True, False, or None")
        if delivery_status not in (*_FINAL_STATES, "pending"):
            raise ValueError(f"Unsupported delivery status: {delivery_status!r}")
        if role not in VALID_ROLES:
            raise ValueError(f"Unsupported message role: {role!r}")
        msg_id = f"msg_{uuid.uuid4().hex[:10]}"
        now = utc_now()
        with self._connect(write=True) as conn:
            conn.execute(
                """
                INSERT INTO messages (id, conversation_id, role, content, model_used, tool_calls_json, memory_refs_json, memory_events_json,
                    memory_allowed, turn_id, delivery_status, created_at)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    msg_id,
                    conversation_id,
                    role,
                    content,
                    model_used,
                    _serialize_list_items(tool_calls),
                    _serialize_list_items(memory_refs),
                    _serialize_list_items(memory_events),
                    memory_allowed,
                    turn_id,
                    delivery_status,
                    now,
                ),
            )
            conn.execute("UPDATE conversations SET updated_at = ? WHERE id = ?", (now, conversation_id))
            row = conn.execute("SELECT * FROM messages WHERE id = ?", (msg_id,)).fetchone()
        return self._row_to_message(row)

    def finish_turn(self, conv_id: str, turn_id: str, delivery_status: DeliveryStatus) -> int:
        if not turn_id or delivery_status not in _FINAL_STATES:
            raise ValueError("A turn ID and terminal delivery status are required")
        with self._connect(write=True) as conn:
            return self._finish_turn_in_tx(conn, conv_id, turn_id, delivery_status)

    @staticmethod
    def _finish_turn_in_tx(conn: sqlite3.Connection, conv_id: str, turn_id: str,
                           delivery_status: DeliveryStatus) -> int:
        cur = conn.execute(
            """UPDATE messages SET delivery_status = ? WHERE conversation_id = ?
               AND turn_id = ? AND delivery_status = 'pending'""", (delivery_status, conv_id, turn_id),
        )
        changed = cur.rowcount
        if changed:
            MemoriesRepo._settle_memory_drafts(conn, conv_id, turn_id, delivery_status)
        return changed

    def commit_completed_turn(self, conv_id: str, turn_id: str, episode: Mapping[str, Any] | None = None) -> int:
        """Complete a pending pair, publish staged memories and optionally register its episode atomically.

        `episode` supplies keyword fields (including title and content) for registration. A repeat completion
        has no side effects and returns zero, as does an unknown turn.
        """
        if not turn_id:
            raise ValueError("A turn ID is required")
        with self._connect(write=True) as conn:
            pair = conn.execute("""SELECT role, delivery_status FROM messages WHERE conversation_id = ?
                                   AND turn_id = ? AND role IN ('user', 'assistant')""", (conv_id, turn_id)).fetchall()
            if not any(r['delivery_status'] == 'pending' for r in pair):
                return 0
            if (len(pair) != 2 or {r['role'] for r in pair} != {'user', 'assistant'}
                    or any(r['delivery_status'] != 'pending' for r in pair)):
                raise ValueError("A pending user and assistant pair is required")
            changed = self._finish_turn_in_tx(conn, conv_id, turn_id, 'complete')
            if episode is not None:
                EpisodesRepo.register_turn_episode_in_tx(conn, conv_id, turn_id, **episode)
            return changed

    def get_messages_by_ids(self, message_ids: Iterable[str]) -> dict[str, MessageRecord]:
        """Fetch distinct IDs in a read snapshot; missing IDs are omitted."""
        ids = list(dict.fromkeys(message_ids))
        if not ids:
            return {}
        with self._connect() as conn:
            rows = []
            for start in range(0, len(ids), 400):
                batch = ids[start:start + 400]
                placeholders = ','.join('?' for _ in batch)
                rows.extend(conn.execute(f"SELECT * FROM messages WHERE id IN ({placeholders})", batch))
            found = {msg.id: msg for msg in self._display_messages(conn, rows)}
            return {msg_id: found[msg_id] for msg_id in ids if msg_id in found}

    def get_message(self, msg_id: str) -> MessageRecord | None:
        with self._connect() as conn:
            row = conn.execute("SELECT * FROM messages WHERE id = ?", (msg_id,)).fetchone()
            return self._display_messages(conn, [row])[0] if row else None

    def record_postprocess_error(self, assistant_id: str, stage: str) -> str | None:
        """为助手回复记录固定阶段的失败；无对应助手消息时不写入。"""
        if stage not in _POSTPROCESS_ERRORS:
            raise ValueError("Unknown postprocessing stage")
        bit, hint = _POSTPROCESS_ERRORS[stage]
        with self._connect(write=True) as conn:
            row = conn.execute(
                "SELECT postprocess_error_flags FROM messages WHERE id = ? AND role = 'assistant'", (assistant_id,),
            ).fetchone()
            if row is None:
                return None
            if not row[0] & bit:
                conn.execute(
                    "UPDATE messages SET postprocess_error_flags = postprocess_error_flags | ? WHERE id = ?",
                    (bit, assistant_id),
                )
        return hint

    def update_message_events(
        self,
        msg_id: str,
        memory_events: list[MemoryUpdateEvent | dict[str, Any]],
    ) -> None:
        with self._connect(write=True) as conn:
            conn.execute(
                "UPDATE messages SET memory_events_json = ? WHERE id = ?",
                (_serialize_list_items(memory_events), msg_id),
            )

    def list_messages(self, conversation_id: str) -> list[MessageRecord]:
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT * FROM messages WHERE conversation_id = ? ORDER BY created_at ASC, rowid ASC",
                (conversation_id,),
            ).fetchall()
            return self._display_messages(conn, rows)

    def _display_messages(self, conn: sqlite3.Connection, rows: list[sqlite3.Row]) -> list[MessageRecord]:
        messages = [self._row_to_message(row) for row in rows]
        by_id: dict[str, list[dict[str, Any]]] = {}
        for message in messages:
            for event in message.memory_events:
                memory = event.get("memory") if isinstance(event, dict) else None
                if isinstance(memory, dict) and isinstance(memory.get("id"), str):
                    by_id.setdefault(memory["id"], []).append(event)
        if by_id and self._schema_status(conn) in {"current", "legacy_v2"}:
            # 回执在读取时联结持久撤销状态，避免重写聊天，也涵盖晚于撤销才落盘的回执。
            ids = list(by_id)
            unpublished: set[str] = set()
            for start in range(0, len(ids), 400):
                batch = ids[start:start + 400]
                placeholders = ",".join("?" for _ in batch)
                for card in conn.execute(
                    f"SELECT id, change_undone, publication_state, status FROM memories WHERE id IN ({placeholders})", batch,
                ):
                    if card["publication_state"] != "published":
                        unpublished.add(card["id"])
                        continue
                    for event in by_id[card["id"]]:
                        if card["change_undone"]:
                            event["undone"] = True
                        if event["memory"].get("status") == "archived":
                            event["memory"]["status"] = card["status"]
            if unpublished:
                # 工具可能先记录候选回执再断线，不能在刷新时把它显示为已经保存。
                hidden = {id(event) for mem_id in unpublished for event in by_id[mem_id]}
                for message in messages:
                    message.memory_events = [event for event in message.memory_events if id(event) not in hidden]
        return messages

    def history_for_turn(self, conv_id: str, memory_enabled: bool, limit: int = 10) -> list[MessageRecord]:
        if type(memory_enabled) is not bool or type(limit) is not int or limit < 0:
            raise ValueError("Expected a boolean memory mode and nonnegative history limit")
        # 无痕段以最近一次非无痕消息为界。即使边界消息失败或许可未知也不能跨过。
        boundary = "" if memory_enabled else """
            AND rowid > COALESCE((SELECT MAX(rowid) FROM messages
                                  WHERE conversation_id = :cid AND memory_allowed IS NOT 0), 0)
        """
        with self._connect() as conn:
            if self._schema_status(conn) != "current":
                return []
            rows = conn.execute(
                f"""SELECT * FROM messages WHERE conversation_id = :cid AND delivery_status = 'complete'
                    AND role IN ('user', 'assistant') AND memory_allowed = :allowed {boundary} ORDER BY rowid DESC LIMIT :count""",
                {"cid": conv_id, "allowed": memory_enabled, "count": limit},
            ).fetchall()
        return [self._row_to_message(row) for row in reversed(rows)]

    def next_summary_batch(self, conv_id: str, cursor_id: str | None, recent_window: int,
                           batch_size: int) -> list[MessageRecord]:
        """数据库内按游标取一批；长会话不必为每次回复读出数千条聊天记录。"""
        if recent_window < 1 or batch_size < 1:
            raise ValueError('摘要窗口与批次必须为正数')
        permitted = "conversation_id = :cid AND memory_allowed = 1 AND delivery_status = 'complete' AND role IN ('user','assistant')"
        with self._connect() as conn:
            if self._schema_status(conn) != 'current':
                return []
            # 不认识的游标不能当作第一条，否则可能重复整理历史。
            rows = conn.execute(f"""
                SELECT * FROM messages WHERE {permitted}
                  AND rowid > CASE WHEN :cursor IS NULL THEN 0 ELSE
                    (SELECT rowid FROM messages WHERE id = :cursor AND {permitted}) END
                  AND rowid < (SELECT rowid FROM messages WHERE {permitted}
                               ORDER BY rowid DESC LIMIT 1 OFFSET :recent_offset)
                ORDER BY rowid LIMIT :batch
            """, {'cid': conv_id, 'cursor': cursor_id, 'recent_offset': recent_window - 1, 'batch': batch_size}).fetchall()
        return [self._row_to_message(row) for row in rows] if len(rows) == batch_size else []

    def list_summary_messages(self, conv_id: str) -> list[MessageRecord]:
        with self._connect() as conn:
            if self._schema_status(conn) != "current":
                return []
            rows = conn.execute(
                """SELECT * FROM messages WHERE conversation_id = ? AND memory_allowed = 1
                   AND role IN ('user', 'assistant') AND delivery_status = 'complete' ORDER BY rowid""", (conv_id,),
            ).fetchall()
        return [self._row_to_message(row) for row in rows]

    @staticmethod
    def _row_to_message(row: sqlite3.Row) -> MessageRecord:
        role_val: MessageRole = row["role"]
        consent = row["memory_allowed"] if "memory_allowed" in row.keys() else None
        flags = row["postprocess_error_flags"] if "postprocess_error_flags" in row.keys() else 0
        errors = ({stage: hint for stage, (bit, hint) in _POSTPROCESS_ERRORS.items() if flags & bit}
                  if role_val == "assistant" and isinstance(flags, int) and 0 <= flags <= 3 else {})
        return MessageRecord(
            postprocess_errors=errors,
            id=row["id"],
            conversation_id=row["conversation_id"],
            role=role_val,
            memory_allowed=consent == 1 if consent in (0, 1) else None,
            turn_id=row["turn_id"] if "turn_id" in row.keys() else None,
            delivery_status=row["delivery_status"] if "delivery_status" in row.keys() else "complete",
            content=row["content"],
            model_used=row["model_used"],
            tool_calls=json.loads(row["tool_calls_json"] or "[]"),
            memory_refs=json.loads(row["memory_refs_json"] or "[]"),
            memory_events=json.loads(row["memory_events_json"] or "[]"),
            created_at=row["created_at"],
        )
