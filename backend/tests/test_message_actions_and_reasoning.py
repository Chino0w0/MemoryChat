from __future__ import annotations

import base64
from datetime import datetime, timedelta, timezone
import json
from pathlib import Path
import sqlite3
from typing import Any

from fastapi.testclient import TestClient
import httpx

from db.attachments_store import AttachmentStore
from db.repository import Repository
from main import create_app

PNG = b"\x89PNG\r\n\x1a\nfixture"


def _parse_sse(raw_text: str) -> list[tuple[str, dict[str, Any]]]:
    events: list[tuple[str, dict[str, Any]]] = []
    for block in raw_text.strip().split("\n\n"):
        lines = [line for line in block.splitlines() if line.strip()]
        event_name = "message"
        data_lines: list[str] = []
        for line in lines:
            if line.startswith("event:"):
                event_name = line.split(":", 1)[1].strip()
            elif line.startswith("data:"):
                data_lines.append(line.split(":", 1)[1].strip())
        if data_lines:
            events.append((event_name, json.loads("\n".join(data_lines))))
    return events


def _upload_png(client: TestClient, conv_id: str, filename: str = "shot.png") -> str:
    res = client.post(
        "/api/attachments",
        json={
            "filename": filename,
            "data_base64": base64.b64encode(PNG).decode("ascii"),
            "conversation_id": conv_id,
        },
    )
    assert res.status_code == 200, res.text
    return res.json()["id"]


def test_delete_single_message_retracts_episode_autonote_and_deletes_attachment(tmp_path: Path):
    db_path = tmp_path / "single.db"
    app = create_app(db_path=db_path, use_bge_if_cached=False)
    repo = Repository(db_path)
    store = AttachmentStore(db_path.parent / "attachments")

    with TestClient(app) as client:
        conv = repo.create_conversation(title="单条删除测试")
        u1 = repo.add_message(conv.id, "user", "我喜欢深色模式", memory_allowed=True, turn_id="turn_1")
        a1 = repo.add_message(conv.id, "assistant", "记下了", memory_allowed=True, turn_id="turn_1")
        u2 = repo.add_message(conv.id, "user", "顺便问下天气", memory_allowed=True, turn_id="turn_2")

        att_id = _upload_png(client, conv.id, "target.png")
        store.bind_to_message([att_id], conversation_id=conv.id, message_id=u1.id)
        att_file = store.root_dir / store.get(att_id).rel_path
        assert att_file.exists()

        ep = repo.create_episode(
            conv.id,
            "turn_1",
            "界面偏好",
            "用户喜欢深色模式",
            user_message_id=u1.id,
            assistant_message_id=a1.id,
        )
        auto_note = repo.add_note_section(
            conv.space_id,
            "偏好深色主题",
            heading="界面习惯",
            origin="auto",
            source_episode_id=ep.id,
        )
        manual_note = repo.add_note_section(conv.space_id, "手动保留的记录", heading="手动")

        res = client.delete(f"/api/conversations/{conv.id}/messages/{u1.id}")
        assert res.status_code == 200, res.text
        assert res.json() == {"deleted_ids": [u1.id], "preserved_attachment_ids": []}

        remaining_ids = [m.id for m in repo.list_messages(conv.id)]
        assert remaining_ids == [a1.id, u2.id]
        assert repo.get_episode(ep.id) is None
        assert repo.get_note_section(auto_note.id).status == "retracted"
        assert repo.get_note_section(manual_note.id).status == "active"
        assert store.get(att_id) is None
        assert not att_file.exists()


def test_truncate_keeps_old_target_attachments_for_resend_and_clears_stale_summary(tmp_path: Path):
    seen_bodies: list[dict[str, Any]] = []

    def upstream(request: httpx.Request) -> httpx.Response:
        seen_bodies.append(json.loads(request.content.decode("utf-8")))
        sse = 'data: {"choices":[{"delta":{"content":"重发成功"}}]}\n\ndata: [DONE]\n\n'
        return httpx.Response(200, headers={"content-type": "text/event-stream"}, text=sse)

    db_path = tmp_path / "truncate.db"
    app = create_app(db_path=db_path, use_bge_if_cached=False, llm_transport=httpx.MockTransport(upstream))
    repo = Repository(db_path)
    store = AttachmentStore(db_path.parent / "attachments")

    with TestClient(app) as client:
        client.post(
            "/api/providers",
            json={
                "id": "p1",
                "name": "P1",
                "base_url": "https://mock.example/v1",
                "models": ["m1"],
                "api_key": "sk-mock-123456",
                "api_key_action": "replace",
            },
        )
        conv = repo.create_conversation(title="截断重发测试", active_provider_id="p1", active_model="m1")
        u1 = repo.add_message(conv.id, "user", "第一问", memory_allowed=True, turn_id="t1")
        a1 = repo.add_message(conv.id, "assistant", "第一答", memory_allowed=True, turn_id="t1")
        u2 = repo.add_message(conv.id, "user", "第二问带图", memory_allowed=True, turn_id="t2")
        a2 = repo.add_message(conv.id, "assistant", "第二答", memory_allowed=True, turn_id="t2")
        u3 = repo.add_message(conv.id, "user", "第三问带图", memory_allowed=True, turn_id="t3")

        att_u2 = _upload_png(client, conv.id, "keep.png")
        att_u3 = _upload_png(client, conv.id, "drop.png")
        store.bind_to_message([att_u2], conversation_id=conv.id, message_id=u2.id)
        store.bind_to_message([att_u3], conversation_id=conv.id, message_id=u3.id)

        # 把 u2 附件的 created_at 回拨到 3 小时前，验证解绑后不会立刻被孤儿清理误删。
        old_ts = (datetime.now(timezone.utc) - timedelta(hours=3)).isoformat()
        with sqlite3.connect(store.db_path) as conn:
            conn.execute("UPDATE attachments SET created_at = ? WHERE id = ?", (old_ts, att_u2))
            conn.commit()

        # 覆盖到 a1 的摘要早于 u2，应保留。
        repo.upsert_summary(conv.id, "前两句摘要", covered_until_msg_id=a1.id)

        res = client.delete(
            f"/api/conversations/{conv.id}/messages/{u2.id}",
            params={"include_following": "true", "keep_attachments": "true"},
        )
        assert res.status_code == 200, res.text
        assert res.json() == {"deleted_ids": [u2.id, a2.id, u3.id], "preserved_attachment_ids": [att_u2]}
        assert [m.id for m in repo.list_messages(conv.id)] == [u1.id, a1.id]
        assert store.get(att_u3) is None
        assert store.cleanup_orphans(max_age_seconds=3600) == 0
        kept = store.get(att_u2)
        assert kept is not None and kept.message_id == "" and kept.conversation_id == conv.id
        assert repo.get_summary(conv.id) is not None

        # 直接复用解绑后的 att_u2 发起 /api/chat/stream 重发。
        stream_res = client.post(
            "/api/chat/stream",
            json={
                "conversation_id": conv.id,
                "content": "第二问修改后",
                "provider_id": "p1",
                "model": "m1",
                "memory_enabled": False,
                "attachment_ids": [att_u2],
                "top_k": 5,
                "threshold": 0.4,
            },
        )
        events = _parse_sse(stream_res.text)
        done_payload = dict(events)["done"]
        rebound = store.get(att_u2)
        assert rebound is not None and rebound.message_id == done_payload["source_message_id"]
        assert any(
            isinstance(part, dict) and part.get("type") == "image_url"
            for msg in seen_bodies[-1]["messages"]
            if isinstance(msg.get("content"), list)
            for part in msg["content"]
        )

        # 若摘要覆盖范围包含被删消息，则截断时同步清理过期摘要。
        repo.upsert_summary(conv.id, "覆盖到新轮次的摘要", covered_until_msg_id=done_payload["message_id"])
        res2 = client.delete(
            f"/api/conversations/{conv.id}/messages/{u1.id}",
            params={"include_following": "true"},
        )
        assert res2.status_code == 200
        assert repo.get_summary(conv.id) is None


def test_delete_message_404_and_cross_conversation_isolation(tmp_path: Path):
    db_path = tmp_path / "iso.db"
    app = create_app(db_path=db_path, use_bge_if_cached=False)
    repo = Repository(db_path)

    with TestClient(app) as client:
        c1 = repo.create_conversation(title="C1")
        c2 = repo.create_conversation(title="C2")
        m1 = repo.add_message(c1.id, "user", "属于 C1")

        assert client.delete(f"/api/conversations/missing/messages/{m1.id}").status_code == 404
        assert client.delete(f"/api/conversations/{c1.id}/messages/missing").status_code == 404
        assert client.delete(f"/api/conversations/{c2.id}/messages/{m1.id}").status_code == 404
        assert [m.id for m in repo.list_messages(c1.id)] == [m1.id]


def test_chat_stream_emits_reasoning_delta_and_flushes_key_prefix_tail(tmp_path: Path):
    secret_key = "sk-super-secret-reasoning-9999"

    def upstream(_request: httpx.Request) -> httpx.Response:
        # 故意以密钥前缀 "sk" 结尾，验证正文到来前 reasoning_guard.finish() 会正确刷出尾部字符。
        chunks = [
            {"choices": [{"delta": {"reasoning_content": "先拆解步骤，"}}]},
            {"choices": [{"delta": {"reasoning_content": "检查关键词 sk"}}]},
            {"choices": [{"delta": {"content": "最终答案是 42。"}}]},
        ]
        body = "".join(f"data: {json.dumps(c, ensure_ascii=False)}\n\n" for c in chunks) + "data: [DONE]\n\n"
        return httpx.Response(200, headers={"content-type": "text/event-stream"}, text=body)

    db_path = tmp_path / "reasoning.db"
    app = create_app(db_path=db_path, use_bge_if_cached=False, llm_transport=httpx.MockTransport(upstream))
    repo = Repository(db_path)

    with TestClient(app) as client:
        client.post(
            "/api/providers",
            json={
                "id": "r1",
                "name": "DeepSeek",
                "base_url": "https://mock.example/v1",
                "models": ["deepseek-reasoner"],
                "api_key": secret_key,
                "api_key_action": "replace",
            },
        )
        conv = repo.create_conversation(title="推理流测试", active_provider_id="r1", active_model="deepseek-reasoner")
        res = client.post(
            "/api/chat/stream",
            json={
                "conversation_id": conv.id,
                "content": "生命的意义是什么",
                "provider_id": "r1",
                "model": "deepseek-reasoner",
                "memory_enabled": False,
                "top_k": 5,
                "threshold": 0.4,
            },
        )
        assert res.status_code == 200, res.text
        events = _parse_sse(res.text)
        kinds = [kind for kind, _ in events]
        assert "reasoning_delta" in kinds
        assert "text_delta" in kinds
        assert "done" in kinds
        assert max(i for i, k in enumerate(kinds) if k == "reasoning_delta") < kinds.index("text_delta")
        reasoning_text = "".join(data["delta"] for kind, data in events if kind == "reasoning_delta")
        assert reasoning_text == "先拆解步骤，检查关键词 sk"
        visible_text = "".join(data["delta"] for kind, data in events if kind == "text_delta")
        assert visible_text == "最终答案是 42。"


def test_chat_stream_aborts_when_reasoning_echoes_api_key(tmp_path: Path):
    secret_key = "sk-super-secret-reasoning-9999"

    def upstream(_request: httpx.Request) -> httpx.Response:
        chunks = [
            {"choices": [{"delta": {"reasoning_content": "先拆解步骤，"}}]},
            {"choices": [{"delta": {"reasoning_content": f"泄露 {secret_key}"}}]},
        ]
        body = "".join(f"data: {json.dumps(c, ensure_ascii=False)}\n\n" for c in chunks) + "data: [DONE]\n\n"
        return httpx.Response(200, headers={"content-type": "text/event-stream"}, text=body)

    db_path = tmp_path / "reasoning_leak.db"
    app = create_app(db_path=db_path, use_bge_if_cached=False, llm_transport=httpx.MockTransport(upstream))
    repo = Repository(db_path)

    with TestClient(app) as client:
        client.post(
            "/api/providers",
            json={
                "id": "r1",
                "name": "DeepSeek",
                "base_url": "https://mock.example/v1",
                "models": ["deepseek-reasoner"],
                "api_key": secret_key,
                "api_key_action": "replace",
            },
        )
        conv = repo.create_conversation(title="密钥拦截测试", active_provider_id="r1", active_model="deepseek-reasoner")
        res = client.post(
            "/api/chat/stream",
            json={
                "conversation_id": conv.id,
                "content": "测试",
                "provider_id": "r1",
                "model": "deepseek-reasoner",
                "memory_enabled": False,
                "top_k": 5,
                "threshold": 0.4,
            },
        )
        assert secret_key not in res.text
        events = _parse_sse(res.text)
        assert any(kind == "error" for kind, _ in events)
        assert not any(kind == "done" for kind, _ in events)
