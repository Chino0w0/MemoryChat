from __future__ import annotations

import json

import httpx
from fastapi.testclient import TestClient

from main import create_app


CODING_USER = "我平时写Python后端偏爱用FastAPI，不太喜欢Django"
CODING_NOTE = "CODING_ONLY_NOTE_1357：优先给出可运行示例。"
JOURNAL_NOTE = "JOURNAL_ONLY_NOTE_2468：倾诉时先倾听。"
CODING_DOC = "CODING_ONLY_DOC_8642：部署只用测试环境。"


def _frames(response: httpx.Response) -> list[tuple[str, dict]]:
    assert response.status_code == 200, response.text
    result = []
    for block in response.text.strip().split("\n\n"):
        lines = block.splitlines()
        if len(lines) != 2:
            continue
        event = lines[0].removeprefix("event: ")
        result.append((event, json.loads(lines[1].removeprefix("data: "))))
    return result


def _stream_reply(text: str) -> httpx.Response:
    chunk = {"choices": [{"delta": {"content": text}}]}
    return httpx.Response(
        200,
        headers={"content-type": "text/event-stream"},
        text=f"data: {json.dumps(chunk, ensure_ascii=False)}\n\ndata: [DONE]\n\n",
    )


def test_end_to_end_space_chat(tmp_path):
    stream_requests: list[dict] = []

    def upstream(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content)
        if body.get("stream"):
            stream_requests.append(body)
            return _stream_reply("记住你的偏好。")
        user_payload = json.loads(body["messages"][-1]["content"])
        user_text = user_payload["user_text"]
        return httpx.Response(200, json={"choices": [{"message": {"content": json.dumps({
            "action": "add",
            "target_section_id": None,
            "heading": "后端框架",
            "proposed_content": "偏好 FastAPI，不太喜欢 Django",
            "source_quote": user_text,
        }, ensure_ascii=False)}}]})

    client = TestClient(create_app(
        db_path=tmp_path / "space-e2e.db",
        use_bge_if_cached=False,
        llm_transport=httpx.MockTransport(upstream),
    ))
    with client:
        health = client.get("/api/health")
        assert health.status_code == 200
        assert health.json()["features"] == {"spaces": True, "hybrid_index": True}
        assert "available" in health.json()["memory_gate"]

        provider = {
            "id": "space-provider",
            "name": "Space Provider",
            "base_url": "https://space.example/v1",
            "models": ["space-chat"],
        }
        assert client.post("/api/providers", json=provider).status_code == 200

        coding_preset = client.post("/api/presets", json={
            "name": "Coding Focus",
            "space_id": "coding",
            "system_style": "先给可运行方案。",
        }).json()
        journal_preset = client.post("/api/presets", json={
            "name": "Journal Gentle",
            "space_id": "journal",
            "system_style": "先倾听，再询问。",
        }).json()

        assert client.post("/api/conversations", json={"space_id": "missing"}).status_code == 404
        assert client.post("/api/conversations", json={
            "space_id": "coding", "preset_id": journal_preset["id"],
        }).status_code == 400

        coding_conv = client.post("/api/conversations", json={
            "title": "Coding",
            "space_id": "coding",
            "preset_id": coding_preset["id"],
        }).json()
        journal_conv = client.post("/api/conversations", json={
            "title": "Journal",
            "space_id": "journal",
            "preset_id": journal_preset["id"],
        }).json()
        assert coding_conv["space_id"] == "coding" and coding_conv["preset_id"] == coding_preset["id"]
        assert journal_conv["space_id"] == "journal" and journal_conv["preset_id"] == journal_preset["id"]
        assert [row["id"] for row in client.get("/api/conversations", params={"space_id": "coding"}).json()] == [
            coding_conv["id"]
        ]

        coding_note = client.post("/api/spaces/coding/notes", json={
            "heading": "编码约定", "content": CODING_NOTE, "is_pinned": True,
        }).json()
        journal_note = client.post("/api/spaces/journal/notes", json={
            "heading": "陪伴约定", "content": JOURNAL_NOTE, "is_pinned": True,
        }).json()

        imported = client.post("/api/spaces/coding/documents", json={
            "filename": "deploy.md",
            "content": "# Deploy\n\n## Rules\n\n" + CODING_DOC,
        })
        assert imported.status_code == 201
        document = imported.json()
        assert document["chunk_count"] == 1

        synergy = client.post("/api/chat/stream", json={
            "conversation_id": coding_conv["id"],
            "provider_id": "space-provider",
            "model": "space-chat",
            "content": CODING_USER,
            "emit_synergy_events": True,
        })
        events = _frames(synergy)
        names = [name for name, _ in events]
        assert {"memory_context", "done", "gate_trace", "episode_updated", "suggestion_created"} <= set(names)
        context_frame = next(data for name, data in events if name == "memory_context")
        assert context_frame["space_id"] == "coding"
        assert context_frame["retrieval_mode"] in {"none", "keyword", "hybrid"}
        assert context_frame["retrieval_latency_ms"] >= 0
        trace = next(data for name, data in events if name == "gate_trace")
        assert trace["label"] == "profile"
        episode = next(data for name, data in events if name == "episode_updated")["episode"]
        suggestion = next(data for name, data in events if name == "suggestion_created")["suggestion"]
        assert episode["status"] == "verbatim" and episode["space_id"] == "coding"
        assert suggestion["status"] == "pending" and suggestion["space_id"] == "coding"
        assert suggestion["source_quote"] == CODING_USER

        journal_chat = client.post("/api/chat/stream", json={
            "conversation_id": journal_conv["id"],
            "provider_id": "space-provider",
            "model": "space-chat",
            "content": "JOURNAL_ONLY_2468 这个问题该怎么看？",
        })
        journal_events = _frames(journal_chat)
        journal_context = next(data for name, data in journal_events if name == "memory_context")
        journal_ref_ids = {item["id"] for item in journal_context["items"]}
        assert journal_note["id"] in journal_ref_ids
        assert {coding_note["id"], document["id"], episode["id"]}.isdisjoint(journal_ref_ids)
        assert CODING_NOTE not in stream_requests[-1]["messages"][0]["content"]
        assert CODING_DOC not in stream_requests[-1]["messages"][0]["content"]

        coding_chat = client.post("/api/chat/stream", json={
            "conversation_id": coding_conv["id"],
            "provider_id": "space-provider",
            "model": "space-chat",
            "content": "CODING_ONLY_DOC_8642 的部署规则是什么？",
        })
        coding_events = _frames(coding_chat)
        coding_context = next(data for name, data in coding_events if name == "memory_context")
        coding_ref_ids = {item["id"] for item in coding_context["items"]}
        assert coding_note["id"] in coding_ref_ids
        assert journal_note["id"] not in coding_ref_ids
        assert JOURNAL_NOTE not in stream_requests[-1]["messages"][0]["content"]

        episodes = client.get("/api/spaces/coding/episodes", params={
            "conversation_id": coding_conv["id"],
        }).json()
        assert any(row["id"] == episode["id"] for row in episodes)
        pending = client.get("/api/spaces/coding/suggestions").json()
        assert any(row["id"] == suggestion["id"] for row in pending)
