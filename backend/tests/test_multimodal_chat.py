from __future__ import annotations

import base64
import json
from pathlib import Path

import httpx
import pytest
from fastapi.testclient import TestClient

from db.repository import Repository
from main import create_app

PNG = b"\x89PNG\r\n\x1a\nfixture"


def _stream_reply(text: str = "收到图片。") -> httpx.Response:
    chunk = {"choices": [{"delta": {"content": text}}]}
    return httpx.Response(
        200,
        headers={"content-type": "text/event-stream"},
        text=f"data: {json.dumps(chunk, ensure_ascii=False)}\n\ndata: [DONE]\n\n",
    )


def _events(response: httpx.Response) -> list[tuple[str, dict]]:
    assert response.status_code == 200, response.text
    return [
        (lines[0].removeprefix("event: "), json.loads(lines[1].removeprefix("data: ")))
        for block in response.text.strip().split("\n\n")
        if len(lines := block.splitlines()) == 2
    ]


@pytest.fixture
def setup(tmp_path: Path):
    requests: list[dict] = []
    mode = {"kind": "ok"}

    def upstream(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content)
        requests.append(body)
        if mode["kind"] == "vision_error":
            return httpx.Response(
                400,
                json={"error": {"message": "unknown variant image_url, expected text", "secret": "sk-test"}},
            )
        return _stream_reply()

    db_path = tmp_path / "multimodal.db"
    app = create_app(
        db_path=db_path,
        use_bge_if_cached=False,
        llm_transport=httpx.MockTransport(upstream),
    )
    with TestClient(app) as client:
        provider = client.post(
            "/api/providers",
            json={
                "id": "vision",
                "name": "Vision",
                "base_url": "https://vision.example/v1",
                "models": ["model"],
                "api_key": "sk-test",
                "api_key_action": "replace",
            },
        )
        assert provider.status_code == 200, provider.text
        yield client, Repository(db_path), requests, mode


def _conversation(client: TestClient) -> str:
    response = client.post(
        "/api/conversations",
        json={"active_provider_id": "vision", "active_model": "model"},
    )
    assert response.status_code == 200, response.text
    return response.json()["id"]


def _upload(client: TestClient, conversation_id: str | None = None) -> str:
    payload = {"filename": "fixture.png", "data_base64": base64.b64encode(PNG).decode()}
    if conversation_id:
        payload["conversation_id"] = conversation_id
    response = client.post("/api/attachments", json=payload)
    assert response.status_code == 200, response.text
    return response.json()["id"]


def test_multimodal_stream_sends_openai_image_url_parts(setup):
    client, _repo, requests, _mode = setup
    conversation_id = _conversation(client)
    attachment_id = _upload(client)
    response = client.post(
        "/api/chat/stream",
        json={
            "conversation_id": conversation_id,
            "content": "这是什么？",
            "attachment_ids": [attachment_id],
        },
    )
    assert [name for name, _data in _events(response)][-1] == "done"
    content = requests[-1]["messages"][-1]["content"]
    assert content[0] == {"type": "text", "text": "这是什么？"}
    assert content[1]["type"] == "image_url"
    assert content[1]["image_url"]["url"].startswith("data:image/png;base64,")
    messages = client.get(f"/api/conversations/{conversation_id}/messages").json()
    assert messages[0]["attachments"][0]["id"] == attachment_id


def test_image_only_turn_succeeds_titles_and_does_not_pollute_about_me(setup):
    client, repo, _requests, _mode = setup
    conversation_id = _conversation(client)
    attachment_id = _upload(client)
    response = client.post(
        "/api/chat/stream",
        json={
            "conversation_id": conversation_id,
            "content": "",
            "attachment_ids": [attachment_id],
            "auto_apply_notes": True,
        },
    )
    assert [name for name, _data in _events(response)][-1] == "done"
    conversation = repo.get_conversation(conversation_id)
    assert conversation is not None and conversation.title == "图片对话"
    episodes = repo.list_episodes(conversation.space_id, conversation_id)
    assert len(episodes) == 1
    assert "[附 1 张图片]" in episodes[0].content
    assert repo.list_note_sections(conversation.space_id) == []


def test_empty_content_and_no_attachments_rejected_422(setup):
    client, _repo, _requests, _mode = setup
    conversation_id = _conversation(client)
    response = client.post(
        "/api/chat/stream",
        json={"conversation_id": conversation_id, "content": "  ", "attachment_ids": []},
    )
    assert response.status_code == 422


def test_incognito_image_turn_creates_no_episode(setup):
    client, repo, _requests, _mode = setup
    conversation_id = _conversation(client)
    attachment_id = _upload(client)
    response = client.post(
        "/api/chat/stream",
        json={
            "conversation_id": conversation_id,
            "content": "",
            "attachment_ids": [attachment_id],
            "memory_enabled": False,
        },
    )
    assert [name for name, _data in _events(response)][-1] == "done"
    conversation = repo.get_conversation(conversation_id)
    assert conversation is not None
    assert repo.list_episodes(conversation.space_id, conversation_id) == []


def test_text_only_model_vision_error_returns_friendly_chinese_notice(setup):
    client, repo, requests, mode = setup
    mode["kind"] = "vision_error"
    conversation_id = _conversation(client)
    attachment_id = _upload(client)
    response = client.post(
        "/api/chat/stream",
        json={
            "conversation_id": conversation_id,
            "content": "请识别",
            "attachment_ids": [attachment_id],
        },
    )
    assert response.status_code == 200
    assert "当前所选模型不支持图片输入" in response.text
    assert "sk-test" not in response.text
    assert requests and requests[-1]["messages"][-1]["content"][-1]["type"] == "image_url"
    rows = client.get(f"/api/conversations/{conversation_id}/messages").json()
    assert all(row["delivery_status"] == "failed" for row in rows)


def test_cross_conversation_attachment_id_rejected_400(setup):
    client, _repo, requests, _mode = setup
    conversation_a = _conversation(client)
    conversation_b = _conversation(client)
    attachment_id = _upload(client, conversation_a)
    response = client.post(
        "/api/chat/stream",
        json={
            "conversation_id": conversation_b,
            "content": "窃取",
            "attachment_ids": [attachment_id],
        },
    )
    assert response.status_code == 400
    assert len(requests) == 0
    assert client.get(f"/api/conversations/{conversation_b}/messages").json() == []


def test_history_annotations_preserve_past_image_marker(setup):
    client, _repo, requests, _mode = setup
    conversation_id = _conversation(client)
    attachment_id = _upload(client)
    first = client.post(
        "/api/chat/stream",
        json={
            "conversation_id": conversation_id,
            "content": "先看图",
            "attachment_ids": [attachment_id],
        },
    )
    assert [name for name, _data in _events(first)][-1] == "done"
    requests.clear()
    second = client.post(
        "/api/chat/stream",
        json={"conversation_id": conversation_id, "content": "继续说"},
    )
    assert [name for name, _data in _events(second)][-1] == "done"
    history = requests[-1]["messages"]
    assert any(
        message["role"] == "user" and "[用户附带了 1 张图片]" in message["content"]
        for message in history
    )
    assert all(
        not (isinstance(message["content"], list) and any(
            part.get("type") == "image_url" for part in message["content"] if isinstance(part, dict)
        ))
        for message in history[:-1]
    )
