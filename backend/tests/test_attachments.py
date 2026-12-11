from __future__ import annotations

import base64
from datetime import datetime, timedelta, timezone
import sqlite3
from pathlib import Path

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from db.attachments_store import AttachmentStore, MAX_IMAGE_BYTES, detect_image_mime
from db.repository import Repository
from routers.attachments import build_attachments_router
from routers.conversations import build_conversations_router

PNG = b"\x89PNG\r\n\x1a\nfixture"
JPEG = b"\xff\xd8\xfffixture"
WEBP = b"RIFF\x00\x00\x00\x00WEBPfixture"
GIF = b"GIF89afixture"


def _client(tmp_path: Path) -> tuple[TestClient, Repository, AttachmentStore]:
    repo = Repository(tmp_path / "memorychat.db")
    repo.init_db()
    store = AttachmentStore(tmp_path / "attachments")
    app = FastAPI()
    app.include_router(build_attachments_router(store, repo), prefix="/api")
    app.include_router(build_conversations_router(repo, store), prefix="/api")
    return TestClient(app), repo, store


def test_upload_and_fetch_valid_png_jpeg_webp_gif(tmp_path: Path):
    expected = [
        (PNG, "image/png", ".png"),
        (JPEG, "image/jpeg", ".jpg"),
        (WEBP, "image/webp", ".webp"),
        (GIF, "image/gif", ".gif"),
    ]
    for raw, mime, extension in expected:
        assert detect_image_mime(raw) == (mime, extension)
        store = AttachmentStore(tmp_path / mime.rsplit("/", 1)[-1])
        record = store.save_image(raw, "photo.bin")
        assert record.mime_type == mime
        assert record.rel_path.endswith(extension)
        assert record.to_dict()["url"] == f"/api/attachments/{record.id}"
        assert "rel_path" not in record.to_dict()

    client, _repo, _store = _client(tmp_path / "api")
    with client:
        encoded = base64.b64encode(PNG).decode("ascii")
        response = client.post(
            "/api/attachments",
            json={"filename": "photo.png", "data_base64": f"data:image/png;base64,{encoded}"},
        )
        assert response.status_code == 200, response.text
        payload = response.json()
        fetched = client.get(payload["url"])
        assert fetched.status_code == 200
        assert fetched.content == PNG
        assert fetched.headers["content-type"] == "image/png"
        assert fetched.headers["x-content-type-options"] == "nosniff"
        assert fetched.headers["cache-control"] == "private, max-age=86400"


def test_rejects_spoofed_magic_bytes_oversized_and_invalid_base64(tmp_path: Path):
    client, _repo, _store = _client(tmp_path)
    with client:
        for value in [
            {"filename": "evil.png", "data_base64": base64.b64encode(b"<html>not image</html>").decode()},
            {"filename": "bad.png", "data_base64": "%%%not-base64%%%"},
        ]:
            response = client.post("/api/attachments", json=value)
            assert response.status_code == 400
        oversized = base64.b64encode(b"\x89PNG\r\n\x1a\n" + b"x" * MAX_IMAGE_BYTES).decode()
        response = client.post(
            "/api/attachments",
            json={"filename": "large.png", "data_base64": oversized},
        )
        assert response.status_code == 400


def test_rejects_path_traversal_on_get(tmp_path: Path):
    client, _repo, _store = _client(tmp_path)
    with client:
        assert client.get("/api/attachments/not-an-attachment").status_code == 404
        assert client.get("/api/attachments/..%2Fsecret").status_code == 404
        assert client.get("/api/attachments/att_../../secret").status_code == 404


def test_bind_prevents_cross_conversation_stealing(tmp_path: Path):
    store = AttachmentStore(tmp_path / "attachments")
    first = store.save_image(PNG, "one.png", conversation_id="conv_a")
    assert store.validate_for_conversation([first.id], "conv_a")[0].id == first.id
    with pytest.raises(ValueError):
        store.bind_to_message([first.id], conversation_id="conv_b", message_id="msg_b")
    assert store.get(first.id).message_id == ""
    bound = store.bind_to_message([first.id], conversation_id="conv_a", message_id="msg_a")
    assert bound[0].message_id == "msg_a"
    with pytest.raises(ValueError):
        store.bind_to_message([first.id], conversation_id="conv_b", message_id="msg_b")


def test_messages_include_attachments_and_delete_conversation_cleans_disk(tmp_path: Path):
    client, repo, store = _client(tmp_path)
    conv = repo.create_conversation()
    with client:
        upload = client.post(
            "/api/attachments",
            json={
                "filename": "../photo.png",
                "data_base64": base64.b64encode(PNG).decode(),
                "conversation_id": conv.id,
            },
        )
        assert upload.status_code == 200
        att_id = upload.json()["id"]
        message = repo.add_message(conversation_id=conv.id, role="user", content="图片")
        store.bind_to_message([att_id], conversation_id=conv.id, message_id=message.id)
        record = store.get(att_id)
        assert record is not None
        file_path = store.root_dir / record.rel_path
        assert file_path.exists()
        messages = client.get(f"/api/conversations/{conv.id}/messages").json()
        assert messages[0]["attachments"][0]["id"] == att_id
        assert client.delete(f"/api/conversations/{conv.id}").json() == {"deleted": True}
        assert store.get(att_id) is None
        assert not file_path.exists()


def test_cleanup_orphans_removes_old_unbound_uploads(tmp_path: Path):
    store = AttachmentStore(tmp_path / "attachments")
    old = store.save_image(PNG, "old.png")
    bound = store.save_image(PNG, "bound.png")
    store.bind_to_message([bound.id], conversation_id="conv_a", message_id="msg_a")
    old_time = (datetime.now(timezone.utc) - timedelta(hours=2)).isoformat()
    with sqlite3.connect(store.db_path) as conn:
        conn.execute("UPDATE attachments SET created_at = ? WHERE id = ?", (old_time, old.id))
    old_path = store.root_dir / old.rel_path
    bound_path = store.root_dir / bound.rel_path
    assert store.cleanup_orphans(max_age_seconds=3600) == 1
    assert store.get(old.id) is None and not old_path.exists()
    assert store.get(bound.id) is not None and bound_path.exists()


def test_delete_unbound_attachment_endpoint_protects_bound_images(tmp_path: Path):
    client, repo, store = _client(tmp_path)
    encoded_png = base64.b64encode(PNG).decode("ascii")
    with client:
        conv = repo.create_conversation(title="Cleanup")
        msg = repo.add_message(conv.id, "user", "hi")
        unbound = client.post("/api/attachments", json={
            "filename": "u.png", "data_base64": encoded_png, "conversation_id": conv.id,
        }).json()["id"]
        bound = client.post("/api/attachments", json={
            "filename": "b.png", "data_base64": encoded_png, "conversation_id": conv.id,
        }).json()["id"]
        store.bind_to_message([bound], conversation_id=conv.id, message_id=msg.id)
        assert client.delete(f"/api/attachments/{unbound}").json() == {"deleted": True}
        assert store.get(unbound) is None
        assert client.delete(f"/api/attachments/{bound}").json() == {"deleted": False}
        assert store.get(bound) is not None
