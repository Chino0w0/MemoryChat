from __future__ import annotations

import json
from pathlib import Path
import sqlite3
from zipfile import ZipFile

from fastapi import FastAPI
from fastapi.testclient import TestClient

from db.attachments_store import AttachmentStore
from db.repository import Repository
from routers.backup import build_backup_router

PNG = b"\x89PNG\r\n\x1a\nbackup-image"


def _client(tmp_path: Path, *, with_attachments: bool = True) -> tuple[TestClient, Path, Path]:
    db_path = tmp_path / "memorychat.db"
    repo = Repository(db_path)
    repo.init_db()
    store = AttachmentStore(tmp_path / "attachments")
    if with_attachments:
        record = store.save_image(PNG, "photo.png", conversation_id="conv")
        assert (store.root_dir / record.rel_path).read_bytes() == PNG
    app = FastAPI()
    app.include_router(build_backup_router(repo, store), prefix="/api")
    return TestClient(app), db_path, store.root_dir


def _archive(response) -> ZipFile:
    return ZipFile(__import__("io").BytesIO(response.content))


def test_export_returns_zip_headers_and_consistent_databases(tmp_path: Path):
    client, db_path, _attachments = _client(tmp_path)
    response = client.get("/api/backup/export")
    assert response.status_code == 200
    assert response.headers["content-type"] == "application/zip"
    assert "attachment; filename=\"memorychat-backup-" in response.headers["content-disposition"]
    assert response.headers["cache-control"] == "no-store"
    assert response.headers["x-content-type-options"] == "nosniff"

    archive = _archive(response)
    assert {"memorychat.db", "attachments/attachments.db", "manifest.json"} <= set(archive.namelist())
    with archive.open("memorychat.db") as handle:
        raw = handle.read()
    extracted = tmp_path / "extracted.db"
    extracted.write_bytes(raw)
    with sqlite3.connect(extracted) as conn:
        assert conn.execute("PRAGMA user_version").fetchone()[0] == 3
    manifest = json.loads(archive.read("manifest.json"))
    assert manifest["db_user_version"] == 3
    assert b"api_key" not in archive.read("manifest.json").lower()


def test_export_includes_attachment_bytes_and_skips_bad_paths(tmp_path: Path):
    client, _db, attachments = _client(tmp_path)
    db = attachments / "attachments.db"
    with sqlite3.connect(db) as conn:
        conn.execute("INSERT INTO attachments VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                     ("bad", "conv", "msg", "bad", "image/png", 1, 0, 0, "../escape.png", "2020"))
        conn.execute("INSERT INTO attachments VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                     ("missing", "conv", "msg", "missing", "image/png", 1, 0, 0, "missing.png", "2020"))
        conn.commit()
    response = client.get("/api/backup/export")
    archive = _archive(response)
    image_name = next(name for name in archive.namelist() if name.startswith("attachments/conv/") and name.endswith(".png"))
    assert archive.read(image_name) == PNG
    assert "attachments/../escape.png" not in archive.namelist()


def test_export_without_attachment_directory_still_succeeds(tmp_path: Path):
    client, _db, attachments = _client(tmp_path, with_attachments=False)
    if attachments.exists():
        attachments.rmdir()
    response = client.get("/api/backup/export")
    assert response.status_code == 200
    archive = _archive(response)
    assert "memorychat.db" in archive.namelist()
    manifest = json.loads(archive.read("manifest.json"))
    assert manifest["has_attachments_db"] is False
    assert manifest["attachment_count"] == 0
