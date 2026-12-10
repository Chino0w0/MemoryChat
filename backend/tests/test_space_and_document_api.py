from __future__ import annotations

from unittest.mock import Mock

from fastapi import FastAPI
from fastapi.testclient import TestClient
import pytest

from db.repository import Repository
from routers.documents import build_documents_router
from routers.spaces import build_spaces_router


@pytest.fixture
def api(tmp_path):
    repo = Repository(tmp_path / "router-tests.db")
    repo.init_db()
    index = Mock(spec=["invalidate_space_cache"])
    organize = Mock(return_value=2)
    app = FastAPI()
    app.include_router(build_spaces_router(repo, index, organize))
    app.include_router(build_documents_router(repo, index))
    with TestClient(app) as client:
        yield client, repo, index.invalidate_space_cache, organize


def make_episode(repo, conversation_id, turn_id, *, title="Episode", content="Evidence", status="verbatim"):
    for role in ("user", "assistant"):
        repo.add_message(conversation_id, role, content, turn_id=turn_id, memory_allowed=True,
                         delivery_status="pending")
    assert repo.commit_completed_turn(conversation_id, turn_id, {
        "title": title, "content": content, "status": status,
    }) == 2
    space_id = repo.get_conversation(conversation_id).space_id
    return next(e for e in repo.list_episodes(space_id, conversation_id) if e.turn_id == turn_id)


def test_spaces_presets_and_summary_counts(api):
    client, repo, _, _ = api
    response = client.post("/spaces", json={"name": " Focus "})
    assert response.status_code == 201
    space = response.json()
    space_id = space["id"]
    assert space["name"] == "Focus" and space["allow_cross_session_recall"] is True
    updated = client.patch(f"/spaces/{space_id}", json={
        "description": "Work", "allow_cross_session_recall": False,
    })
    assert updated.json()["description"] == "Work"
    assert updated.json()["allow_cross_session_recall"] is False
    assert client.patch("/spaces/missing", json={"name": "Unknown"}).status_code == 404

    response = client.post("/presets", json={"name": "Focused", "space_id": space_id})
    assert response.status_code == 201
    preset = response.json()
    assert preset["system_style"] == "" and preset["default_memory_enabled"] is True
    assert client.get("/presets", params={"space_id": space_id}).json() == [preset]
    assert client.post("/presets", json={"name": "Invalid", "space_id": "missing"}).status_code == 404

    notes = f"/spaces/{space_id}/notes"
    assert client.post(notes, json={"content": "First note"}).status_code == 201
    assert client.post(f"/spaces/{space_id}/documents", json={"filename": "data.txt", "content": "Reference"}).status_code == 201
    conv = repo.create_conversation(space_id=space_id)
    episode = make_episode(repo, conv.id, "evidence")
    repo.create_suggestion(space_id, episode.id, "add", proposed_content="Suggested")
    counts = next(item for item in client.get("/spaces").json() if item["id"] == space_id)
    assert {key: counts[key] for key in (
        "note_count", "episode_count", "pending_suggestion_count", "document_count",
    )} == {"note_count": 1, "episode_count": 1, "pending_suggestion_count": 1, "document_count": 1}


def test_note_version_undo_export_and_archive(api):
    client, repo, invalidate, _ = api
    notes = "/spaces/coding/notes"
    initial = client.get(notes).json()
    response = client.post(notes, json={"content": "初始内容"})
    assert response.status_code == 201
    note = response.json()
    assert note["heading"] == "个人约定" and note["is_pinned"] is False
    path = f"{notes}/{note['id']}"
    assert client.patch(f"/spaces/journal/notes/{note['id']}", json={"content": "wrong space"}).status_code == 404
    assert client.post(f"{path}/undo").status_code == 409
    assert client.patch(path, json={"content": "old", "expected_version": note["version"] + 1}).status_code == 409
    assert invalidate.call_count == 1

    response = client.patch(path, json={"content": "Edited", "sort_order": 3, "is_pinned": True,
                                        "expected_version": note["version"]})
    assert response.status_code == 200
    edited = response.json()
    assert edited["version"] == note["version"] + 1 and edited["sort_order"] == 3 and edited["is_pinned"] is True
    assert client.post(f"{path}/undo", json={"expected_version": note["version"]}).status_code == 409
    response = client.post(f"{path}/undo")
    assert response.status_code == 200 and response.json()["content"] == note["content"]
    notes_payload = client.get(notes).json()
    assert notes_payload["space_id"] == "coding" and notes_payload["note_revision"] == initial["note_revision"] + 3
    assert notes_payload["sections"] == [response.json()]
    exported = client.get(f"{notes}/export")
    assert exported.headers["content-type"] == "text/markdown; charset=utf-8"
    assert exported.headers["content-disposition"] == 'attachment; filename="memorychat-coding.md"'
    assert exported.text == notes_payload["markdown"] == "## 个人约定\n\n初始内容\n"

    odd_space = repo.create_space("Odd", space_id='odd" name')
    assert client.get(f"/spaces/{odd_space.id}/notes/export").headers["content-disposition"] == (
        'attachment; filename="memorychat-odd__name.md"'
    )
    assert client.delete(path).json()["status"] == "archived"
    assert client.get(notes).json()["sections"] == []
    assert client.patch(path, json={"content": "unavailable"}).status_code == 404
    assert invalidate.call_count == 4
    assert all(call.args == ("coding",) for call in invalidate.call_args_list)


def test_suggestion_approval_rejection_and_stale_conflict(api):
    client, repo, invalidate, _ = api
    conv = repo.create_conversation(space_id="coding")
    source = make_episode(repo, conv.id, "evidence")
    accept = repo.create_suggestion("coding", source.id, "add", heading="Advice", proposed_content="Useful")
    reject = repo.create_suggestion("coding", source.id, "add", proposed_content="Unwanted")
    collection = "/spaces/coding/suggestions"
    assert {s["id"] for s in client.get(collection).json()} == {accept.id, reject.id}
    assert client.post(f"/spaces/journal/suggestions/{accept.id}/accept").status_code == 404
    assert client.post(f"/spaces/journal/suggestions/{reject.id}/reject").status_code == 404
    response = client.post(f"{collection}/{accept.id}/accept")
    assert response.status_code == 200
    accepted = response.json()
    assert accepted["suggestion"]["status"] == "accepted"
    assert accepted["section"]["content"] == "Useful" and accepted["section"]["origin"] == "auto"
    assert client.post(f"{collection}/{reject.id}/reject").json()["status"] == "rejected"
    assert client.get(collection, params={"status": "rejected"}).json()[0]["id"] == reject.id
    assert client.get(collection).json() == []

    section_id = accepted["section"]["id"]
    stale = repo.create_suggestion("coding", source.id, "replace", target_section_id=section_id,
                                   proposed_content="Stale edit")
    repo.update_note_section(section_id, content="New note")
    assert client.post(f"{collection}/{stale.id}/accept").status_code == 409
    assert client.get(collection, params={"status": "stale"}).json()[0]["id"] == stale.id
    invalidate.assert_called_once_with("coding")


def test_episodes_search_retry_retract_and_organize(api):
    client, repo, invalidate, organize = api
    conv = repo.create_conversation(space_id="coding")
    other_conv = repo.create_conversation(space_id="coding")
    failed = make_episode(repo, conv.id, "search", title="Straße", status="pending")
    assert repo.claim_episode_for_processing(failed.id) is not None
    assert repo.mark_episode_failed(failed.id, "error").status == "failed"
    newer = make_episode(repo, conv.id, "newer", title="Other")
    make_episode(repo, other_conv.id, "elsewhere", content="STRASSE")
    collection = "/spaces/coding/episodes"
    response = client.get(collection, params={"q": " STRASSE ", "conversation_id": conv.id, "limit": 1})
    assert response.status_code == 200
    assert [item["id"] for item in response.json()] == [failed.id]
    assert "embedding_blob" not in response.json()[0] and "model_binding" not in response.json()[0]
    assert client.post(f"{collection}/{newer.id}/retry").status_code == 409
    assert client.post(f"/spaces/journal/episodes/{failed.id}/retry").status_code == 404
    assert client.delete(f"/spaces/journal/episodes/{failed.id}").status_code == 404
    organize.assert_not_called()
    assert client.post(f"{collection}/{failed.id}/retry").json()["status"] == "pending"
    organize.assert_called_once_with("coding")
    assert client.post("/spaces/coding/organize").json() == {"queued": 2}
    assert organize.call_count == 2
    assert client.delete(f"{collection}/{failed.id}").json() == {"deleted": True}
    assert repo.get_episode(failed.id).retracted is True
    assert client.get(collection, params={"q": "strasse", "conversation_id": conv.id}).json() == []
    invalidate.assert_called_once_with("coding")

    app = FastAPI()
    app.include_router(build_spaces_router(repo))
    with TestClient(app) as client_without_callback:
        assert client_without_callback.post("/spaces/coding/organize").json() == {"queued": 0}


@pytest.mark.parametrize(("filename", "content", "file_format", "heading"), [
    (r"C:\private\guide.md", "# Root\n\n## Topic\n\nReference", "md", "Root > Topic"),
    ("guide.MARKDOWN", "# Topic\n\nReference", "md", "Topic"),
    ("guide.txt", "Reference", "txt", ""),
])
def test_document_import_visibility_list_and_delete(api, filename, content, file_format, heading):
    client, repo, invalidate, _ = api
    collection = "/spaces/coding/documents"
    response = client.post(collection, json={"filename": filename, "content": content})
    assert response.status_code == 201
    document = response.json()
    assert document["filename"] == filename.split("\\")[-1] and document["file_format"] == file_format
    assert document["is_enabled"] is True and client.get(collection).json() == [document]
    chunks = repo.list_enabled_document_chunks("coding")
    assert [(c.heading_path, c.content, c.chunk_index) for c in chunks] == [(heading, "Reference", 0)]
    path = f"{collection}/{document['id']}"
    wrong_space = f"/spaces/journal/documents/{document['id']}"
    assert client.patch(wrong_space, json={"is_enabled": False}).status_code == 404
    assert client.delete(wrong_space).status_code == 404
    assert client.patch(path, json={"is_enabled": "false"}).status_code == 422
    assert client.patch(path, json={"is_enabled": False}).json()["is_enabled"] is False
    assert repo.list_enabled_document_chunks("coding") == []
    assert client.get(collection).json()[0]["is_enabled"] is False
    assert client.patch(path, json={"is_enabled": True}).json()["is_enabled"] is True
    assert repo.list_enabled_document_chunks("coding") == chunks
    assert client.delete(path).json() == {"deleted": True}
    assert client.get(collection).json() == [] and repo.list_enabled_document_chunks("coding") == []
    assert invalidate.call_count == 4
    assert all(call.args == ("coding",) for call in invalidate.call_args_list)


def test_document_import_rejects_invalid_text_and_missing_space(api):
    client, _, invalidate, _ = api
    collection = "/spaces/coding/documents"
    for filename, content in (("guide.pdf", "Reference"), ("empty.md", "# Heading only"), ("blank.txt", "  \n")):
        assert client.post(collection, json={"filename": filename, "content": content}).status_code == 400
    assert client.post("/spaces/missing/documents", json={"filename": "guide.md", "content": "Text"}).status_code == 404
    assert client.get(collection).json() == []
    invalidate.assert_not_called()
