from __future__ import annotations

from collections.abc import Callable
import re
from typing import TYPE_CHECKING, Any

from fastapi import APIRouter, HTTPException, Query
from fastapi.responses import PlainTextResponse
from pydantic import BaseModel, StrictBool, StrictInt

from contracts import EpisodeRecord, NoteSectionRecord, NoteSuggestionRecord, SpaceRecord, SuggestionStatus
from db.repository import NoteConflictError, Repository

if TYPE_CHECKING:
    from memory.hybrid_index import SpaceHybridIndex


class SpaceCreateRequest(BaseModel):
    name: str
    description: str = ""
    allow_cross_session_recall: StrictBool = True


class SpacePatchRequest(BaseModel):
    name: str | None = None
    description: str | None = None
    allow_cross_session_recall: StrictBool | None = None


class PresetCreateRequest(BaseModel):
    name: str
    space_id: str
    system_style: str = ""
    default_memory_enabled: StrictBool = True


class PresetPatchRequest(BaseModel):
    name: str | None = None
    system_style: str | None = None
    default_memory_enabled: StrictBool | None = None


class NoteCreateRequest(BaseModel):
    heading: str = "个人约定"
    content: str
    is_pinned: StrictBool = False


class NoteVersionRequest(BaseModel):
    expected_version: StrictInt | None = None


class NotePatchRequest(NoteVersionRequest):
    heading: str | None = None
    content: str | None = None
    is_pinned: StrictBool | None = None
    sort_order: StrictInt | None = None


def build_spaces_router(
    repo: Repository,
    hybrid_index: SpaceHybridIndex | None = None,
    trigger_organize: Callable[[str], int] | None = None,
) -> APIRouter:
    router = APIRouter()
    scoped = "/spaces/{space_id}"

    def require_space(space_id: str) -> SpaceRecord:
        space = repo.get_space(space_id)
        if space is None:
            raise HTTPException(404, "Space not found")
        return space

    def require_note(space_id: str, section_id: str) -> NoteSectionRecord:
        section = repo.get_note_section(section_id)
        if section is None or section.space_id != space_id or section.status != "active":
            raise HTTPException(404, "Note section not found")
        return section

    def require_suggestion(space_id: str, suggestion_id: str) -> NoteSuggestionRecord:
        for suggestion in repo.list_suggestions(space_id, status=None):
            if suggestion.id == suggestion_id:
                return suggestion
        raise HTTPException(404, "Suggestion not found")

    def require_episode(space_id: str, episode_id: str) -> EpisodeRecord:
        episode = repo.get_episode(episode_id)
        if episode is None or episode.space_id != space_id or episode.retracted:
            raise HTTPException(404, "Episode not found")
        return episode

    def invalidate(space_id: str) -> None:
        if hybrid_index is not None:
            hybrid_index.invalidate_space_cache(space_id)

    @router.get("/spaces")
    def list_spaces() -> list[dict[str, Any]]:
        return [
            space.to_dict() | {
                "note_count": len(repo.list_note_sections(space.id)),
                "episode_count": len(repo.list_episodes(space.id)),
                "pending_suggestion_count": len(repo.list_suggestions(space.id)),
                "document_count": len(repo.list_documents(space.id)),
            }
            for space in repo.list_spaces()
        ]

    @router.post("/spaces", status_code=201)
    def create_space(req: SpaceCreateRequest) -> dict[str, Any]:
        try:
            return repo.create_space(**req.model_dump()).to_dict()
        except ValueError as exc:
            raise HTTPException(400, str(exc)) from exc

    @router.patch(scoped)
    def patch_space(space_id: str, req: SpacePatchRequest) -> dict[str, Any]:
        old = require_space(space_id)
        try:
            space = repo.update_space(space_id, **req.model_dump(exclude_none=True))
        except ValueError as exc:
            raise HTTPException(400, str(exc)) from exc
        if space is None:
            raise HTTPException(404, "Space not found")
        if old.allow_cross_session_recall != space.allow_cross_session_recall:
            invalidate(space_id)
        return space.to_dict()

    @router.get("/presets")
    def list_presets(space_id: str | None = None) -> list[dict[str, Any]]:
        return [preset.to_dict() for preset in repo.list_presets(space_id)]

    @router.post("/presets", status_code=201)
    def create_preset(req: PresetCreateRequest) -> dict[str, Any]:
        require_space(req.space_id)
        try:
            return repo.create_preset(**req.model_dump()).to_dict()
        except ValueError as exc:
            raise HTTPException(400, str(exc)) from exc

    @router.patch("/presets/{preset_id}")
    def patch_preset(preset_id: str, req: PresetPatchRequest) -> dict[str, Any]:
        try:
            preset = repo.update_preset(preset_id, **req.model_dump(exclude_none=True))
        except ValueError as exc:
            raise HTTPException(400, str(exc)) from exc
        if preset is None:
            raise HTTPException(404, "Preset not found")
        return preset.to_dict()

    @router.delete("/presets/{preset_id}")
    def delete_preset(preset_id: str) -> dict[str, bool]:
        try:
            deleted = repo.delete_preset(preset_id)
        except ValueError as exc:
            raise HTTPException(400, str(exc)) from exc
        if not deleted:
            raise HTTPException(404, "Preset not found")
        return {"deleted": True}

    @router.get(scoped + "/notes")
    def list_notes(space_id: str) -> dict[str, Any]:
        space = require_space(space_id)
        return {
            "space_id": space_id,
            "note_revision": space.note_revision,
            "sections": [note.to_dict() for note in repo.list_note_sections(space_id)],
            "markdown": repo.export_space_markdown(space_id),
        }

    @router.post(scoped + "/notes", status_code=201)
    def create_note(space_id: str, req: NoteCreateRequest) -> dict[str, Any]:
        require_space(space_id)
        section = repo.add_note_section(space_id, **req.model_dump())
        invalidate(space_id)
        return section.to_dict()

    @router.patch(scoped + "/notes/{section_id}")
    def patch_note(space_id: str, section_id: str, req: NotePatchRequest) -> dict[str, Any]:
        require_note(space_id, section_id)
        try:
            section = repo.update_note_section(section_id, **req.model_dump(exclude_none=True))
        except NoteConflictError as exc:
            raise HTTPException(409, str(exc)) from exc
        if section is None:
            raise HTTPException(404, "Note section not found")
        invalidate(space_id)
        return section.to_dict()

    @router.post(scoped + "/notes/{section_id}/undo")
    def undo_note(space_id: str, section_id: str, req: NoteVersionRequest | None = None) -> dict[str, Any]:
        require_note(space_id, section_id)
        try:
            section = repo.undo_note_section(section_id, expected_version=req.expected_version if req else None)
        except NoteConflictError as exc:
            raise HTTPException(409, str(exc)) from exc
        if section is None:
            raise HTTPException(409, "No previous note version to restore")
        invalidate(space_id)
        return section.to_dict()

    @router.delete(scoped + "/notes/{section_id}")
    def archive_note(space_id: str, section_id: str) -> dict[str, Any]:
        require_note(space_id, section_id)
        section = repo.archive_note_section(section_id)
        if section is None:
            raise HTTPException(404, "Note section not found")
        invalidate(space_id)
        return section.to_dict()

    @router.get(scoped + "/notes/export", response_class=PlainTextResponse)
    def export_notes(space_id: str) -> PlainTextResponse:
        require_space(space_id)
        safe_id = re.sub(r"[^A-Za-z0-9_-]", "_", space_id) or "space"
        return PlainTextResponse(
            repo.export_space_markdown(space_id),
            media_type="text/markdown",
            headers={"Content-Disposition": f'attachment; filename="memorychat-{safe_id}.md"'},
        )

    @router.get(scoped + "/suggestions")
    def list_suggestions(space_id: str, status: SuggestionStatus = "pending") -> list[dict[str, Any]]:
        require_space(space_id)
        return [suggestion.to_dict() for suggestion in repo.list_suggestions(space_id, status=status)]

    @router.post(scoped + "/suggestions/{suggestion_id}/accept")
    def accept_suggestion(space_id: str, suggestion_id: str) -> dict[str, Any]:
        require_suggestion(space_id, suggestion_id)
        try:
            section = repo.accept_suggestion(suggestion_id)
        except NoteConflictError as exc:
            raise HTTPException(409, str(exc)) from exc
        if section is None:
            raise HTTPException(409, "Suggestion is no longer pending")
        invalidate(space_id)
        return {"suggestion": require_suggestion(space_id, suggestion_id).to_dict(), "section": section.to_dict()}

    @router.post(scoped + "/suggestions/{suggestion_id}/reject")
    def reject_suggestion(space_id: str, suggestion_id: str) -> dict[str, Any]:
        require_suggestion(space_id, suggestion_id)
        suggestion = repo.reject_suggestion(suggestion_id)
        if suggestion is None:
            raise HTTPException(409, "Suggestion is no longer pending")
        return suggestion.to_dict()

    @router.get(scoped + "/episodes")
    def list_episodes(
        space_id: str, conversation_id: str | None = None, q: str = "", limit: int = Query(100, ge=0),
    ) -> list[dict[str, Any]]:
        require_space(space_id)
        needle = q.strip().casefold()
        if not needle:
            return [episode.to_dict() for episode in repo.list_episodes(space_id, conversation_id, limit=limit)]
        episodes = repo.list_episodes(space_id, conversation_id)
        matches = [episode for episode in episodes if needle in episode.title.casefold() or needle in episode.content.casefold()]
        return [episode.to_dict() for episode in matches[:limit]]

    @router.post(scoped + "/episodes/{episode_id}/retry")
    def retry_episode(space_id: str, episode_id: str) -> dict[str, Any]:
        require_episode(space_id, episode_id)
        episode = repo.retry_episode(episode_id)
        if episode is None:
            raise HTTPException(409, "Only failed episodes can be retried")
        if trigger_organize is not None:
            trigger_organize(space_id)
        return episode.to_dict()

    @router.delete(scoped + "/episodes/{episode_id}")
    def retract_episode(space_id: str, episode_id: str) -> dict[str, bool]:
        require_episode(space_id, episode_id)
        if not repo.delete_or_retract_episode(episode_id):
            raise HTTPException(404, "Episode not found")
        invalidate(space_id)
        return {"deleted": True}

    @router.post(scoped + "/organize")
    def organize(space_id: str) -> dict[str, int]:
        require_space(space_id)
        return {"queued": trigger_organize(space_id) if trigger_organize is not None else 0}

    return router
