from __future__ import annotations

from typing import Any

from fastapi import APIRouter, HTTPException, Query

from db.attachments_store import AttachmentStore
from db.repository import PrivacySchemaError, Repository

from .schemas import ConversationCreateRequest, ConversationPatchRequest


def build_conversations_router(
    repo: Repository, attachment_store: AttachmentStore | None = None
) -> APIRouter:
    router = APIRouter()

    @router.get("/conversations")
    def list_conversations(space_id: str | None = Query(default=None)) -> list[dict[str, Any]]:
        return [c.to_dict() for c in repo.list_conversations(space_id)]

    @router.post("/conversations")
    def create_conversation(req: ConversationCreateRequest) -> dict[str, Any]:
        if repo.schema_status() != "current":
            raise PrivacySchemaError("创建会话需要支持空间绑定的数据库。")
        if repo.get_space(req.space_id) is None:
            raise HTTPException(status_code=404, detail="Space not found")
        if req.preset_id:
            preset = repo.get_preset(req.preset_id)
            if preset is None:
                raise HTTPException(status_code=404, detail="Preset not found")
            if preset.space_id != req.space_id:
                raise HTTPException(status_code=400, detail="Preset must belong to the conversation's space")
        try:
            created = repo.create_conversation(
                title=req.title,
                active_provider_id=req.active_provider_id,
                active_model=req.active_model,
                memory_enabled=req.memory_enabled,
                active_skills=req.active_skills,
                space_id=req.space_id,
                preset_id=req.preset_id,
            )
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        return created.to_dict()

    @router.patch("/conversations/{conv_id}")
    def patch_conversation(conv_id: str, req: ConversationPatchRequest) -> dict[str, Any]:
        if req.preset_id:
            conv = repo.get_conversation(conv_id)
            if conv is None:
                raise HTTPException(status_code=404, detail="Conversation not found")
            preset = repo.get_preset(req.preset_id)
            if preset is None:
                raise HTTPException(status_code=404, detail="Preset not found")
            if preset.space_id != conv.space_id:
                raise HTTPException(status_code=400, detail="Preset must belong to the conversation's space")
        updated = repo.update_conversation(conv_id, **req.model_dump(exclude_none=True))
        if not updated:
            raise HTTPException(status_code=404, detail="Conversation not found")
        return updated.to_dict()

    @router.delete("/conversations/{conv_id}")
    def remove_conversation(conv_id: str) -> dict[str, bool]:
        deleted = repo.delete_conversation(conv_id)
        if deleted and attachment_store is not None:
            attachment_store.delete_for_conversation(conv_id)
        return {"deleted": deleted}

    @router.get("/conversations/{conv_id}/messages")
    def list_messages(conv_id: str) -> list[dict[str, Any]]:
        attachments_by_message = (
            attachment_store.list_for_conversation(conv_id)
            if attachment_store is not None
            else {}
        )
        messages = []
        for message in repo.list_messages(conv_id):
            payload = message.to_dict()
            payload["attachments"] = [
                attachment.to_dict()
                for attachment in attachments_by_message.get(message.id, [])
            ]
            messages.append(payload)
        return messages

    return router
