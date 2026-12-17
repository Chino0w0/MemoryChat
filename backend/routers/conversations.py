from __future__ import annotations

from typing import TYPE_CHECKING, Any

from fastapi import APIRouter, HTTPException, Query

from db.attachments_store import AttachmentStore
from db.repository import PrivacySchemaError, Repository

from .schemas import ConversationCreateRequest, ConversationPatchRequest

if TYPE_CHECKING:
    from memory.context_builder import ContextBuilder
    from memory.hybrid_index import SpaceHybridIndex


def build_conversations_router(
    repo: Repository,
    attachment_store: AttachmentStore | None = None,
    *,
    hybrid_index: SpaceHybridIndex | None = None,
    context_builder: ContextBuilder | None = None,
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

    @router.delete("/conversations/{conv_id}/messages/{message_id}")
    def remove_message(
        conv_id: str,
        message_id: str,
        include_following: bool = Query(default=False),
        keep_attachments: bool = Query(default=False),
    ) -> dict[str, list[str]]:
        conv = repo.get_conversation(conv_id)
        if conv is None:
            raise HTTPException(status_code=404, detail="Conversation not found")
        deleted_ids = repo.delete_message(conv_id, message_id, include_following=include_following)
        if not deleted_ids:
            raise HTTPException(status_code=404, detail="Message not found")
        preserved_ids: list[str] = []
        if attachment_store is not None:
            if keep_attachments and message_id in deleted_ids:
                preserved_ids = attachment_store.unbind_for_message(conv_id, message_id)
                to_purge = [mid for mid in deleted_ids if mid != message_id]
            else:
                to_purge = deleted_ids
            if to_purge:
                attachment_store.delete_for_messages(conv_id, to_purge)
        if conv.space_id:
            if hybrid_index is not None:
                hybrid_index.invalidate_space_cache(conv.space_id)
            if context_builder is not None:
                context_builder.invalidate_note_cache(conv.space_id)
        return {"deleted_ids": deleted_ids, "preserved_attachment_ids": preserved_ids}

    return router
