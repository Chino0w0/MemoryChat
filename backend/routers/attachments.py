from __future__ import annotations

import base64
import binascii

from fastapi import APIRouter, HTTPException
from fastapi.responses import Response
from pydantic import BaseModel, Field

from db.attachments_store import AttachmentStore
from db.repository import Repository


class AttachmentUploadRequest(BaseModel):
    filename: str
    mime_type: str = ""
    data_base64: str
    width: int = Field(default=0, ge=0)
    height: int = Field(default=0, ge=0)
    conversation_id: str = ""


def _decode_base64(value: str) -> bytes:
    encoded = value.strip()
    if "," in encoded and encoded.lower().startswith("data:"):
        header, encoded = encoded.split(",", 1)
        if ";base64" not in header.lower():
            raise ValueError("图片 Base64 数据无效。")
    if not encoded:
        raise ValueError("图片数据不能为空。")
    try:
        return base64.b64decode(encoded, validate=True)
    except (binascii.Error, ValueError) as exc:
        raise ValueError("图片 Base64 数据无效。") from exc


def build_attachments_router(attachment_store: AttachmentStore, repo: Repository) -> APIRouter:
    router = APIRouter()

    @router.post("/attachments")
    def upload_attachment(req: AttachmentUploadRequest) -> dict:
        if req.conversation_id and repo.get_conversation(req.conversation_id) is None:
            raise HTTPException(status_code=404, detail="会话不存在。")
        try:
            data = _decode_base64(req.data_base64)
            record = attachment_store.save_image(
                data,
                req.filename,
                width=req.width,
                height=req.height,
                conversation_id=req.conversation_id,
            )
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        return record.to_dict()

    @router.get("/attachments/{att_id}")
    def get_attachment(att_id: str) -> Response:
        item = attachment_store.read_bytes(att_id)
        if item is None:
            raise HTTPException(status_code=404, detail="附件不存在。")
        record, raw = item
        return Response(
            content=raw,
            media_type=record.mime_type,
            headers={
                "X-Content-Type-Options": "nosniff",
                "Cache-Control": "private, max-age=86400",
            },
        )

    @router.delete("/attachments/{att_id}")
    def delete_unbound_attachment(att_id: str) -> dict[str, bool]:
        return {"deleted": attachment_store.delete_unbound(att_id)}

    return router
