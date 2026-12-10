from __future__ import annotations

from pathlib import PureWindowsPath
from typing import TYPE_CHECKING, Any

from fastapi import APIRouter, HTTPException
from pydantic import BaseModel, StrictBool

from db.repository import Repository
from memory.doc_chunker import chunk_document

if TYPE_CHECKING:
    from memory.hybrid_index import SpaceHybridIndex


class DocumentImportRequest(BaseModel):
    filename: str
    content: str


class DocumentPatchRequest(BaseModel):
    is_enabled: StrictBool


def build_documents_router(repo: Repository, hybrid_index: SpaceHybridIndex | None = None) -> APIRouter:
    router = APIRouter(prefix="/spaces/{space_id}/documents")

    def require_space(space_id: str) -> None:
        if repo.get_space(space_id) is None:
            raise HTTPException(404, "Space not found")

    def require_document(space_id: str, doc_id: str) -> None:
        document = repo.get_document(doc_id)
        if document is None or document.space_id != space_id:
            raise HTTPException(404, "Document not found")

    def invalidate(space_id: str) -> None:
        if hybrid_index is not None:
            hybrid_index.invalidate_space_cache(space_id)

    @router.get("")
    def list_documents(space_id: str) -> list[dict[str, Any]]:
        require_space(space_id)
        return [document.to_dict() for document in repo.list_documents(space_id)]

    @router.post("", status_code=201)
    def import_document(space_id: str, req: DocumentImportRequest) -> dict[str, Any]:
        require_space(space_id)
        filename = PureWindowsPath(req.filename).name.strip()
        try:
            chunks = chunk_document(filename, req.content)
            document = repo.import_document(space_id, filename, chunks)
        except ValueError as exc:
            raise HTTPException(400, str(exc)) from exc
        invalidate(space_id)
        return document.to_dict()

    @router.patch("/{doc_id}")
    def patch_document(space_id: str, doc_id: str, req: DocumentPatchRequest) -> dict[str, Any]:
        require_document(space_id, doc_id)
        document = repo.set_document_enabled(doc_id, req.is_enabled)
        if document is None:
            raise HTTPException(404, "Document not found")
        invalidate(space_id)
        return document.to_dict()

    @router.delete("/{doc_id}")
    def delete_document(space_id: str, doc_id: str) -> dict[str, bool]:
        require_document(space_id, doc_id)
        if not repo.delete_document(doc_id):
            raise HTTPException(404, "Document not found")
        invalidate(space_id)
        return {"deleted": True}

    return router
