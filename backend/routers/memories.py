from __future__ import annotations

from typing import Any

from fastapi import APIRouter, HTTPException, Query

from contracts import MemoryLayer
from db.repository import Repository
from ml.embedder import MemoryEmbedder

from .schemas import MemoryCreateRequest, MemoryPatchRequest


def build_memories_router(repo: Repository, embedder: MemoryEmbedder) -> APIRouter:
    router = APIRouter()

    @router.get("/memories")
    def list_memories(
        layer: MemoryLayer | None = Query(default=None),
    ) -> list[dict[str, Any]]:
        return [m.to_dict() for m in repo.list_memories(layer=layer, active_only=True)]

    @router.post("/memories")
    def create_memory(req: MemoryCreateRequest) -> dict[str, Any]:
        blob = embedder.to_blob(embedder.encode(req.content))
        created = repo.add_memory(
            layer=req.layer,
            category=req.category,
            content=req.content,
            confidence=1.0,
            embedding_blob=blob,
            is_pinned=req.is_pinned or (req.layer == "profile"),
        )
        return created.to_dict()

    @router.patch("/memories/{mem_id}")
    def patch_memory(mem_id: str, req: MemoryPatchRequest) -> dict[str, Any]:
        fields = req.model_dump(exclude_none=True)
        if "content" in fields:
            fields["embedding_blob"] = embedder.to_blob(embedder.encode(fields["content"]))
        updated = repo.update_memory(mem_id, **fields)
        if not updated:
            raise HTTPException(status_code=404, detail="Memory not found")
        return updated.to_dict()

    @router.delete("/memories/{mem_id}")
    def delete_memory(mem_id: str) -> dict[str, Any]:
        archived = repo.archive_memory(mem_id)
        if not archived:
            raise HTTPException(status_code=404, detail="Memory not found")
        return archived.to_dict()

    @router.post("/memories/{mem_id}/undo")
    def undo_memory(mem_id: str) -> dict[str, Any]:
        undone = repo.undo_memory_change(mem_id)
        if not undone:
            if repo.get_memory(mem_id) is None:
                raise HTTPException(status_code=404, detail="Memory not found")
            raise HTTPException(status_code=409, detail="这条记忆已变化，旧回执不能再撤销。")
        return undone.to_dict()

    @router.get("/summaries")
    def list_summaries() -> list[dict[str, Any]]:
        return [s.to_dict() for s in repo.list_summaries()]

    return router
