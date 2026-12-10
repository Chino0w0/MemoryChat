from __future__ import annotations

from typing import Any

from fastapi import APIRouter

from db.repository import Repository
from memory.pipeline import MemoryPipeline
from ml.embedder import MemoryEmbedder
from ml.gate_service import GateService

_VERSIONS = {"legacy": 0, "legacy_v2": 2, "current": 3}
_HINTS = {
    "current": "",
    "legacy": "旧数据库为只读；请先备份并离线升级。",
    "legacy_v2": "旧数据库为只读；请先备份并离线升级。",
    "empty": "尚未初始化数据库。",
    "unsupported": "数据库格式不支持安全写入。请先备份并检查格式，或切换到新的数据库。",
}


def build_health_router(
    repo: Repository,
    embedder: MemoryEmbedder,
    pipeline: MemoryPipeline,
    gate_service: GateService | None = None,
) -> APIRouter:
    router = APIRouter()

    @router.get("/health")
    def health() -> dict[str, Any]:
        embedding = embedder.health()
        raw = repo.schema_status()
        return {
            "status": "ok",
            "version": "1.0.0",
            "embedder_backend": embedding["backend"],
            "embedding": embedding,
            "features": {"spaces": True, "hybrid_index": True},
            "memory_gate": gate_service.health() if gate_service is not None else {
                "available": pipeline.gate is not None,
            },
            "storage": {
                "status": "legacy" if raw == "legacy_v2" else raw,
                "raw_status": raw,
                "writable": raw == "current",
                "schema_version": _VERSIONS.get(raw),
                "hint": _HINTS[raw],
            },
        }

    return router
