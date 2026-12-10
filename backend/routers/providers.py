from __future__ import annotations

from typing import Any

from fastapi import APIRouter, HTTPException

from db.repository import Repository
from llm.presets import PROVIDER_PRESETS, ProviderPreset
from llm.provider import MultiProviderClient
from security import SSRFValidationError, redact_secrets

from .schemas import ProviderTestRequest, ProviderUpsertRequest


def build_providers_router(repo: Repository, llm: MultiProviderClient) -> APIRouter:
    router = APIRouter()

    @router.get("/providers")
    def list_providers() -> list[dict[str, Any]]:
        return [p.to_dict() for p in repo.list_providers()]

    @router.post("/providers")
    def upsert_provider(req: ProviderUpsertRequest) -> dict[str, Any]:
        saved = repo.upsert_provider(
            provider_id=req.id.strip(),
            name=req.name.strip(),
            base_url=req.base_url,
            models=req.models,
            api_key=req.api_key.strip(),
            is_enabled=req.is_enabled,
            protocol=req.protocol,
            api_key_action=req.api_key_action,
        )
        return saved.to_dict()

    @router.get("/providers/presets")
    def list_provider_presets() -> list[ProviderPreset]:
        return PROVIDER_PRESETS

    @router.post("/providers/test")
    def test_provider(req: ProviderTestRequest) -> dict[str, Any]:
        key = req.api_key.strip()
        if not key and req.provider_id:
            key = repo.get_provider_key_for_base_url(req.provider_id, req.base_url)
        try:
            res = llm.test_connection(base_url=req.base_url, api_key=key, probe_mode=req.probe_mode, model=req.model)
            result = {**res.to_dict(), "probe_scope": req.probe_mode, "tool_support": "unverified"}
            if req.probe_mode == "chat":
                result["message"] = "模型实测可连通"
            return result
        except SSRFValidationError:
            raise HTTPException(status_code=422, detail="服务商基础地址无效或不允许访问。") from None
        except Exception as exc:
            safe_detail = redact_secrets(str(exc), [key])
            raise HTTPException(status_code=400, detail=safe_detail) from None

    @router.delete("/providers/{provider_id}")
    def delete_provider(provider_id: str) -> dict[str, bool]:
        return {"deleted": repo.delete_provider(provider_id)}

    return router
