from __future__ import annotations

from typing import Self

from pydantic import BaseModel, Field, field_validator, model_validator
from pydantic_core import PydanticCustomError

from contracts import ApiKeyAction, MemoryLayer, ProbeMode, ProviderProtocol, validate_api_key_action
from llm.provider import COMPLETION_ENDPOINT_HINT, CompletionEndpointError, normalize_base_url
from security import sanitize_label_token, validate_skill_name


PUBLIC_VALIDATION_MESSAGES = {
    "provider_completion_endpoint": COMPLETION_ENDPOINT_HINT,
    "provider_base_url": "服务商基础地址无效或不允许访问。",
    "provider_key_action": "替换密钥时请填写新密钥；保留或清除密钥时请将输入留空。",
    "provider_probe_model": "对话探测必须指定模型。",
}


def _validate_provider_url(value: str) -> str:
    try:
        return normalize_base_url(value)
    except CompletionEndpointError:
        code = "provider_completion_endpoint"
    except ValueError:
        code = "provider_base_url"
    raise PydanticCustomError(code, PUBLIC_VALIDATION_MESSAGES[code])


def _validate_skills_list(skills_list: list[str] | None) -> list[str] | None:
    if skills_list is None:
        return None
    if len(skills_list) > 20:
        raise ValueError("Too many active skills (max 20)")
    return [validate_skill_name(s.strip()) for s in skills_list if s and s.strip()]


class ProviderUpsertRequest(BaseModel):
    id: str = Field(min_length=1, max_length=64, pattern=r"^[A-Za-z0-9][A-Za-z0-9._-]{0,63}$")
    name: str = Field(min_length=1, max_length=80)
    base_url: str = Field(min_length=8, max_length=300)
    api_key: str = Field(default="", max_length=512)
    models: list[str] = Field(min_length=1, max_length=100)
    is_enabled: bool = True
    protocol: ProviderProtocol = "openai"
    api_key_action: ApiKeyAction | None = None

    @field_validator("name")
    @classmethod
    def _validate_name(cls, v: str) -> str:
        if not v.strip():
            raise ValueError("Provider name cannot be blank")
        return v.strip()

    @field_validator("base_url")
    @classmethod
    def _validate_base_url(cls, v: str) -> str:
        return _validate_provider_url(v)

    @field_validator("models")
    @classmethod
    def _validate_models(cls, v: list[str]) -> list[str]:
        cleaned = [m.strip() for m in v if isinstance(m, str) and m.strip()]
        if not cleaned:
            raise ValueError("At least one non-empty model ID is required")
        if any(len(m) > 120 for m in cleaned):
            raise ValueError("Model ID exceeds maximum length of 120 characters")
        return cleaned

    @model_validator(mode="after")
    def _check_key_action(self) -> Self:
        try:
            validate_api_key_action(self.api_key_action, self.api_key)
        except ValueError:
            raise PydanticCustomError("provider_key_action", PUBLIC_VALIDATION_MESSAGES["provider_key_action"]) from None
        return self


class ProviderTestRequest(BaseModel):
    provider_id: str | None = Field(default=None, min_length=1, max_length=64)
    base_url: str = Field(min_length=8, max_length=300)
    api_key: str = Field(default="", max_length=512)
    probe_mode: ProbeMode = "models"
    model: str | None = Field(default=None, max_length=120)

    @model_validator(mode="after")
    def _check_probe_model(self) -> Self:
        if self.probe_mode == "chat" and not (self.model or "").strip():
            raise PydanticCustomError("provider_probe_model", PUBLIC_VALIDATION_MESSAGES["provider_probe_model"])
        return self

    @field_validator("base_url")
    @classmethod
    def _validate_base_url(cls, v: str) -> str:
        return _validate_provider_url(v)


class ConversationCreateRequest(BaseModel):
    title: str = Field(default="新对话", min_length=1, max_length=120)
    active_provider_id: str = Field(default="", max_length=64)
    active_model: str = Field(default="", max_length=120)
    memory_enabled: bool = True
    active_skills: list[str] = Field(default_factory=list, max_length=20)
    space_id: str = Field(default="coding", max_length=64)
    preset_id: str = Field(default="", max_length=64)

    @field_validator("title")
    @classmethod
    def _validate_title(cls, v: str) -> str:
        return v.strip() or "新对话"

    @field_validator("active_skills")
    @classmethod
    def _check_skills(cls, v: list[str]) -> list[str]:
        return _validate_skills_list(v) or []


class ConversationPatchRequest(BaseModel):
    title: str | None = Field(default=None, min_length=1, max_length=120)
    active_provider_id: str | None = Field(default=None, max_length=64)
    active_model: str | None = Field(default=None, max_length=120)
    memory_enabled: bool | None = None
    active_skills: list[str] | None = Field(default=None, max_length=20)
    preset_id: str | None = Field(default=None, max_length=64)

    @field_validator("title")
    @classmethod
    def _validate_title(cls, v: str | None) -> str | None:
        if v is None:
            return None
        if not v.strip():
            raise ValueError("Conversation title cannot be blank")
        return v.strip()

    @field_validator("active_skills")
    @classmethod
    def _check_skills(cls, v: list[str] | None) -> list[str] | None:
        return _validate_skills_list(v)


class MemoryCreateRequest(BaseModel):
    layer: MemoryLayer = "profile"
    category: str = Field(default="preference", min_length=1, max_length=40)
    content: str = Field(min_length=1, max_length=500)
    is_pinned: bool = False

    @field_validator("category")
    @classmethod
    def _clean_category(cls, v: str) -> str:
        return sanitize_label_token(v, default="preference")

    @field_validator("content")
    @classmethod
    def _not_blank(cls, v: str) -> str:
        if not v.strip():
            raise ValueError("Memory content cannot be blank")
        return v.strip()


class MemoryPatchRequest(BaseModel):
    layer: MemoryLayer | None = None
    category: str | None = Field(default=None, min_length=1, max_length=40)
    content: str | None = Field(default=None, min_length=1, max_length=500)
    is_pinned: bool | None = None
    is_enabled: bool | None = None

    @field_validator("category")
    @classmethod
    def _clean_category(cls, v: str | None) -> str | None:
        return sanitize_label_token(v, default="general") if v is not None else None

    @field_validator("content")
    @classmethod
    def _validate_content(cls, v: str | None) -> str | None:
        if v is None:
            return None
        if not v.strip():
            raise ValueError("Memory content cannot be blank")
        return v.strip()


class ChatStreamRequest(BaseModel):
    conversation_id: str = Field(min_length=1, max_length=64)
    content: str = Field(default="", max_length=16000)
    attachment_ids: list[str] = Field(default_factory=list, max_length=4)
    provider_id: str | None = Field(default=None, max_length=64)
    model: str | None = Field(default=None, max_length=120)
    worker_provider_id: str | None = Field(default=None, max_length=64)
    worker_model: str | None = Field(default=None, max_length=120)
    memory_enabled: bool | None = None
    active_skills: list[str] | None = Field(default=None, max_length=20)
    top_k: int = Field(default=5, ge=1, le=10)
    threshold: float = Field(default=0.20, ge=0.0, le=0.95)
    emit_synergy_events: bool = False
    preset_id: str | None = Field(default=None, max_length=64)
    persona_style: str | None = Field(default=None, max_length=1500)
    tone_style: str | None = Field(default=None, max_length=1500)
    excluded_note_ids: list[str] | None = Field(default=None, max_length=200)
    auto_apply_notes: bool = False

    @field_validator("content", mode="before")
    @classmethod
    def _clean_content(cls, v: str | None) -> str:
        return str(v or "").strip()

    @field_validator("attachment_ids", mode="before")
    @classmethod
    def _clean_attachment_ids(cls, v: list[str] | None) -> list[str]:
        if v is None:
            return []
        if not isinstance(v, list):
            raise ValueError("Attachment IDs must be a list")
        cleaned: list[str] = []
        seen: set[str] = set()
        for item in v:
            value = str(item).strip()
            if not value or value in seen:
                continue
            if len(value) > 64:
                raise ValueError("Attachment ID is too long")
            seen.add(value)
            cleaned.append(value)
        return cleaned

    @model_validator(mode="after")
    def _require_content_or_attachment(self) -> Self:
        if not self.content and not self.attachment_ids:
            raise ValueError("Message content cannot be empty")
        return self

    @field_validator("active_skills")
    @classmethod
    def _check_skills(cls, v: list[str] | None) -> list[str] | None:
        return _validate_skills_list(v)
