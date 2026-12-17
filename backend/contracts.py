from __future__ import annotations

from collections.abc import Iterator, Mapping
from dataclasses import dataclass, field, fields
from typing import Any, Literal, Protocol, runtime_checkable

import numpy as np

MemoryLayer = Literal["profile", "episodic"]
MemoryStatus = Literal["active", "archived"]
GateLabel = Literal["skip", "profile", "episodic"]
ExtractionAction = Literal["ADD", "UPDATE", "NONE"]
MessageRole = Literal["user", "assistant", "tool"]
ToolCallStatus = Literal["running", "done", "error"]
ProviderProtocol = Literal["openai", "deepseek", "gemini", "ollama"]
ApiKeyAction = Literal["keep", "replace", "clear"]
ProbeMode = Literal["models", "chat"]


def validate_api_key_action(action: ApiKeyAction | None, key: str) -> None:
    if action == "replace" and not key.strip():
        raise ValueError("替换密钥时必须填写新密钥。")
    if action in {"keep", "clear"} and key.strip():
        raise ValueError("保留或清除密钥时，请将密钥输入留空。")


class ContractRecordMixin:
    """Provides explicit dict conversion plus read-only mapping access for backward compatibility."""

    def to_dict(self) -> dict[str, Any]:
        raise NotImplementedError

    def __getitem__(self, key: str) -> Any:
        return self.to_dict()[key]

    def get(self, key: str, default: Any = None) -> Any:
        return self.to_dict().get(key, default)

    def __contains__(self, key: object) -> bool:
        return isinstance(key, str) and key in self.to_dict()

    def keys(self) -> Any:
        return self.to_dict().keys()

    def items(self) -> Any:
        return self.to_dict().items()

    def values(self) -> Any:
        return self.to_dict().values()


@dataclass(slots=True)
class ProviderPublic(ContractRecordMixin):
    """Public provider representation that NEVER carries plaintext api_key."""

    id: str
    name: str
    base_url: str
    models: list[str]
    is_enabled: bool = True
    has_key: bool = False
    masked_key: str = ""
    created_at: str = ""
    protocol: ProviderProtocol = "openai"

    def to_dict(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "name": self.name,
            "base_url": self.base_url,
            "protocol": self.protocol,
            "models": list(self.models),
            "is_enabled": self.is_enabled,
            "has_key": self.has_key,
            "masked_key": self.masked_key,
            "created_at": self.created_at,
        }


@dataclass(slots=True)
class ProviderConfig:
    """Internal LLM execution contract carrying endpoint and secret credentials."""

    id: str
    name: str
    base_url: str
    models: list[str] = field(default_factory=list)
    api_key: str = field(default="", repr=False)
    is_enabled: bool = True
    created_at: str = ""
    protocol: ProviderProtocol = "openai"

    @classmethod
    def coerce(cls, value: ProviderConfig | Mapping[str, Any]) -> ProviderConfig:
        if isinstance(value, ProviderConfig):
            return value
        return cls(
            id=str(value.get("id") or "custom"),
            name=str(value.get("name") or value.get("id") or "Custom"),
            base_url=str(value.get("base_url") or ""),
            models=[str(m) for m in (value.get("models") or [])],
            api_key=str(value.get("api_key") or ""),
            is_enabled=bool(value.get("is_enabled", True)),
            protocol=value.get("protocol") or "openai",
            created_at=str(value.get("created_at") or ""),
        )


@dataclass(slots=True)
class ProviderTestResult(ContractRecordMixin):
    ok: bool
    models: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {"ok": self.ok, "models": list(self.models)}


@dataclass(slots=True)
class ConversationRecord(ContractRecordMixin):
    id: str
    title: str
    active_provider_id: str = ""
    active_model: str = ""
    memory_enabled: bool = True
    active_skills: list[str] = field(default_factory=list)
    created_at: str = ""
    updated_at: str = ""
    space_id: str = "coding"
    preset_id: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "title": self.title,
            "active_provider_id": self.active_provider_id,
            "active_model": self.active_model,
            "memory_enabled": self.memory_enabled,
            "active_skills": list(self.active_skills),
            "created_at": self.created_at,
            "updated_at": self.updated_at,
            "space_id": self.space_id,
            "preset_id": self.preset_id,
        }


class _SpaceRecordMixin(ContractRecordMixin):
    __slots__ = ()

    def to_dict(self) -> dict[str, Any]:
        return {f.name: getattr(self, f.name) for f in fields(self) if not f.metadata.get("internal")}


EpisodeStatus = Literal["verbatim", "pending", "working", "compressed", "failed"]
NoteOrigin = Literal["manual", "auto"]
NoteStatus = Literal["active", "retracted", "archived"]
SuggestionAction = Literal["add", "replace", "remove"]
SuggestionStatus = Literal["pending", "accepted", "rejected", "stale"]


@dataclass(slots=True)
class SpaceRecord(_SpaceRecordMixin):
    id: str
    name: str
    description: str = ""
    allow_cross_session_recall: bool = True
    note_revision: int = 0
    recall_revision: int = 0
    created_at: str = ""
    updated_at: str = ""


@dataclass(slots=True)
class PresetRecord(_SpaceRecordMixin):
    id: str
    name: str
    space_id: str
    system_style: str = ""
    default_memory_enabled: bool = True
    is_builtin: bool = False
    created_at: str = ""


@dataclass(slots=True)
class EpisodeRecord(_SpaceRecordMixin):
    id: str
    space_id: str
    conversation_id: str
    turn_id: str
    title: str
    content: str
    user_message_id: str | None = None
    assistant_message_id: str | None = None
    is_verbatim: bool = True
    status: EpisodeStatus = "verbatim"
    error_message: str = ""
    embedding_blob: bytes | None = field(default=None, repr=False, metadata={"internal": True})
    vector_fingerprint: str = ""
    retracted: bool = False
    model_binding: dict[str, str] | None = field(default=None, repr=False, metadata={"internal": True})
    created_at: str = ""
    updated_at: str = ""


@dataclass(slots=True)
class NoteSectionRecord(_SpaceRecordMixin):
    id: str
    space_id: str
    heading: str
    content: str
    sort_order: int = 0
    is_pinned: bool = False
    origin: NoteOrigin = "manual"
    source_episode_id: str | None = None
    source_quote: str = ""
    version: int = 1
    previous_content: str | None = None
    status: NoteStatus = "active"
    created_at: str = ""
    updated_at: str = ""


@dataclass(slots=True)
class NoteSuggestionRecord(_SpaceRecordMixin):
    id: str
    space_id: str
    action: SuggestionAction
    source_episode_id: str | None = None
    target_section_id: str | None = None
    base_version: int = 0
    heading: str = ""
    proposed_content: str = ""
    source_quote: str = ""
    status: SuggestionStatus = "pending"
    created_at: str = ""
    updated_at: str = ""


@dataclass(slots=True)
class DocumentRecord(_SpaceRecordMixin):
    id: str
    space_id: str
    filename: str
    chunk_count: int = 0
    file_format: str = "md"
    doc_version: int = 1
    is_enabled: bool = True
    created_at: str = ""
    updated_at: str = ""


@dataclass(slots=True)
class DocumentChunkRecord(_SpaceRecordMixin):
    id: str
    document_id: str
    space_id: str
    chunk_index: int
    heading_path: str
    content: str
    embedding_blob: bytes | None = field(default=None, repr=False, metadata={"internal": True})
    vector_fingerprint: str = ""


@dataclass(slots=True)
class AttachmentRecord(ContractRecordMixin):
    """Public metadata for a locally persisted image attachment."""

    id: str
    conversation_id: str
    message_id: str
    filename: str
    mime_type: str
    size_bytes: int
    width: int = 0
    height: int = 0
    rel_path: str = ""
    created_at: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "conversation_id": self.conversation_id,
            "message_id": self.message_id,
            "filename": self.filename,
            "mime_type": self.mime_type,
            "size_bytes": self.size_bytes,
            "width": self.width,
            "height": self.height,
            "url": f"/api/attachments/{self.id}",
            "created_at": self.created_at,
        }


@dataclass(slots=True)
class MessageRecord(ContractRecordMixin):
    id: str
    conversation_id: str
    role: MessageRole
    content: str
    model_used: str | None = None
    tool_calls: list[dict[str, Any]] = field(default_factory=list)
    memory_refs: list[dict[str, Any]] = field(default_factory=list)
    memory_events: list[dict[str, Any]] = field(default_factory=list)
    created_at: str = ""
    memory_allowed: bool | None = None
    turn_id: str | None = None
    delivery_status: Literal["complete", "failed", "cancelled", "pending"] = "complete"
    postprocess_errors: dict[str, str] = field(default_factory=dict)
    attachments: list[AttachmentRecord] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "conversation_id": self.conversation_id,
            "role": self.role,
            "content": self.content,
            "model_used": self.model_used,
            "tool_calls": list(self.tool_calls),
            "memory_refs": list(self.memory_refs),
            "memory_events": list(self.memory_events),
            "memory_allowed": self.memory_allowed,
            "turn_id": self.turn_id,
            "delivery_status": self.delivery_status,
            "postprocess_errors": dict(self.postprocess_errors),
            "created_at": self.created_at,
            "attachments": [a.to_dict() if hasattr(a, "to_dict") else a for a in self.attachments],
        }


@dataclass(slots=True)
class MemoryRecord(ContractRecordMixin):
    id: str
    layer: MemoryLayer
    category: str
    content: str
    source_message_id: str | None = None
    source_quote: str | None = None
    confidence: float = 1.0
    is_pinned: bool = False
    is_enabled: bool = True
    status: MemoryStatus = "active"
    replaced_by_id: str | None = None
    created_at: str = ""
    updated_at: str = ""
    score: float | None = None
    recall_origin: Literal['unreviewed', 'manual', 'message'] = 'unreviewed'
    embedding_blob: bytes | None = field(default=None, repr=False)

    def to_dict(self) -> dict[str, Any]:
        data: dict[str, Any] = {
            "id": self.id,
            "layer": self.layer,
            "category": self.category,
            "content": self.content,
            "source_message_id": self.source_message_id,
            "source_quote": self.source_quote,
            "confidence": round(float(self.confidence), 3),
            "is_pinned": self.is_pinned,
            "is_enabled": self.is_enabled,
            "status": self.status,
            "replaced_by_id": self.replaced_by_id,
            "recall_origin": self.recall_origin,
            "created_at": self.created_at,
            "updated_at": self.updated_at,
        }
        if self.score is not None:
            data["score"] = round(float(self.score), 4)
        return data

    def without_blob(self, score: float | None = None) -> MemoryRecord:
        return MemoryRecord(
            id=self.id,
            layer=self.layer,
            category=self.category,
            content=self.content,
            source_message_id=self.source_message_id,
            source_quote=self.source_quote,
            confidence=self.confidence,
            is_pinned=self.is_pinned,
            is_enabled=self.is_enabled,
            status=self.status,
            replaced_by_id=self.replaced_by_id,
            recall_origin=self.recall_origin,
            created_at=self.created_at,
            updated_at=self.updated_at,
            score=score if score is not None else self.score,
            embedding_blob=None,
        )

    @classmethod
    def coerce(cls, item: MemoryRecord | Mapping[str, Any]) -> MemoryRecord:
        if isinstance(item, MemoryRecord):
            return item
        layer_val = str(item.get("layer") or "episodic")
        layer: MemoryLayer = "profile" if layer_val == "profile" else "episodic"
        status_val = str(item.get("status") or "active")
        status: MemoryStatus = "archived" if status_val == "archived" else "active"
        raw_score = item.get("score")
        return cls(
            id=str(item["id"]),
            layer=layer,
            category=str(item.get("category") or "general"),
            content=str(item.get("content") or ""),
            source_message_id=item.get("source_message_id"),
            source_quote=item.get("source_quote"),
            confidence=float(item.get("confidence", 1.0)),
            is_pinned=bool(item.get("is_pinned", False)),
            is_enabled=bool(item.get("is_enabled", True)),
            status=status,
            replaced_by_id=item.get("replaced_by_id"),
            recall_origin=item.get("recall_origin", "unreviewed"),
            created_at=str(item.get("created_at") or ""),
            updated_at=str(item.get("updated_at") or ""),
            score=float(raw_score) if raw_score is not None else None,
            embedding_blob=item.get("embedding_blob"),
        )


@dataclass(slots=True)
class SessionSummaryRecord(ContractRecordMixin):
    id: str
    conversation_id: str
    summary_text: str
    key_topics: list[str] = field(default_factory=list)
    covered_until_msg_id: str | None = None
    updated_at: str = ""
    embedding_blob: bytes | None = field(default=None, repr=False)
    trusted: bool = False

    def to_dict(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "conversation_id": self.conversation_id,
            "summary_text": self.summary_text,
            "key_topics": list(self.key_topics),
            "covered_until_msg_id": self.covered_until_msg_id,
            "trusted": self.trusted,
            "updated_at": self.updated_at,
        }


@dataclass(slots=True)
class GateResult:
    """Output contract of MemoryGateClassifier."""

    label: GateLabel
    confidence: float
    probs: dict[str, float]


@dataclass(slots=True)
class ExtractionDecision(ContractRecordMixin):
    """Structured ADD / UPDATE / NONE decision produced for MemoryPipeline."""

    action: ExtractionAction
    layer: MemoryLayer = "episodic"
    category: str = "general"
    content: str = ""
    target_id: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "action": self.action,
            "layer": self.layer,
            "category": self.category,
            "content": self.content,
            "target_id": self.target_id,
        }

    @classmethod
    def coerce(cls, raw: ExtractionDecision | Mapping[str, Any], default_layer: GateLabel = "episodic") -> ExtractionDecision:
        if isinstance(raw, ExtractionDecision):
            return raw
        raw_action = str(raw.get("action") or "NONE").upper()
        action: ExtractionAction = raw_action if raw_action in {"ADD", "UPDATE", "NONE"} else "NONE"  # type: ignore[assignment]
        raw_layer = str(raw.get("layer") or default_layer)
        layer: MemoryLayer = "profile" if raw_layer == "profile" else "episodic"
        target_raw = raw.get("target_id")
        return cls(
            action=action,
            layer=layer,
            category=str(raw.get("category") or "general").strip() or "general",
            content=str(raw.get("content") or "").strip(),
            target_id=str(target_raw).strip() if target_raw else None,
        )


@dataclass(slots=True)
class SummaryDraft(ContractRecordMixin):
    summary_text: str
    key_topics: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {"summary_text": self.summary_text, "key_topics": list(self.key_topics)}


@dataclass(slots=True)
class MemoryUpdateEvent(ContractRecordMixin):
    action: Literal["ADD", "UPDATE"]
    gate_label: str
    memory: MemoryRecord

    def to_dict(self) -> dict[str, Any]:
        return {
            "action": self.action,
            "gate_label": self.gate_label,
            "memory": self.memory.to_dict(),
        }


@dataclass(slots=True)
class RetrievedContext:
    """Pre-turn recalled context assembled by MemoryPipeline."""

    system_prompt: str
    items: list[MemoryRecord] = field(default_factory=list)
    summary: SessionSummaryRecord | None = None
    # 同一份引用既发送给界面又保存到消息；不为常驻画像虚构匹配分数。
    references: list[dict[str, Any]] = field(default_factory=list)

    def items_as_dicts(self) -> list[dict[str, Any]]:
        return list(self.references)

    def __iter__(self) -> Iterator[Any]:
        """Supports legacy 2-tuple unpacking: `sys_prompt, refs = pipeline.prepare_context(...)`."""
        yield self.system_prompt
        yield self.items_as_dicts()


@dataclass(slots=True)
class SkillMeta(ContractRecordMixin):
    name: str
    description: str
    path: str = ""

    def to_dict(self) -> dict[str, str]:
        return {"name": self.name, "description": self.description, "path": self.path}


@dataclass(slots=True)
class ToolSpec:
    name: str
    description: str
    parameters: dict[str, Any]

    def to_openai_schema(self) -> dict[str, Any]:
        return {
            "type": "function",
            "function": {
                "name": self.name,
                "description": self.description,
                "parameters": self.parameters,
            },
        }


@dataclass(slots=True)
class ToolCallRequest:
    """Accumulated OpenAI-compatible tool call emitted by an LLM turn."""

    call_id: str
    name: str
    arguments_json: str = "{}"


@dataclass(slots=True)
class ToolCallEvent(ContractRecordMixin):
    """SSE & persistence contract for tool execution status updates."""

    call_id: str
    name: str
    status: ToolCallStatus
    result_preview: str = ""
    arguments: dict[str, Any] | str | None = None

    def to_dict(self) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "call_id": self.call_id,
            "name": self.name,
            "status": self.status,
            "result_preview": self.result_preview,
            "result": self.result_preview,
        }
        if self.arguments is not None:
            payload["arguments"] = self.arguments
        return payload


@dataclass(slots=True)
class ToolExecutionContext:
    """Request-scoped execution context enforced across built-in tools."""

    conversation_id: str = ""
    memory_enabled: bool = True
    source_message_id: str | None = None
    created_memory_events: list[MemoryUpdateEvent] = field(default_factory=list)
    memory_handled: bool = False


@dataclass(slots=True)
class LLMStreamChunk:
    """Normalized streaming event yielded by MultiProviderClient."""

    text_delta: str = ""
    tool_calls: list[ToolCallRequest] = field(default_factory=list)
    finish_reason: str | None = None
    reasoning_delta: str = ""


@dataclass(slots=True)
class AgentStreamEvent:
    """Event emitted by AgentRunner during a bounded multi-step turn."""

    kind: Literal["text_delta", "reasoning_delta", "tool_call"]
    text_delta: str = ""
    reasoning_delta: str = ""
    tool_call: ToolCallEvent | None = None


# ---- Architectural Boundary Protocols ----


@runtime_checkable
class EmbedderPort(Protocol):
    def encode(self, text: str, is_query: bool = False) -> np.ndarray: ...
    def to_blob(self, vec: np.ndarray) -> bytes: ...
    def from_blob(self, blob: bytes) -> np.ndarray: ...
    def rank_texts(
        self, query: str, documents: list[tuple[str, str, bytes | None]], top_k: int, threshold: float,
    ) -> list[tuple[str, float]]: ...
    def retrieve(
        self,
        query: str,
        memories: list[MemoryRecord] | list[dict[str, Any]],
        top_k: int = 5,
        threshold: float = 0.15,
    ) -> list[MemoryRecord]: ...


@runtime_checkable
class MemoryGatePort(Protocol):
    def predict(self, text: str) -> GateResult: ...


@runtime_checkable
class LLMClientPort(Protocol):
    def test_connection(self, base_url: str, api_key: str = "", *, probe_mode: ProbeMode = "models",
                        model: str | None = None) -> ProviderTestResult: ...
    def stream_chat_events(
        self,
        provider: ProviderConfig | Mapping[str, Any],
        model: str,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]] | None = None,
    ) -> Iterator[LLMStreamChunk]: ...
    def extract_memory_decision(
        self,
        provider: ProviderConfig | Mapping[str, Any],
        model: str,
        user_text: str,
        gate_label: GateLabel,
        similar_memories: list[MemoryRecord] | list[dict[str, Any]],
    ) -> ExtractionDecision: ...
    def summarize_messages(
        self,
        provider: ProviderConfig | Mapping[str, Any],
        model: str,
        prev_summary: str | None,
        messages: list[MessageRecord] | list[dict[str, Any]],
    ) -> SummaryDraft: ...


@runtime_checkable
class SkillCatalogPort(Protocol):
    def list_skills(self) -> list[SkillMeta]: ...
    def load_skill_body(self, name: str) -> str | None: ...


@runtime_checkable
class ToolExecutorPort(Protocol):
    def list_schemas(self) -> list[dict[str, Any]]: ...
    def execute(
        self,
        name: str,
        args: dict[str, Any],
        context: ToolExecutionContext | None = None,
    ) -> dict[str, Any]: ...
