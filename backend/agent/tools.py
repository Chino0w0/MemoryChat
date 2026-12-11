from __future__ import annotations

import inspect
from typing import Any, Callable

from contracts import (
    EmbedderPort,
    MemoryUpdateEvent,
    SkillCatalogPort,
    ToolExecutionContext,
    ToolSpec,
)
from db.repository import Repository
from memory.recall import related_summaries
from security import (
    SkillSecurityError,
    escape_prompt_boundaries,
    sanitize_label_token,
)

ToolHandler = Callable[..., dict[str, Any]]


class ToolRegistry:
    """Extensible registry for built-in scoped memory/skill tools and external tools."""

    def __init__(self) -> None:
        self._specs: dict[str, ToolSpec] = {}
        self._handlers: dict[str, ToolHandler] = {}
        self._accepts_context: dict[str, bool] = {}

    def register(
        self,
        name: str,
        description: str,
        parameters: dict[str, Any],
        handler: ToolHandler,
    ) -> None:
        self._specs[name] = ToolSpec(name=name, description=description, parameters=parameters)
        self._handlers[name] = handler
        sig = inspect.signature(handler)
        params = list(sig.parameters.values())
        accepts_ctx = len(params) >= 2 or any(
            p.kind in (inspect.Parameter.VAR_POSITIONAL, inspect.Parameter.VAR_KEYWORD) for p in params
        )
        self._accepts_context[name] = accepts_ctx

    def list_schemas(self) -> list[dict[str, Any]]:
        return [spec.to_openai_schema() for spec in self._specs.values()]

    def has_tool(self, name: str) -> bool:
        return name in self._handlers

    def execute(
        self,
        name: str,
        args: dict[str, Any],
        context: ToolExecutionContext | None = None,
    ) -> dict[str, Any]:
        if name not in self._handlers:
            raise KeyError(f"Unregistered tool: {name}")
        safe_args = args if isinstance(args, dict) else {}
        if name.startswith("memory_") and context is None:
            return {"ok": False, "message": "没有本轮的记忆许可，未执行。"}
        ctx = context or ToolExecutionContext()
        handler = self._handlers[name]
        if self._accepts_context.get(name, False):
            return handler(safe_args, ctx)
        return handler(safe_args)


def build_default_tool_registry(
    repo: Repository,
    embedder: EmbedderPort,
    skills: SkillCatalogPort,
) -> ToolRegistry:
    """Register the 4 built-in scoped tools: memory_search, memory_upsert, memory_forget, load_skill."""
    registry = ToolRegistry()

    def _memory_search(args: dict[str, Any], ctx: ToolExecutionContext) -> dict[str, Any]:
        if not ctx.memory_enabled:
            return {
                "ok": False,
                "items": [],
                "summaries": [],
                "message": "当前会话处于无痕模式，已禁止读取个人记忆。",
            }
        query = str(args.get("query") or "").strip()[:300]
        if not query:
            return {"ok": False, "items": [], "summaries": [], "message": "检索关键词不能为空。"}
        raw_limit = args.get("limit", 5)
        try:
            limit = max(1, min(10, int(raw_limit)))
        except (TypeError, ValueError):
            limit = 5

        conv = repo.get_conversation(ctx.conversation_id) if ctx.conversation_id else None
        space = repo.get_space(conv.space_id) if conv and conv.space_id else None

        injectable = repo.list_injectable_memories(include_blob=True)
        trusted_summaries = repo.list_trusted_summaries(include_blob=True)
        if space is not None and conv is not None:
            source_ids = {m.source_message_id for m in injectable if m.source_message_id}
            source_messages = repo.get_messages_by_ids(source_ids) if source_ids else {}
            if not space.allow_cross_session_recall:
                injectable = [m for m in injectable
                              if m.source_message_id in source_messages
                              and source_messages[m.source_message_id].conversation_id == conv.id]
                trusted_summaries = [s for s in trusted_summaries if s.conversation_id == conv.id]
            else:
                injectable = [m for m in injectable
                              if m.source_message_id is None
                              or (m.source_message_id in source_messages
                                  and (source_conv := repo.get_conversation(
                                      source_messages[m.source_message_id].conversation_id
                                  )) is not None
                                  and source_conv.space_id == conv.space_id)]
                summary_conv_ids = {s.conversation_id for s in trusted_summaries}
                summary_convs = {c.id: c for c in repo.list_conversations() if c.id in summary_conv_ids}
                trusted_summaries = [s for s in trusted_summaries
                                     if (summary_conv := summary_convs.get(s.conversation_id)) is not None
                                     and summary_conv.space_id == conv.space_id]

        hits = embedder.retrieve(query=query, memories=injectable, top_k=limit, threshold=0.10)
        items = [
            {
                "id": m.id,
                "layer": m.layer,
                "category": m.category,
                "content": escape_prompt_boundaries(m.content),
                "score": m.score,
            }
            for m in hits
        ]

        summaries = [
            {'conversation_id': s.conversation_id, 'summary_text': escape_prompt_boundaries(s.summary_text),
             'key_topics': [escape_prompt_boundaries(t) for t in s.key_topics], 'score': score}
            for s, score in related_summaries(embedder, trusted_summaries, query, 0.10)
        ]

        return {"ok": True, "count": len(items), "items": items, "summaries": summaries}

    def _has_user_source(ctx: ToolExecutionContext) -> bool:
        source = repo.get_message(ctx.source_message_id) if ctx.source_message_id else None
        return bool(source and source.role == 'user' and source.conversation_id == ctx.conversation_id
                    and source.memory_allowed is True and source.delivery_status in {'pending', 'complete'})

    def _memory_upsert(args: dict[str, Any], ctx: ToolExecutionContext) -> dict[str, Any]:
        if not ctx.memory_enabled:
            return {
                "ok": False,
                "message": "当前会话处于无痕模式，禁止写入个人记忆。",
            }
        ctx.memory_handled = True
        if not _has_user_source(ctx):
            return {'ok': False, 'message': '缺少有许可的原消息，没有写入记忆。'}
        layer = args.get('layer')
        content = str(args.get('content') or '').strip()
        if layer not in {'profile', 'episodic'} or not content or len(content) > 500:
            return {'ok': False, 'message': '没有清楚、完整的记忆内容，本次未写入。'}
        category = sanitize_label_token(str(args.get('category') or 'general'))
        replace_id = str(args.get('replace_id') or '').strip()
        fields = dict(layer=layer, category=category, content=content, source_message_id=ctx.source_message_id,
                      confidence=1.0, embedding_blob=embedder.to_blob(embedder.encode(content)), is_pinned=layer == 'profile')
        if replace_id:
            created = repo.replace_memory(replace_id, **fields)
            if not created:
                return {'ok': False, 'message': '未找到可替换的已启用记忆，原记录保持不变。'}
        else:
            created = repo.add_memory(**fields)
        action_literal = 'UPDATE' if replace_id else 'ADD'

        ctx.created_memory_events.append(
            MemoryUpdateEvent(
                action="UPDATE" if action_literal == "UPDATE" else "ADD",
                gate_label=layer,
                memory=created,
            )
        )
        return {
            "ok": True,
            "action": action_literal,
            "state": 'pending' if created.status != 'active' else 'published',
            "message": '以本轮完成后的记忆回执为准；未确认前不要声称已经保存。',
            "memory": {
                "id": created.id,
                "layer": created.layer,
                "category": created.category,
                "content": escape_prompt_boundaries(created.content),
            },
        }

    def _memory_forget(args: dict[str, Any], ctx: ToolExecutionContext) -> dict[str, Any]:
        if not ctx.memory_enabled:
            return {
                "ok": False,
                "archived_ids": [],
                "message": "当前会话处于无痕模式，禁止修改个人记忆。",
            }
        ctx.memory_handled = True
        if not _has_user_source(ctx):
            return {'ok': False, 'archived_ids': [], 'message': '无法确认原消息的许可，没有更改记忆。'}
        target_key = str(args.get('keyword_or_id') or '').strip()[:200]
        if not target_key:
            return {'ok': False, 'archived_ids': [], 'message': '请说明要忘掉哪一条。'}
        direct = repo.get_injectable_memory(target_key)
        matches = [direct] if direct else [m for m in repo.list_injectable_memories(include_blob=False)
                                          if target_key.casefold() in m.content.casefold()]
        # 不凭语义接近批量遗忘；遇到两条相像的卡片，先请本人指明。
        if len(matches) != 1:
            return {'ok': False, 'archived_ids': [], 'message': '没有唯一匹配，未移除任何记忆。请用户确认具体条目。',
                    'candidates': [{'id': m.id, 'content': escape_prompt_boundaries(m.content)} for m in matches[:5]]}
        repo.archive_memory(matches[0].id)
        return {'ok': True, 'archived_count': 1, 'archived_ids': [matches[0].id]}

    def _load_skill(args: dict[str, Any], _ctx: ToolExecutionContext) -> dict[str, Any]:
        skill_name = str(args.get("skill_name") or "").strip()
        try:
            body = skills.load_skill_body(skill_name)
        except (SkillSecurityError, ValueError) as exc:
            return {"ok": False, "error": f"非法技能名称: {exc}"}
        if body is None:
            return {"ok": False, "error": f"未找到技能 '{skill_name}'"}
        return {
            "ok": True,
            "skill_name": skill_name,
            "instructions": escape_prompt_boundaries(body),
        }

    registry.register(
        name="memory_search",
        description="按关键词或语义深搜用户的个人记忆库与历史会话摘要。",
        parameters={
            "type": "object",
            "properties": {
                "query": {"type": "string", "description": "查询关键词或语义描述"},
                "limit": {"type": "integer", "minimum": 1, "maximum": 10, "default": 5},
            },
            "required": ["query"],
        },
        handler=_memory_search,
    )

    registry.register(
        name="memory_upsert",
        description="当用户明确要求记住某项个人背景、偏好或近期计划时，新增或更新个人记忆。",
        parameters={
            "type": "object",
            "properties": {
                "layer": {
                    "type": "string",
                    "enum": ["profile", "episodic"],
                    "description": "profile 表示长期稳定画像/偏好，episodic 表示近期事项/日常事实",
                },
                "category": {
                    "type": "string",
                    "description": "分类标签，如 identity、preference、habit、project",
                },
                "content": {
                    "type": "string",
                    "description": "精炼后的第三人称个人记忆陈述",
                },
                "replace_id": {
                    "type": "string",
                    "description": "可选：若更新替代已有旧记忆，传入旧记忆 ID",
                },
            },
            "required": ["layer", "content"],
        },
        handler=_memory_upsert,
    )

    registry.register(
        name="memory_forget",
        description="当用户明确要求忘掉或删除某条先前记忆时，将匹配的记忆软归档停用。",
        parameters={
            "type": "object",
            "properties": {
                "keyword_or_id": {
                    "type": "string",
                    "description": "要遗忘的记忆 ID（如 mem_xxx）或匹配的关键词短语",
                },
            },
            "required": ["keyword_or_id"],
        },
        handler=_memory_forget,
    )

    registry.register(
        name="load_skill",
        description="按需读取 <available_skills> 中指定技能的完整 SKILL.md 行动指南。",
        parameters={
            "type": "object",
            "properties": {
                "skill_name": {
                    "type": "string",
                    "description": "技能名称（如 persona-onboarding、context-summarizer、study-planner）",
                },
            },
            "required": ["skill_name"],
        },
        handler=_load_skill,
    )

    return registry
