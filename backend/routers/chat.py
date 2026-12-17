from __future__ import annotations

from collections.abc import Callable, Generator
from concurrent.futures import Future
from contextlib import nullcontext
import json
import logging
from typing import Any, Literal
from uuid import uuid4

from fastapi import APIRouter, HTTPException
from fastapi.responses import StreamingResponse

from agent.runner import AgentRunner
from agent.skills import SkillLoader
from agent.tools import ToolRegistry
from contracts import EpisodeRecord, ProviderConfig, ToolCallEvent, ToolExecutionContext
from db.attachments_store import AttachmentStore
from db.repository import PrivacySchemaError, Repository
from jobs.organizer_queue import OrganizerQueue
from llm.provider import normalize_base_url
from memory.context_builder import TONE_STYLE_PREFIX, BuiltContext, ContextBuilder, _safe_text
from memory.pipeline import MemoryPipeline
from memory.turn_organizer import TurnOrganizer
from security import escape_prompt_boundaries, redact_secrets, sanitize_label_token
from stream_lifecycle import FinalizerPool, FinalizersBusy, TurnResponse

from .schemas import ChatStreamRequest

log = logging.getLogger(__name__)


def _sse_frame(event: str, data: dict[str, Any]) -> str:
    return f"event: {event}\ndata: {json.dumps(data, ensure_ascii=False)}\n\n"


def _merge_space_and_legacy_context(
    repo: Repository,
    built: BuiltContext,
    legacy: Any,
    space_id: str,
) -> tuple[str, list[dict[str, Any]]]:
    """Keep space-scoped context while adding legacy memory cards and summaries."""
    refs = list(built.references)
    groups: dict[str, list[str]] = {
        "user_profile": [],
        "relevant_memories": [],
        "session_summary": [],
        "recent_session_summaries": [],
    }
    for source_ref in legacy.references:
        kind = source_ref.get("source_kind")
        if kind == "current_summary":
            # ContextBuilder already owns the current summary and its cursor.
            if built.summary is not None:
                continue
            tag = "session_summary"
        elif kind == "history_summary":
            tag = "recent_session_summaries"
        elif kind == "profile":
            tag = "user_profile"
        elif kind in {"pinned", "recall"}:
            tag = "relevant_memories"
        else:
            continue

        conversation_id = source_ref.get("conversation_id")
        if conversation_id:
            source_conv = repo.get_conversation(conversation_id)
            if source_conv is None or (space_id and source_conv.space_id != space_id):
                continue

        label = f"R{len(refs) + 1}"
        refs.append({**source_ref, "source_label": label})
        content = escape_prompt_boundaries(str(source_ref.get("content") or ""))
        if tag in {"user_profile", "relevant_memories"}:
            category = sanitize_label_token(str(source_ref.get("category") or "general"))
            groups[tag].append(f"- [{label}] [{category}] {content}")
        else:
            groups[tag].append(f"- [{label}] {content}")

    parts = [built.system_prompt]
    for tag, lines in groups.items():
        if lines:
            parts.append(f"<{tag}>\n" + "\n".join(lines) + f"\n</{tag}>")
    return "\n\n".join(part for part in parts if part), refs


def _annotate_image_history(
    repo: Repository,
    conversation_id: str,
    memory_enabled: bool,
    history: list[dict[str, Any]],
    attachment_store: AttachmentStore | None,
) -> list[dict[str, Any]]:
    if not history or attachment_store is None:
        return history
    attachments_by_message = attachment_store.list_for_conversation(conversation_id)
    if not attachments_by_message:
        return history
    messages = [
        message for message in repo.list_messages(conversation_id)
        if message.role in {"user", "assistant"}
        and message.delivery_status == "complete"
        and message.memory_allowed is memory_enabled
    ]
    annotated: list[dict[str, Any]] = []
    cursor = 0
    for item in history:
        current = None
        for index in range(cursor, len(messages)):
            candidate = messages[index]
            if candidate.role != item.get("role"):
                continue
            content = str(item.get("content") or "")
            if candidate.content == content or (content and candidate.content.startswith(content)):
                current = candidate
                cursor = index + 1
                break
        updated = dict(item)
        if current is not None and current.role == "user":
            count = len(attachments_by_message.get(current.id, []))
            marker = f"[用户附带了 {count} 张图片]"
            if count and marker not in str(updated.get("content") or ""):
                updated["content"] = f"{updated.get('content', '')} {marker}".strip()
        annotated.append(updated)
    return annotated


def build_chat_router(
    repo: Repository,
    pipeline: MemoryPipeline,
    runner: AgentRunner,
    skills: SkillLoader,
    tools: ToolRegistry,
    finalizers: FinalizerPool,
    *,
    context_builder: ContextBuilder | None = None,
    turn_organizer: TurnOrganizer | None = None,
    organizer_queue: OrganizerQueue | None = None,
    attachment_store: AttachmentStore | None = None,
) -> APIRouter:
    router = APIRouter()

    # ---- Skills & Tool Schemas ----
    @router.get("/skills")
    def list_skills() -> list[dict[str, str]]:
        return [s.to_dict() for s in skills.list_skills()]

    @router.get("/tools")
    def list_tools() -> list[dict[str, Any]]:
        return tools.list_schemas()

    # ---- Streaming Chat ----
    @router.post("/chat/stream")
    def chat_stream(req: ChatStreamRequest) -> StreamingResponse:
        if repo.schema_status() != "current":
            raise PrivacySchemaError("聊天需要支持轮次隐私标记的数据库。")
        conv = repo.get_conversation(req.conversation_id)
        if not conv:
            raise HTTPException(status_code=404, detail="Conversation not found")

        user_image_data_urls: list[str] = []
        if req.attachment_ids:
            if attachment_store is None:
                raise HTTPException(status_code=400, detail="当前服务未启用图片附件。")
            try:
                attachment_records = attachment_store.validate_for_conversation(
                    req.attachment_ids, conv.id
                )
                for record in attachment_records:
                    data_url = attachment_store.to_data_url(record.id)
                    if data_url is None:
                        raise ValueError("附件文件不可读。")
                    user_image_data_urls.append(data_url)
            except ValueError:
                raise HTTPException(status_code=400, detail="附件不存在或不属于当前会话。") from None

        provider_id = (req.provider_id or "").strip() or conv.active_provider_id
        if not provider_id:
            enabled = [p for p in repo.list_providers() if p.is_enabled]
            if not enabled:
                raise HTTPException(status_code=400, detail="请先添加并启用聊天模型服务商。")
            provider_id = enabled[0].id
        provider_cfg = repo.get_provider_config(provider_id)
        if not provider_cfg:
            raise HTTPException(status_code=404, detail="聊天服务商不存在。")
        model = (req.model or "").strip() or conv.active_model or next(iter(provider_cfg.models), "")

        def check_model(cfg: ProviderConfig, selected: str, label: str):
            if not cfg.is_enabled:
                raise ValueError(f"{label}服务商已禁用。")
            if not selected or selected not in cfg.models:
                raise ValueError(f"{label}模型不在服务商的已配置列表中。")
            normalize_base_url(cfg.base_url)

        try:
            check_model(provider_cfg, model, "聊天")
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from None

        mem_enabled = req.memory_enabled if req.memory_enabled is not None else conv.memory_enabled
        active_skills = req.active_skills if req.active_skills is not None else conv.active_skills
        fixed_id = (req.worker_provider_id or "").strip()
        fixed_model = (req.worker_model or "").strip()
        worker_id, worker_model = (fixed_id, fixed_model) if fixed_id or fixed_model else (provider_id, model)
        worker_url: str | None = None
        worker_issue: str | None = None
        if mem_enabled:
            try:
                if bool(fixed_id) != bool(fixed_model):
                    raise ValueError("固定整理模型必须同时指定服务商和模型。")
                snapshot = repo.get_provider_config(worker_id) if fixed_id else provider_cfg
                if not snapshot:
                    raise ValueError("记忆整理服务商不存在，请重新选择。")
                check_model(snapshot, worker_model, "记忆整理")
                worker_url = snapshot.base_url
            except ValueError as exc:
                worker_issue = str(exc)

        def resolve_worker() -> tuple[ProviderConfig, str]:
            # 后台仅重验绑定；即使用户编辑同 ID 服务商，也不能把已发送轮次转向新地址。
            if worker_issue:
                raise ValueError(worker_issue)
            cfg = repo.get_provider_config(worker_id)
            if not cfg or cfg.base_url != worker_url:
                raise ValueError("记忆整理服务商已移除或地址已更改，本轮未发送。")
            check_model(cfg, worker_model, "记忆整理")
            return cfg, worker_model

        # Space context owns live history and scoped recall; the legacy pipeline still
        # contributes existing memory cards and trusted cross-session summaries.
        space = repo.get_space(conv.space_id) if mem_enabled and conv.space_id else None
        use_space_context = space is not None and context_builder is not None
        auto_mode = bool(use_space_context and req.auto_apply_notes)
        dynamic_user_context = ""
        if auto_mode:
            effective_preset_id = req.preset_id if req.preset_id is not None else conv.preset_id
            auto_instruction = (
                "记忆机制说明：当前已开启「关于我.md」自动学习；本轮对话结束后，后台会结合本地门控自动提炼用户证实的长期偏好、"
                "表达习惯、性格底色与边界并更新到「关于我.md」（用户可随时查看、编辑、撤销或按性格开关可读维度），"
                "无需用户每次都说“记住”。回答中如实说明即可，不要提前声称后台已完成写入。"
            )
            built = context_builder.build_context(
                conv.space_id,
                conv.id,
                req.content,
                memory_enabled=mem_enabled,
                preset_id=effective_preset_id,
                style_override=req.persona_style or "",
                tone_style=req.tone_style or "",
                excluded_note_ids=frozenset(req.excluded_note_ids or ()),
                recent_window=pipeline.recent_window,
                summary_batch_size=pipeline.summary_batch_size,
                top_k=req.top_k,
                exclude_history_episodes=True,
                split_dynamic_context=True,
                extra_static_instructions=auto_instruction,
            )
            system_prompt = built.system_prompt
            dynamic_user_context = built.dynamic_context
            refs = list(built.references)
            history = built.history
            retrieval_mode = built.retrieval_mode
            retrieval_latency_ms = built.retrieval_latency_ms
        elif use_space_context:
            legacy_ctx = pipeline.prepare_context(
                conversation_id=conv.id,
                query=req.content,
                memory_enabled=mem_enabled,
                top_k=req.top_k,
                threshold=req.threshold,
            )
            effective_preset_id = req.preset_id if req.preset_id is not None else conv.preset_id
            built = context_builder.build_context(
                conv.space_id,
                conv.id,
                req.content,
                memory_enabled=mem_enabled,
                preset_id=effective_preset_id,
                style_override=req.persona_style or "",
                tone_style=req.tone_style or "",
                excluded_note_ids=frozenset(req.excluded_note_ids or ()),
                recent_window=pipeline.recent_window,
                summary_batch_size=pipeline.summary_batch_size,
                top_k=req.top_k,
                exclude_history_episodes=False,
            )
            system_prompt, refs = _merge_space_and_legacy_context(repo, built, legacy_ctx, conv.space_id)
            history = built.history
            retrieval_mode = built.retrieval_mode
            retrieval_latency_ms = built.retrieval_latency_ms
        else:
            legacy_ctx = pipeline.prepare_context(
                conversation_id=conv.id,
                query=req.content,
                memory_enabled=mem_enabled,
                top_k=req.top_k,
                threshold=req.threshold,
            )
            history_rows = pipeline.prompt_history(conv.id, mem_enabled, legacy_ctx.summary)
            history = [
                {"role": message.role, "content": message.content}
                for message in history_rows
                if message.role in {"user", "assistant"}
            ]
            system_prompt = legacy_ctx.system_prompt
            if (req.tone_style or "").strip():
                system_prompt += f"\n\n{TONE_STYLE_PREFIX}" + _safe_text(req.tone_style.strip())
            refs = legacy_ctx.items_as_dicts()
            retrieval_mode = "none" if not mem_enabled else "legacy"
            retrieval_latency_ms = 0.0

        history = _annotate_image_history(
            repo, conv.id, mem_enabled, history, attachment_store
        )
        needs_title = mem_enabled and not history and conv.title == "新对话"
        turn_id = uuid4().hex
        user = repo.add_message(
            conversation_id=conv.id,
            role="user",
            content=req.content,
            memory_allowed=mem_enabled,
            turn_id=turn_id,
            delivery_status="pending",
        )
        if req.attachment_ids:
            try:
                attachment_store.bind_to_message(
                    req.attachment_ids,
                    conversation_id=conv.id,
                    message_id=user.id,
                )
            except Exception:
                repo.finish_turn(conv.id, turn_id, "failed")
                raise HTTPException(status_code=400, detail="附件不存在或不属于当前会话。") from None
        tool_ctx = ToolExecutionContext(
            conversation_id=conv.id,
            memory_enabled=mem_enabled,
            source_message_id=user.id,
        )
        ids = {"turn_id": turn_id, "source_message_id": user.id}
        calls: dict[str, ToolCallEvent] = {}
        parts: list[str] = []
        receipts: list[Future[str | None]] = []
        settled = False
        title_pending = False
        cleanup_status: Literal["cancelled", "failed"] = "cancelled"
        stored_receipts = 0
        check_publication = False
        assistant_id: str | None = None
        episode_record: EpisodeRecord | None = None
        queue_failure: FinalizersBusy | None = None

        def flush_tool_writes():
            nonlocal stored_receipts
            # 原消息保存工具候选及其来源；失败、取消或竞争落空由存储视图过滤。
            if len(tool_ctx.created_memory_events) != stored_receipts:
                repo.update_message_events(user.id, tool_ctx.created_memory_events)
                stored_receipts = len(tool_ctx.created_memory_events)

        def finish(status: Literal["complete", "failed", "cancelled"]):
            nonlocal settled, assistant_id, title_pending, check_publication, episode_record
            if settled:
                return
            flush_tool_writes()
            assistant_text = "".join(parts)
            if assistant_id is None:
                assistant = repo.add_message(
                    conversation_id=conv.id,
                    role="assistant",
                    content=assistant_text,
                    model_used=model,
                    tool_calls=list(calls.values()),
                    memory_refs=refs,
                    memory_allowed=mem_enabled,
                    turn_id=turn_id,
                    delivery_status="pending",
                )
                assistant_id = assistant.id
                ids["message_id"] = assistant.id

            episode_payload: dict[str, Any] | None = None
            if status == "complete" and mem_enabled and space is not None:
                episode_status = "pending"
                if not req.emit_synergy_events and len(req.content) + len(assistant_text) <= 700:
                    episode_status = "verbatim"
                att_count = len(req.attachment_ids)
                user_ep_text = (
                    f"{req.content} [附 {att_count} 张图片]" if req.content
                    else f"[附 {att_count} 张图片]"
                ) if att_count else req.content
                raw_title = " ".join(req.content.split()) or (
                    f"图片对话（{att_count}张）" if att_count else ""
                )
                episode_title = (raw_title[:60] + "…") if len(raw_title) > 60 else (raw_title or "完成的一轮")
                episode_payload = {
                    "title": episode_title,
                    "content": f"用户：{user_ep_text}\n助手：{assistant_text}",
                    "status": episode_status,
                    "model_binding": {
                        "provider_id": provider_cfg.id,
                        "model": model,
                        "protocol": provider_cfg.protocol,
                        "base_url": provider_cfg.base_url,
                        "auto_apply_notes": "true" if req.auto_apply_notes else "false",
                    },
                }

            if episode_payload is not None:
                if repo.commit_completed_turn(conv.id, turn_id, episode=episode_payload) != 2:
                    raise RuntimeError("无法确认本轮两条消息和经历已经提交。")
                episode_record = next(
                    (episode for episode in repo.list_episodes(conv.space_id, conv.id)
                     if episode.turn_id == turn_id),
                    None,
                )
                if episode_record is None:
                    raise RuntimeError("无法读取本轮已经登记的经历。")
            elif repo.finish_turn(conv.id, turn_id, status) != 2:
                raise RuntimeError("无法确认本轮两条消息已经提交。")

            settled = True
            title_pending = status == "complete" and needs_title
            check_publication = status == "complete" and bool(tool_ctx.created_memory_events)

        def apply_title():
            nonlocal title_pending
            if not title_pending:
                return
            title_pending = False
            try:
                repo.set_automatic_title(conv.id, req.content[:20] if req.content else "图片对话")
            except Exception:
                # 标题是辅助元数据，不得掩盖已提交正文的 done 或阻止整理。
                log.warning("Could not set automatic title for turn %s", turn_id)

        def cleanup():
            try:
                finish(cleanup_status)
            except Exception:
                # 例如会话刚被删除、磁盘不可写；不能伪造一次已成功的持久化。
                log.warning("Could not settle interrupted turn %s", turn_id)
            apply_title()
            take_queue_failure()
            tool_receipts()

        def error_frame(stage: Literal["memory", "summary"], exc: Exception, worker_key: str = "") -> str:
            # 所有整理失败（包括配置失效和队列满）统一归属已提交的助手消息。
            # 仅传阶段给存储层，不让上游原错、请求内容或凭据进入持久化提示。
            if assistant_id is not None:
                try:
                    repo.record_postprocess_error(assistant_id, stage)
                except Exception:
                    log.warning("Could not record %s failure for turn %s", stage, turn_id)
            detail = redact_secrets(str(exc), [provider_cfg.api_key, worker_key])
            return _sse_frame("memory_error", {**ids, "stage": stage, "message": detail or "记忆整理失败。"})

        def take_queue_failure() -> str | None:
            nonlocal queue_failure
            failure, queue_failure = queue_failure, None
            return error_frame("memory", failure) if failure is not None else None

        def schedule_finalizers() -> None:
            nonlocal queue_failure
            if not mem_enabled:
                return
            invalid_worker = False

            if req.emit_synergy_events and turn_organizer is not None and episode_record is not None:
                def run_synergy() -> str | None:
                    nonlocal invalid_worker
                    if invalid_worker:
                        return None
                    try:
                        worker_cfg, selected_model = resolve_worker()
                    except Exception as exc:
                        invalid_worker = True
                        return error_frame("memory", exc)

                    try:
                        outcome = turn_organizer.organize_turn(
                            episode_record, worker_cfg, selected_model, auto_apply_notes=req.auto_apply_notes,
                        )
                    except Exception as exc:
                        return error_frame("memory", exc, worker_cfg.api_key)

                    frames: list[str] = []
                    if outcome.gate_trace is not None:
                        episode_id = outcome.episode.id if outcome.episode is not None else episode_record.id
                        frames.append(_sse_frame("gate_trace", {
                            **ids,
                            "episode_id": episode_id,
                            **outcome.gate_trace.to_dict(),
                        }))
                    if outcome.episode is not None:
                        frames.append(_sse_frame("episode_updated", {
                            **ids,
                            "episode": outcome.episode.to_dict(),
                        }))
                    if outcome.suggestion is not None:
                        frames.append(_sse_frame("suggestion_created", {
                            **ids,
                            "suggestion": outcome.suggestion.to_dict(),
                        }))
                    if outcome.note is not None:
                        frames.append(_sse_frame("note_updated", {
                            **ids,
                            "note": outcome.note.to_dict(),
                        }))
                    if outcome.error_message:
                        safe_msg = redact_secrets(outcome.error_message, [provider_cfg.api_key, worker_cfg.api_key])
                        frames.append(_sse_frame("memory_error", {
                            **ids,
                            "stage": "memory",
                            "message": safe_msg or "记忆整理失败。",
                        }))

                    try:
                        summary = turn_organizer.maybe_roll_summary(conv.id, worker_cfg, selected_model)
                        if summary is not None:
                            frames.append(_sse_frame("summary_updated", {
                                **ids,
                                "summary": summary.to_dict(),
                            }))
                    except Exception as exc:
                        frames.append(error_frame("summary", exc, worker_cfg.api_key))
                    return "".join(frames) or None

                try:
                    receipts.extend(finalizers.submit([run_synergy]))
                except FinalizersBusy as exc:
                    queue_failure = exc
                return

            def stage(name: str, job: Callable[[ProviderConfig, str], Any]):
                def run() -> str | None:
                    nonlocal invalid_worker
                    if invalid_worker:
                        return None
                    try:
                        worker_cfg, selected_model = resolve_worker()
                    except Exception as exc:
                        invalid_worker = True
                        return error_frame(name, exc)
                    try:
                        result = job(worker_cfg, selected_model)
                        if result is None:
                            return None
                        body = result.to_dict()
                        if name == "summary":
                            return _sse_frame("summary_updated", {**ids, "summary": body})
                        return _sse_frame("memory_updated", {**ids, **body})
                    except Exception as exc:
                        return error_frame(name, exc, worker_cfg.api_key)
                return run

            stages = []
            if not tool_ctx.created_memory_events and not tool_ctx.memory_handled:
                stages.append(stage("memory", lambda worker_cfg, selected_model: pipeline.process_turn(
                    conversation_id=conv.id,
                    message_id=user.id,
                    user_text=req.content,
                    provider=worker_cfg,
                    model=selected_model,
                    memory_enabled=True,
                    role="user",
                )))
            stages.append(stage("summary", lambda worker_cfg, selected_model: pipeline.maybe_update_summary(
                conv.id,
                provider=worker_cfg,
                model=selected_model,
            )))
            try:
                receipts.extend(finalizers.submit(stages))
            except FinalizersBusy as exc:
                # 队列满同样先发送 done，不让诊断落库阻塞正文确认。
                queue_failure = exc

        def tool_receipts() -> list[str]:
            nonlocal check_publication
            if not check_publication:
                return []
            check_publication = False
            frames: list[str] = []
            unpublished = False
            for event in tool_ctx.created_memory_events:
                try:
                    published = repo.get_published_memory(event.memory.id)
                except Exception:
                    log.warning("Could not verify published memory for turn %s", turn_id)
                    published = None
                if published is None:
                    unpublished = True
                else:
                    # 工具创建时的记录只是候选，不能拿它充当最终入库快照。
                    frames.append(_sse_frame("memory_updated", {
                        **ids,
                        "action": event.action,
                        "gate_label": event.gate_label,
                        "memory": published.to_dict(),
                    }))
            if unpublished:
                frames.append(error_frame("memory", ValueError("部分记忆变更未能确认保存，请以记忆列表为准。")))
            return frames

        def generate() -> Generator[str, None, None]:
            nonlocal cleanup_status
            yield _sse_frame("memory_context", {
                **ids,
                "items": refs,
                "retrieval_mode": retrieval_mode,
                "retrieval_latency_ms": round(retrieval_latency_ms, 2),
                "space_id": conv.space_id,
            })
            foreground = (
                organizer_queue.foreground_turn(conv.id)
                if organizer_queue is not None else nullcontext()
            )
            try:
                with foreground:
                    for step in runner.run_turn(
                        provider=provider_cfg,
                        model=model,
                        system_prompt=system_prompt,
                        history=history,
                        user_content=req.content,
                        active_skills=active_skills,
                        tool_context=tool_ctx,
                        disable_legacy_memory_tools=auto_mode or (space is not None and not space.allow_cross_session_recall),
                        dynamic_user_context=dynamic_user_context,
                        user_image_data_urls=user_image_data_urls,
                    ):
                        if step.kind == "tool_call" and step.tool_call is not None:
                            call = step.tool_call
                            calls[call.call_id] = call
                            flush_tool_writes()
                            yield _sse_frame("tool_call", {**ids, **call.to_dict()})
                        elif step.kind == "reasoning_delta" and step.reasoning_delta:
                            yield _sse_frame("reasoning_delta", {**ids, "delta": step.reasoning_delta})
                        elif step.text_delta:
                            parts.append(step.text_delta)
                            yield _sse_frame("text_delta", {**ids, "delta": step.text_delta})
                if not any(part.strip() for part in parts):
                    raise ValueError("模型未返回可显示的文本。")
            except Exception as exc:
                cleanup_status = "failed"
                cleanup()
                detail = redact_secrets(str(exc), [provider_cfg.api_key])
                yield _sse_frame("error", {**ids, "message": f"调用模型失败：{detail}"})
                return

            try:
                finish("complete")
            except Exception:
                cleanup_status = "failed"
                cleanup()
                yield _sse_frame("error", {**ids, "message": "未能确认回复已保存，本轮未启动记忆整理。"})
                return
            # done 交给网络前，将整理交给有界线程池，之后断流不再取消已提交的轮次。
            schedule_finalizers()
            yield _sse_frame("done", {**ids, "model": model})
            apply_title()
            yield from tool_receipts()
            failure = take_queue_failure()
            if failure:
                yield failure

        return TurnResponse(generate(), cleanup, receipts)

    return router
