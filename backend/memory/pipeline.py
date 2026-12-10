from __future__ import annotations

from _thread import LockType
from collections.abc import Mapping
from threading import Lock
from typing import Any
from weakref import WeakValueDictionary

from contracts import (
    EmbedderPort, LLMClientPort, MemoryGatePort, MemoryUpdateEvent, MessageRecord,
    ProviderConfig, RetrievedContext, SessionSummaryRecord,
)
from db.repository import Repository
from memory.recall import related_summaries, summary_reference
from security import PROMPT_BOUNDARY_INSTRUCTION, escape_prompt_boundaries, sanitize_label_token

BASE_SYSTEM_PROMPT = (
    '你是 MemoryChat 个人 AI 助手。仅在与当前问题有关时使用下方资料；'
    '没有对应记录时不要假装记得。如需说明来源，可引用本轮的 [R1] 等编号。\n\n' + PROMPT_BOUNDARY_INSTRUCTION
)


class MemoryPipeline:
    def __init__(self, repo: Repository, gate: MemoryGatePort | None, embedder: EmbedderPort,
                 llm: LLMClientPort, recent_window: int = 10, summary_batch_size: int = 8):
        if recent_window < 1 or summary_batch_size < 1:
            raise ValueError('最近消息窗口和摘要批次必须为正数')
        self.repo, self.gate, self.embedder, self.llm = repo, gate, embedder, llm
        self.recent_window, self.summary_batch_size = recent_window, summary_batch_size
        # 只串行同一聊天的摘要写入，慢模型不阻塞其他会话；闲置锁可回收。
        self._summary_locks: WeakValueDictionary[str, LockType] = WeakValueDictionary()
        self._lock_guard = Lock()

    def prepare_context(self, conversation_id: str, query: str, memory_enabled: bool = True,
                        top_k: int = 5, threshold: float = 0.20) -> RetrievedContext:
        ctx = RetrievedContext(system_prompt=BASE_SYSTEM_PROMPT)
        if not memory_enabled:
            return ctx

        cards = self.repo.list_injectable_memories(include_blob=True)
        # 沿用已有的 6 条常驻窗口，不为填满 Top-K 添加低相关条目。
        resident = [m for m in cards if m.layer == 'profile' or m.is_pinned][:6]
        episodic = [m for m in cards if m.layer == 'episodic' and not m.is_pinned]
        hits = self.embedder.retrieve(query=query, memories=episodic, top_k=top_k, threshold=threshold)
        groups: dict[str, list[str]] = {'user_profile': [], 'relevant_memories': [],
                                       'session_summary': [], 'recent_session_summaries': []}
        # 编号只在这次回答有效；模型不需要知道用户私下起的会话标题。
        def add_ref(ref: dict[str, Any], tag: str, line: str) -> None:
            label = f'R{len(ctx.references) + 1}'
            ctx.references.append({**ref, 'source_label': label})
            groups[tag].append(f'- [{label}] {line}')

        for card in [m.without_blob() for m in resident] + list(hits):
            ctx.items.append(card)
            kind = 'profile' if card.layer == 'profile' else ('pinned' if card.is_pinned else 'recall')
            ref = {**card.to_dict(), 'source_kind': kind}
            if card.source_message_id:
                source = self.repo.get_message(card.source_message_id)
                if source and source.memory_allowed is True:
                    ref['conversation_id'] = source.conversation_id
                    source_conv = self.repo.get_conversation(source.conversation_id)
                    if source_conv:
                        ref['conversation_title'] = source_conv.title
            tag = 'user_profile' if card.layer == 'profile' else 'relevant_memories'
            add_ref(ref, tag, f'[{sanitize_label_token(card.category)}] {escape_prompt_boundaries(card.content)}')

        ctx.summary = self.repo.get_trusted_summary(conversation_id)
        if ctx.summary and ctx.summary.summary_text.strip():
            add_ref(summary_reference(self.repo, ctx.summary, 'current_summary'), 'session_summary',
                    escape_prompt_boundaries(ctx.summary.summary_text))
        others = (s for s in self.repo.list_trusted_summaries(include_blob=True)
                  if s.conversation_id != conversation_id)
        for summary, score in related_summaries(self.embedder, others, query, threshold):
            ref = summary_reference(self.repo, summary, 'history_summary', score)
            add_ref(ref, 'recent_session_summaries', escape_prompt_boundaries(summary.summary_text))
        parts = [BASE_SYSTEM_PROMPT]
        for tag, lines in groups.items():
            if lines:
                parts.append(f'<{tag}>\n' + '\n'.join(lines) + f'\n</{tag}>')
        ctx.system_prompt = '\n\n'.join(parts)
        return ctx

    def prompt_history(self, conv_id: str, memory_enabled: bool, summary: SessionSummaryRecord | None) -> list[MessageRecord]:
        # 例：第 11 条消息不能凭空消失。等凑足一批做摘要前，暂留这段原文，最多多一个批次。
        limit = self.recent_window + (self.summary_batch_size if memory_enabled else 0)
        raw = self.repo.history_for_turn(conv_id, memory_enabled, limit=limit)
        if memory_enabled and summary and summary.covered_until_msg_id:
            for index, msg in enumerate(raw):
                if msg.id == summary.covered_until_msg_id:
                    return raw[index + 1:]
        return raw

    def process_turn(self, conversation_id: str, message_id: str | None, user_text: str,
                     provider: ProviderConfig | Mapping[str, Any], model: str,
                     memory_enabled: bool = True, role: str = 'user') -> MemoryUpdateEvent | None:
        if not memory_enabled or self.gate is None or role != 'user' or not message_id:
            return None
        saved = self.repo.get_message(message_id)
        # 以发送时的许可和已保存的原话为准，不让重试、改开关或另一个会话改变来源。
        if (saved is None or saved.conversation_id != conversation_id or saved.role != 'user'
                or saved.memory_allowed is not True or saved.delivery_status != 'complete'
                or saved.memory_events or not saved.content.strip() or saved.content != user_text):
            return None
        text = saved.content.strip()
        gate_res = self.gate.predict(text)
        if gate_res.label == 'skip':
            return None
        similar = self.embedder.retrieve(query=text, memories=self.repo.list_injectable_memories(include_blob=True),
                                         top_k=3, threshold=0.10)
        decision = self.llm.extract_memory_decision(provider=provider, model=model, user_text=text,
                                                     gate_label=gate_res.label, similar_memories=similar)
        if decision.action == 'NONE':
            return None
        if decision.action not in {'ADD', 'UPDATE'}:
            raise ValueError('未识别的整理决定，没有写入记忆。')
        content = decision.content.strip()
        if not content or len(content) > 500 or decision.layer not in {'profile', 'episodic'}:
            raise ValueError('整理结果不完整，未写入记忆。')
        fields = dict(layer=decision.layer, category=sanitize_label_token(decision.category), content=content,
                      source_message_id=saved.id, source_quote=text[:120], confidence=gate_res.confidence,
                      embedding_blob=self.embedder.to_blob(self.embedder.encode(content)),
                      is_pinned=decision.layer == 'profile')
        if decision.action == 'UPDATE':
            if not decision.target_id or decision.target_id not in {m.id for m in similar}:
                raise ValueError('整理模型没有指明本轮找到的旧记忆，未替换任何条目。')
            new_mem = self.repo.replace_memory(decision.target_id, **fields)
            if new_mem is None:
                raise ValueError('要替换的记忆已改变，保留原状。')
        else:
            new_mem = self.repo.add_memory(**fields)
        event = MemoryUpdateEvent(action=decision.action, gate_label=gate_res.label, memory=new_mem)
        self.repo.update_message_events(saved.id, [event])
        return event

    def maybe_update_summary(self, conversation_id: str, provider: ProviderConfig | Mapping[str, Any],
                             model: str) -> SessionSummaryRecord | None:
        with self._lock_guard:
            lock = self._summary_locks.get(conversation_id)
            if lock is None:
                lock = Lock()
                self._summary_locks[conversation_id] = lock
        with lock:
            previous = self.repo.get_summary(conversation_id)
            if previous and not previous.trusted:
                # 旧稿的来源不明：既不送给模型，也不为生成新稿覆盖它。
                return None
            batch = self.repo.next_summary_batch(conversation_id, previous.covered_until_msg_id if previous else None,
                                                 self.recent_window, self.summary_batch_size)
            if not batch or (previous and previous.covered_until_msg_id is None):
                return None
            draft = self.llm.summarize_messages(provider=provider, model=model, messages=batch,
                                                prev_summary=previous.summary_text if previous else None)
            return self.repo.upsert_summary(conversation_id, draft.summary_text, draft.key_topics, batch[-1].id,
                                            self.embedder.to_blob(self.embedder.encode(draft.summary_text)), trusted=True)
