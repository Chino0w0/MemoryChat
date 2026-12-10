"""摘要与记忆卡共用检索器，不把历史会话当成用户的个人事实。"""
from collections.abc import Iterable
from typing import Literal

from contracts import EmbedderPort, SessionSummaryRecord
from db.repository import Repository


def related_summaries(embedder: EmbedderPort, summaries: Iterable[SessionSummaryRecord], query: str,
                      threshold: float, limit: int = 2) -> list[tuple[SessionSummaryRecord, float]]:
    trusted = {s.id: s for s in summaries if s.trusted and s.summary_text.strip()}
    docs = [(s.id, s.summary_text, s.embedding_blob) for s in trusted.values()]
    if not docs or not query.strip():
        return []
    return [(trusted[sid], score) for sid, score in embedder.rank_texts(query, docs, limit, threshold)]


def summary_reference(repo: Repository, summary: SessionSummaryRecord,
                      kind: Literal['current_summary', 'history_summary'], score: float | None = None) -> dict:
    conv = repo.get_conversation(summary.conversation_id)
    ref = {'id': summary.id, 'source_kind': kind, 'content': summary.summary_text,
           'conversation_id': summary.conversation_id}
    if conv:
        ref['conversation_title'] = conv.title
    if score is not None:
        ref['score'] = score
    return ref
