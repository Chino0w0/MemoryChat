from __future__ import annotations

from fastapi import APIRouter

from agent.runner import AgentRunner
from agent.skills import SkillLoader
from agent.tools import ToolRegistry
from db.attachments_store import AttachmentStore
from db.repository import Repository
from jobs.organizer_queue import OrganizerQueue
from llm.provider import MultiProviderClient
from memory.context_builder import ContextBuilder
from memory.hybrid_index import SpaceHybridIndex
from memory.pipeline import MemoryPipeline
from memory.turn_organizer import TurnOrganizer
from ml.embedder import MemoryEmbedder
from ml.gate_service import GateService
from stream_lifecycle import FinalizerPool

from .backup import build_backup_router
from .chat import build_chat_router
from .conversations import build_conversations_router
from .documents import build_documents_router
from .health import build_health_router
from .memories import build_memories_router
from .providers import build_providers_router
from .spaces import build_spaces_router


def build_api_router(
    repo: Repository,
    embedder: MemoryEmbedder,
    llm: MultiProviderClient,
    pipeline: MemoryPipeline,
    runner: AgentRunner,
    skills: SkillLoader,
    tools: ToolRegistry,
    finalizers: FinalizerPool,
    *,
    hybrid_index: SpaceHybridIndex | None = None,
    gate_service: GateService | None = None,
    context_builder: ContextBuilder | None = None,
    turn_organizer: TurnOrganizer | None = None,
    organizer_queue: OrganizerQueue | None = None,
    attachment_store: AttachmentStore | None = None,
) -> APIRouter:
    router = APIRouter(prefix="/api")
    router.include_router(build_backup_router(repo, attachment_store))
    router.include_router(build_health_router(repo, embedder, pipeline, gate_service=gate_service))
    router.include_router(build_providers_router(repo, llm))
    if attachment_store is not None:
        from .attachments import build_attachments_router

        router.include_router(build_attachments_router(attachment_store, repo))
    router.include_router(build_conversations_router(
        repo,
        attachment_store,
        hybrid_index=hybrid_index,
        context_builder=context_builder,
    ))
    router.include_router(build_memories_router(repo, embedder))
    router.include_router(build_spaces_router(
        repo,
        hybrid_index,
        trigger_organize=organizer_queue.enqueue_space if organizer_queue is not None else None,
    ))
    router.include_router(build_documents_router(repo, hybrid_index))
    router.include_router(build_chat_router(
        repo,
        pipeline,
        runner,
        skills,
        tools,
        finalizers,
        context_builder=context_builder,
        turn_organizer=turn_organizer,
        organizer_queue=organizer_queue,
        attachment_store=attachment_store,
    ))
    return router
