from __future__ import annotations

from .connection import PrivacySchemaError, SchemaStatus, detect_schema
from .repos.conversations_repo import ConversationsRepo, DeliveryStatus
from .repos.documents_repo import DocumentsRepo
from .repos.episodes_repo import EpisodesRepo
from .repos.memories_repo import MemoriesRepo
from .repos.notes_repo import NoteConflictError, NotesRepo
from .repos.providers_repo import ProvidersRepo
from .repos.spaces_repo import SpacesRepo

__all__ = ["DeliveryStatus", "NoteConflictError", "PrivacySchemaError", "Repository", "SchemaStatus", "detect_schema"]


class Repository(ProvidersRepo, ConversationsRepo, MemoriesRepo, SpacesRepo, EpisodesRepo, NotesRepo, DocumentsRepo):
    """Public facade for conversation, memory, and space persistence."""
