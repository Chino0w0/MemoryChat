from __future__ import annotations

from contextlib import asynccontextmanager
from functools import lru_cache
import os
from pathlib import Path
import sys

BACKEND_ROOT = Path(__file__).resolve().parent
if str(BACKEND_ROOT) not in sys.path:
    sys.path.insert(0, str(BACKEND_ROOT))

import anyio  # noqa: E402
import httpx  # noqa: E402
from fastapi import FastAPI, Request  # noqa: E402
from fastapi.exceptions import RequestValidationError  # noqa: E402
from fastapi.responses import JSONResponse  # noqa: E402
from fastapi.middleware.cors import CORSMiddleware  # noqa: E402

from agent.runner import AgentRunner  # noqa: E402
from agent.skills import SkillLoader  # noqa: E402
from agent.tools import build_default_tool_registry  # noqa: E402
from db.attachments_store import AttachmentStore  # noqa: E402
from db.repository import PrivacySchemaError, Repository  # noqa: E402
from jobs.organizer_queue import OrganizerQueue  # noqa: E402
from llm.provider import MultiProviderClient  # noqa: E402
from llm.structured import StructuredLLMCaller  # noqa: E402
from memory.context_builder import ContextBuilder  # noqa: E402
from memory.hybrid_index import SpaceHybridIndex  # noqa: E402
from memory.pipeline import MemoryPipeline  # noqa: E402
from memory.turn_organizer import TurnOrganizer  # noqa: E402
from ml.embedder import MemoryEmbedder, resolve_cached_bge_dir  # noqa: E402
from ml.gate_service import GateService  # noqa: E402
from ml.memory_gate import MemoryGateClassifier  # noqa: E402
from routers.api import build_api_router  # noqa: E402
from routers.schemas import PUBLIC_VALIDATION_MESSAGES  # noqa: E402
from security import get_cors_origins  # noqa: E402
from stream_lifecycle import FinalizerPool  # noqa: E402


def _resolve_gate_weights(explicit_path: str | Path | None = None) -> Path | None:
    selected = (explicit_path or os.getenv('MEMORYCHAT_GATE_MODEL_PATH', '').strip()
                or BACKEND_ROOT / 'data' / 'memory_gate.joblib')
    path = Path(selected)
    return path if path.is_file() else None


def _resolve_rbt3_checkpoint(
    explicit_path: str | Path | None = None,
    *,
    gate_model_overridden: bool = False,
) -> Path | None:
    if explicit_path is not None:
        path = Path(explicit_path)
        return path if path.is_file() else None
    env_path = os.getenv('MEMORYCHAT_RBT3_CHECKPOINT', '').strip()
    if env_path:
        path = Path(env_path)
        return path if path.is_file() else None
    if gate_model_overridden:
        return None
    default_path = BACKEND_ROOT / 'data' / 'memory_gate_rbt3' / 'memory_gate_rbt3.pt'
    return default_path if default_path.is_file() else None


def create_app(
    db_path: str | Path | None = None,
    skills_dir: str | Path | None = None,
    llm_transport: httpx.BaseTransport | None = None,
    use_bge_if_cached: bool = True,
    bge_model_dir: str | Path | None = None,
    gate_model_path: str | Path | None = None,
    rbt3_checkpoint_path: str | Path | None = None,
    preferred_gate_backend: str | None = None,
    cors_origins: list[str] | None = None,
) -> FastAPI:
    repo_root = BACKEND_ROOT.parent
    repo = Repository(db_path or os.getenv("MEMORYCHAT_DB_PATH") or (BACKEND_ROOT / "data" / "memorychat.db"))
    repo.init_db()
    attachment_store = AttachmentStore(repo.db_path.parent / "attachments")

    gate_weights = _resolve_gate_weights(gate_model_path)
    # 正式应用只用实际可推理的已训练模型；没有权重时不靠几句样例临时训练。
    gate = None
    if gate_weights is not None:
        try:
            candidate = MemoryGateClassifier(model_path=gate_weights)
            candidate.predict('检查本地记忆分类器是否可用')
            gate = candidate
        except Exception:
            gate = None  # 不暴露权重路径或加载器异常；面板会显示自动提炼未启用。

    cached_bge_dir = resolve_cached_bge_dir(bge_model_dir or (repo_root / "models" / "bge-small-zh-v1.5"))
    embedder = MemoryEmbedder(use_bge_if_cached=use_bge_if_cached, model_dir=cached_bge_dir)

    llm = MultiProviderClient(transport=llm_transport)
    pipeline = MemoryPipeline(repo=repo, gate=gate, embedder=embedder, llm=llm)
    hybrid_index = SpaceHybridIndex(repo, embedder)
    context_builder = ContextBuilder(repo, hybrid_index)
    structured_llm = StructuredLLMCaller(llm)
    rbt3_checkpoint = _resolve_rbt3_checkpoint(
        rbt3_checkpoint_path,
        gate_model_overridden=gate_model_path is not None,
    )
    preferred_backend = (preferred_gate_backend or os.getenv('MEMORYCHAT_GATE_BACKEND', 'lr')).strip().lower() or 'lr'
    gate_service = GateService(
        lr_gate=gate,
        rbt3_checkpoint=rbt3_checkpoint,
        preferred_backend=preferred_backend,
        use_default_lr=False,
    )
    health_gate_service = gate_service if gate_service.health()['available'] else None
    turn_organizer = TurnOrganizer(repo, structured_llm, gate_service, hybrid_index)
    organizer_queue = OrganizerQueue(repo, turn_organizer)

    skills = SkillLoader(skills_dir or (repo_root / "skills"))
    tools = build_default_tool_registry(repo=repo, embedder=embedder, skills=skills)
    runner = AgentRunner(llm=llm, skills=skills, tools=tools, max_steps=5)

    finalizers = FinalizerPool()

    @asynccontextmanager
    async def lifespan(_app: FastAPI):
        try:
            attachment_store.cleanup_orphans()
        except Exception:
            # Attachment cleanup is maintenance only and must never block startup.
            pass
        organizer_queue.start()
        try:
            yield
        finally:
            await anyio.to_thread.run_sync(finalizers.close)
            await anyio.to_thread.run_sync(organizer_queue.close)

    app = FastAPI(title="MemoryChat API", version="1.0.0", lifespan=lifespan)

    @app.exception_handler(PrivacySchemaError)
    async def privacy_schema_error(_request: Request, _exc: PrivacySchemaError):
        return JSONResponse(status_code=409, content={"detail": "数据库格式不支持安全写入。请先备份并离线升级，或切换到新的数据库。"})

    @app.exception_handler(RequestValidationError)
    async def request_validation_error(_request: Request, exc: RequestValidationError):
        # Pydantic's errors may include raw values in input, loc, ctx, or even msg.
        # Return only server-defined strings, never fragments of the request.
        details = [
            {"msg": PUBLIC_VALIDATION_MESSAGES.get(error["type"], "请求参数无效。")}
            for error in exc.errors()
        ]
        return JSONResponse(status_code=422, content={"detail": details})

    app.add_middleware(
        CORSMiddleware,
        allow_origins=get_cors_origins(cors_origins),
        allow_credentials=True,
        allow_methods=["GET", "POST", "PATCH", "DELETE", "OPTIONS"],
        allow_headers=["Content-Type", "Authorization", "Accept"],
    )
    app.include_router(
        build_api_router(
            repo=repo,
            embedder=embedder,
            llm=llm,
            pipeline=pipeline,
            runner=runner,
            skills=skills,
            tools=tools,
            finalizers=finalizers,
            hybrid_index=hybrid_index,
            gate_service=health_gate_service,
            context_builder=context_builder,
            turn_organizer=turn_organizer,
            organizer_queue=organizer_queue,
            attachment_store=attachment_store,
        )
    )
    return app


@lru_cache(maxsize=1)
def _default_app() -> FastAPI:
    return create_app()


def __getattr__(name: str):
    # uvicorn main:app 仍可启动；只导入工厂不会触碰数据库。
    if name == "app":
        return _default_app()
    raise AttributeError(name)

