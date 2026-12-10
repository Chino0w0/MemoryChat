"""实验 HTTP 入口。只有调用工厂才打开明确指定的试用库。"""
from __future__ import annotations

from contextlib import asynccontextmanager
from pathlib import Path
from threading import RLock
from uuid import uuid4

from fastapi import FastAPI
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field, StrictBool, SecretStr

from .embedding import default_embedder
from .engine import LabEngine, LabEngineError
from .jobs import BusyChat, Jobs
from .model import (DEEPSEEK_EFFORT, DEEPSEEK_MODEL, DEEPSEEK_URL, BoundModel,
                    LocalModelError, available_models, provider_url)
from .store import LabConflictError, LabNotFoundError, LabStore


class SpaceInput(BaseModel):
    name: str = Field(min_length=1, max_length=60)


class SessionInput(BaseModel):
    space_id: str
    title: str = Field(default='', max_length=120)


class TitleInput(BaseModel):
    title: str = Field(min_length=1, max_length=120)


class ModelAddress(BaseModel):
    base_url: str = Field(min_length=1, max_length=256)
    api_key: SecretStr | None = None


class ModelConfig(ModelAddress):
    model: str = Field(min_length=1, max_length=200)
    allow_remote_organizer: StrictBool | None = None


class MessageInput(BaseModel):
    conversation_id: str
    text: str = Field(min_length=1, max_length=18000)
    memory_allowed: StrictBool = True


class NotebookInput(BaseModel):
    markdown: str = Field(max_length=64000)
    version: int = Field(ge=0)


class DocumentInput(BaseModel):
    name: str = Field(min_length=1, max_length=240)
    text: str = Field(min_length=1, max_length=256000)


def create_app(db_path: str | Path, *, model_client=None, embedder=None, initial_model: dict | None = None,
               provider_transport=None) -> FastAPI:
    store = LabStore(db_path)
    encoder = embedder if embedder is not None else default_embedder()
    if initial_model and not store.get_model():
        store.put_model(provider_url(initial_model['base_url']), initial_model['model'])
    preset = {'base_url': DEEPSEEK_URL, 'model': DEEPSEEK_MODEL}
    lock = RLock()
    # 只把公开的服务地址和模型名称交给 SQLite；不查环境密钥，也不借用主应用的凭据。
    current = ({'base_url': 'http://127.0.0.1/v1', 'model': 'test-model'} if model_client is not None
               else (store.get_model() or preset))
    session_key = ''
    remote_organizer = False

    def resolve(binding, *, background=False):
        with lock:
            if not binding or current != binding:
                raise LocalModelError('模型设置已变化；请恢复原服务和模型再重试。')
            cloud = binding['base_url'] == DEEPSEEK_URL
            if cloud and not session_key:
                raise LocalModelError('请在本机的「模型设置」中填写 DeepSeek API Key 再发送。')
            if background and cloud and not remote_organizer:
                raise LocalModelError('未允许 DeepSeek 额外整理记忆。')
            return model_client if model_client is not None else BoundModel(**binding,
                       api_key=session_key if cloud else '', transport=provider_transport)

    class OrganizerClient:
        def __init__(self, binding):
            self.binding = binding

        def complete(self, messages, *, json_mode=False):
            # 一个任务可能分成几次请求；关闭开关后不能开始新的云端阶段。
            return resolve(self.binding, background=True).complete(messages, json_mode=json_mode)

    jobs = Jobs(store, OrganizerClient, encoder)

    @asynccontextmanager
    async def lifespan(_):
        nonlocal session_key, remote_organizer
        jobs.start()
        try:
            yield
        finally:
            jobs.close()
            with lock:
                session_key, remote_organizer = '', False

    app = FastAPI(title='MemoryChat · 本地实验室', lifespan=lifespan)
    app.state.store = store
    app.state.jobs = jobs

    @app.exception_handler(LabNotFoundError)
    async def missing(_, exc):
        return JSONResponse({'detail': str(exc.args[0])}, status_code=404)

    @app.exception_handler(LabConflictError)
    @app.exception_handler(BusyChat)
    async def conflict(_, exc):
        return JSONResponse({'detail': str(exc)}, status_code=409)

    @app.exception_handler(RequestValidationError)
    async def bad_body(_, exc):
        # FastAPI 默认的 422 会回显非法输入；配置表单可能含有密钥。
        return JSONResponse({'detail': '请求字段不完整或格式不正确。'}, status_code=422)

    @app.exception_handler(ValueError)
    async def invalid(_, exc):
        return JSONResponse({'detail': str(exc)}, status_code=400)

    @app.exception_handler(LabEngineError)
    async def engine_error(_, exc):
        return JSONResponse({'detail': exc.message}, status_code=413 if exc.stage == 'context' else 503)

    @app.exception_handler(LocalModelError)
    async def unavailable(_, exc):
        return JSONResponse({'detail': str(exc)}, status_code=503)

    def model_meta():
        with lock:
            cloud = current['base_url'] == DEEPSEEK_URL
            return {**current, 'provider': 'deepseek' if cloud else 'local',
                    'configured': bool(session_key) if cloud else True, 'has_key': cloud and bool(session_key),
                    'reasoning_effort': DEEPSEEK_EFFORT if cloud else None,
                    'allow_remote_organizer': cloud and remote_organizer}

    @app.get('/api/health')
    def health():
        return {'status': 'ok', 'app': 'memorychat-local-lab', 'embedding': encoder.health(), 'model': model_meta()}

    @app.get('/api/state')
    def state(space_id: str | None = None, conversation_id: str | None = None):
        spaces = store.list_spaces()
        sid = space_id or (store.get_session_by_id(conversation_id)['space_id'] if conversation_id else 'coding')
        if not any(space['id'] == sid for space in spaces):
            raise LabNotFoundError('空间不存在。')
        sessions = store.list_sessions(sid)
        cid = conversation_id or (sessions[0]['id'] if sessions else None)
        ctx = dict(summary='', covered_turns=0, covered_through=0, recent_count=0, uncovered_turns=0,
                   processing=False, last_error=None, last_error_turn_id=None, last_prompt={})
        turns = []
        if cid:
            turns = store.list_turns(sid, cid, last=100)
            snapshot = store.context_stats(sid, cid, recent_limit=5)
            failed = next((turn for turn in reversed(turns) if turn['postprocess_status'] == 'failed'), None)
            ctx.update(summary=snapshot['summary'], covered_through=snapshot['covered_through'],
                       covered_turns=snapshot['covered_turns'], recent_count=snapshot['recent_count'],
                       uncovered_turns=snapshot['uncovered_turns'], last_prompt=turns[-1]['context_info'] if turns else {},
                       processing=jobs.has_jobs(cid) or any(t['postprocess_status'] in ('pending','working') for t in turns),
                       last_error=failed['postprocess_error'] if failed else None,
                       last_error_turn_id=failed['id'] if failed else None)
        note = store.get_note(sid)
        return dict(spaces=spaces, active_space_id=sid, conversations=sessions, active_conversation_id=cid,
                    turns=turns, episodes=store.list_experiences(sid), documents=store.list_documents(sid),
                    notebook={**note, 'version': note['revision']}, suggestions=store.list_suggestions(sid),
                    model=model_meta(), embedding=encoder.health(), context=ctx)

    @app.post('/api/spaces', status_code=201)
    def make_space(body: SpaceInput):
        return store.create_space(uuid4().hex, body.name.strip())

    @app.post('/api/conversations', status_code=201)
    def make_session(body: SessionInput):
        return store.create_session(body.space_id, body.title.strip() or '新对话')

    @app.get('/api/conversations/{cid}/turns')
    def read_earlier(cid: str, before_seq: int):
        if before_seq < 1:
            raise ValueError('无效的历史起点。')
        return {'turns': store.older_turns(store.get_session_by_id(cid)['space_id'], cid, before_seq)}

    @app.patch('/api/conversations/{cid}')
    def rename(cid: str, body: TitleInput):
        return store.rename_session(store.get_session_by_id(cid)['space_id'], cid, body.title.strip())

    @app.delete('/api/conversations/{cid}')
    def remove_session(cid: str):
        store.delete_session(store.get_session_by_id(cid)['space_id'], cid)
        return {'ok': True}

    @app.post('/api/models')
    def list_models(body: ModelAddress):
        url = provider_url(body.base_url)
        with lock:
            supplied = body.api_key.get_secret_value().strip() if body.api_key else ''
            key = (supplied or (session_key if current['base_url'] == url else '')) if url == DEEPSEEK_URL else ''
        return {'models': available_models(url, api_key=key, transport=provider_transport)}

    @app.put('/api/model')
    def set_model(body: ModelConfig):
        nonlocal current, session_key, remote_organizer
        url, name = provider_url(body.base_url), body.model.strip()
        if not name or (url == DEEPSEEK_URL and name != DEEPSEEK_MODEL):
            raise ValueError('请选择预设中的模型，或填写本机模型名称。')
        supplied = body.api_key.get_secret_value().strip() if body.api_key else ''
        if supplied and (len(supplied) > 4096 or not all(33 <= ord(c) <= 126 for c in supplied)):
            raise ValueError('API Key 格式不正确。')
        with lock:
            same = url == current['base_url'] and name == current['model']
            current = store.put_model(url, name)
            session_key = (supplied or (session_key if same else '')) if url == DEEPSEEK_URL else ''
            remote_organizer = (bool(body.allow_remote_organizer) if body.allow_remote_organizer is not None
                                else same and remote_organizer) if url == DEEPSEEK_URL and session_key else False
            return model_meta()

    @app.post('/api/chat')
    def chat(body: MessageInput):
        text = body.text.strip()
        if not text:
            raise ValueError('先写一句话再发送。')
        cid = body.conversation_id
        session = store.get_session_by_id(cid)
        sid = session['space_id']
        with lock:
            binding = dict(current)
            cloud = binding['base_url'] == DEEPSEEK_URL
            enable_jobs = body.memory_allowed and (not cloud or remote_organizer)
        with jobs.foreground(cid):
            model = resolve(binding)
            engine = LabEngine(store, model, encoder)
            messages, references, info = engine.prepare(sid, cid, text, memory_allowed=body.memory_allowed)
            info = {**info, 'cloud_organizer': cloud and enable_jobs}
            answer = model.complete(messages)
            # 只有得到完整的真实正文才提交；失败轮次不改变聊天、摘要或笔记。
            turn = store.commit_turn(sid, cid, text, answer, memory_allowed=body.memory_allowed,
                                     experiences=engine.experiences(text, answer, references=references) if body.memory_allowed else (),
                                     references=references, context_info=info, model_binding=binding,
                                     schedule_organizer=enable_jobs)
            if enable_jobs:
                jobs.enqueue(turn)
        return {'turn_id': turn['id'], 'text': answer, 'references': references, 'context': info}

    @app.post('/api/conversations/{cid}/turns/{tid}/retry')
    def retry(cid: str, tid: str):
        sid = store.get_session_by_id(cid)['space_id']
        turn = store.get_turn(sid, cid, tid)
        binding = turn.get('model_binding')
        if (binding or {}).get('base_url') == DEEPSEEK_URL and not (turn.get('context_info') or {}).get('cloud_organizer'):
            raise LabConflictError('该轮没有授权云端整理。')
        resolve(binding, background=True)
        if not store.retry_failed(sid, cid, tid):
            raise LabConflictError('只有未整理成功的轮次需要重试。')
        jobs.enqueue(turn)
        return {'ok': True}

    @app.put('/api/spaces/{sid}/notebook')
    def notebook(sid: str, body: NotebookInput):
        note = store.save_note(sid, body.markdown, expected_revision=body.version)
        return {**note, 'version': note['revision']}

    @app.post('/api/spaces/{sid}/suggestions/{rid}/accept')
    def accept(sid: str, rid: str):
        return store.accept_suggestion(sid, rid)

    @app.post('/api/spaces/{sid}/suggestions/{rid}/reject')
    def reject(sid: str, rid: str):
        return store.reject_suggestion(sid, rid)

    @app.post('/api/spaces/{sid}/documents', status_code=201)
    def import_doc(sid: str, body: DocumentInput):
        if Path(body.name).suffix.lower() not in ('.txt', '.md', '.markdown'):
            raise ValueError('本实验支持 Markdown 和纯文本文件。')
        return store.import_document(sid, Path(body.name).name, body.text)

    @app.delete('/api/spaces/{sid}/documents/{did}')
    def remove_doc(sid: str, did: str):
        store.delete_document(sid, did)
        return {'ok': True}

    @app.delete('/api/spaces/{sid}/episodes/{eid}')
    def remove_episode(sid: str, eid: str):
        store.delete_experience(sid, eid)
        return {'ok': True}

    app.mount('/', StaticFiles(directory=Path(__file__).with_name('web'), html=True, check_dir=False), name='web')
    return app
