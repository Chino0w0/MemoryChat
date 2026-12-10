"""生命周期测试只在临时目录或内存中的 MockTransport 运行。"""
import asyncio
import importlib.util
import json
from pathlib import Path
from threading import Event
from unittest.mock import patch

import httpx
import pytest
from fastapi.testclient import TestClient
from db.repository import Repository


def test_importing_factory_never_opens_db():
    path = Path(__file__).resolve().parents[1] / "main.py"
    spec = importlib.util.spec_from_file_location("isolated_factory", path)
    module = importlib.util.module_from_spec(spec)
    with patch.object(Repository, "__init__", side_effect=AssertionError("import opened a DB")):
        spec.loader.exec_module(module)
    assert callable(module.create_app)


def frames(response):
    assert response.status_code == 200, response.text
    return [(a[7:], json.loads(b[6:])) for block in response.text.strip().split("\n\n")
            for a, b in [block.splitlines()]]


def setup(tmp_path, handler):
    from main import create_app
    client = TestClient(create_app(db_path=tmp_path / "test.db", use_bge_if_cached=False,
                                   llm_transport=httpx.MockTransport(handler)))
    for name, enabled in [("chat", True), ("fixed", True), ("off", False)]:
        assert client.post("/api/providers", json={"id": name, "name": name, "models": ["model"],
                           "base_url": f"https://{name}.example/v1", "is_enabled": enabled}).is_success
    conv = client.post("/api/conversations", json={"title": "test"}).json()["id"]
    return client, {"conversation_id": conv, "provider_id": "chat", "content": "我是软件工程专业学生，喜欢用Python写后端"}


def reply(text):
    return httpx.Response(200, json={"choices": [{"message": {"content": text}}]})


def test_failure_is_not_text_or_eligible_history(tmp_path):
    requests = []
    def upstream(req):
        requests.append(req.url.host)
        raise httpx.ReadError("proxy sk-secretvalue")
    client, payload = setup(tmp_path, upstream)
    events = frames(client.post("/api/chat/stream", json=payload))
    assert events[-1][0] == "error" and events[-1][1]["message"]
    assert "sk-secretvalue" not in str(events)
    assert not {"done", "text_delta", "memory_updated"}.intersection(name for name, _ in events)
    rows = client.get(f"/api/conversations/{payload['conversation_id']}/messages").json()
    assert [m["delivery_status"] for m in rows] == ["failed", "failed"]
    assert rows[0]["turn_id"] == rows[1]["turn_id"] == events[-1][1]["turn_id"]
    assert rows[1]["content"] == "" and requests == ["chat.example"]


@pytest.mark.parametrize("provider", ["off", "missing"])
def test_bad_fixed_worker_never_falls_back(tmp_path, provider):
    requests = []
    def upstream(req):
        requests.append(req.url.host)
        return reply("ok")
    client, payload = setup(tmp_path, upstream)
    events = frames(client.post("/api/chat/stream", json={**payload, "worker_provider_id": provider, "worker_model": "model"}))
    assert [name for name, _ in events][-2:] == ["done", "memory_error"]
    assert requests == ["chat.example"] and events[-1][1]["stage"] == "memory"


def test_incognito_tools_history_and_disabled_guard(tmp_path):
    calls = []
    def upstream(req):
        calls.append(json.loads(req.content))
        return reply("ok")
    client, payload = setup(tmp_path, upstream)
    assert client.post("/api/chat/stream", json={**payload, "provider_id": "off"}).status_code == 400
    events = frames(client.post("/api/chat/stream", json={**payload, "memory_enabled": False}))
    assert [name for name, _ in events] == ["memory_context", "text_delta", "done"]
    assert [m["role"] for m in calls[0]["messages"]] == ["system", "user"]
    assert [t["function"]["name"] for t in calls[0]["tools"]] == ["load_skill"]
    rows = client.get(f"/api/conversations/{payload['conversation_id']}/messages").json()
    assert all(m["memory_allowed"] is False and m["delivery_status"] == "complete" for m in rows)
    assert events[-1][1]["message_id"] == rows[1]["id"]


def test_health_returns_one_real_embedding_snapshot(tmp_path):
    client, _ = setup(tmp_path, lambda _: reply("unused"))
    snapshot = {"backend": "hash-512", "semantic": False, "space_id": "hash-test", "reason": "offline"}
    with patch("ml.embedder.MemoryEmbedder.health", return_value=snapshot) as probe:
        health = client.get("/api/health").json()
    probe.assert_called_once_with()
    assert health["embedding"] == snapshot and health["embedder_backend"] == snapshot["backend"]
    assert health["storage"]["status"] == "current"


def disconnect_at(app, payload, event, on_frame=None, spec="2.4"):
    """直接驱动 ASGI；TestClient 会缓冲至 EOF，不能证明 done 到达时点或真实取消。"""
    from starlette.requests import ClientDisconnect

    async def simulate():
        received = []
        incoming = asyncio.Queue()
        incoming.put_nowait({"type": "http.request", "body": json.dumps(payload).encode(), "more_body": False})

        async def send(msg):
            if msg["type"] != "http.response.body" or not msg.get("body"):
                return
            first, data = msg["body"].decode().strip().splitlines()
            name = first.removeprefix("event: ")
            received.append(name)
            if name == event:
                if on_frame:
                    on_frame(json.loads(data.removeprefix("data: ")))
                if spec == "2.4":
                    raise OSError("client closed connection")
                incoming.put_nowait({"type": "http.disconnect"})
                await asyncio.Future()

        scope = {"type": "http", "asgi": {"version": "3.0", "spec_version": spec},
                 "http_version": "1.1", "method": "POST", "scheme": "http", "path": "/api/chat/stream",
                 "raw_path": b"/api/chat/stream", "query_string": b"", "root_path": "",
                 "headers": [(b"content-type", b"application/json")], "client": ("test", 1), "server": ("test", 80)}
        try:
            await asyncio.wait_for(app(scope, incoming.get, send), timeout=4)
        except ClientDisconnect:
            pass
        assert received[-1] == event

    asyncio.run(simulate())


@pytest.mark.parametrize("spec", ["2.3", "2.4"])
def test_disconnect_during_generation_keeps_only_cancelled_partial(tmp_path, spec):
    client, payload = setup(tmp_path, lambda _: reply("已生成的片段"))
    with patch("memory.pipeline.MemoryPipeline.process_turn") as extract, \
         patch("memory.pipeline.MemoryPipeline.maybe_update_summary") as summarize:
        disconnect_at(client.app, payload, "text_delta", spec=spec)
    extract.assert_not_called()
    summarize.assert_not_called()
    repo = Repository(tmp_path / "test.db")
    rows = repo.list_messages(payload["conversation_id"])
    assert [m.delivery_status for m in rows] == ["cancelled", "cancelled"]
    assert rows[-1].content == "已生成的片段" and rows[0].turn_id == rows[1].turn_id
    assert not repo.history_for_turn(payload["conversation_id"], True)


def test_done_is_committed_before_blocked_worker_and_disconnect_preserves_receipt(tmp_path):
    from memory.pipeline import MemoryPipeline
    repo = Repository(tmp_path / "test.db")
    release, summarized = Event(), Event()
    hosts, errors = [], []

    def upstream(req):
        hosts.append(req.url.host)
        if json.loads(req.content)["stream"]:
            return reply("文本已完成")
        return reply(json.dumps({"action": "ADD", "layer": "profile", "content": "喜欢 Python"}))

    original = MemoryPipeline.process_turn

    def wait_for_release(self, **kwargs):
        assert release.wait(5), "done was blocked by the worker"
        try:
            return original(self, **kwargs)
        except Exception as exc:
            errors.append(str(exc))
            raise

    client, payload = setup(tmp_path, upstream)
    def observe_commit(data):
        assert not release.is_set()
        assert repo.get_message(data["message_id"]).delivery_status == "complete"
        assert repo.get_message(data["source_message_id"]).memory_events == []

    with patch.object(MemoryPipeline, "process_turn", wait_for_release), \
         patch.object(MemoryPipeline, "maybe_update_summary", side_effect=lambda *a, **k: summarized.set()):
        try:
            disconnect_at(client.app, {**payload, "worker_provider_id": "fixed", "worker_model": "model"}, "done", observe_commit)
        finally:
            release.set()
        assert summarized.wait(4)
    assert not errors
    assert hosts == ["chat.example", "fixed.example"]
    user, assistant = repo.list_messages(payload["conversation_id"])
    assert len(user.memory_events) == 1 and not assistant.memory_events
    assert user.memory_events[0]["memory"]["source_message_id"] == user.id


def test_worker_failure_is_separate_from_summary_and_chat(tmp_path):
    from types import SimpleNamespace
    client, payload = setup(tmp_path, lambda _: reply("ok"))
    summary = {"id": "s", "summary_text": "阶段摘要"}
    with patch("memory.pipeline.MemoryPipeline.process_turn", side_effect=RuntimeError("worker sk-hidden1234")), \
         patch("memory.pipeline.MemoryPipeline.maybe_update_summary", return_value=SimpleNamespace(to_dict=lambda: summary)):
        events = frames(client.post("/api/chat/stream", json=payload))
    assert [name for name, _ in events][-3:] == ["done", "memory_error", "summary_updated"]
    done, error, updated = [d for _, d in events[-3:]]
    for key in ("message_id", "turn_id", "source_message_id"):
        assert done[key] == error[key] == updated[key]
    assert error["stage"] == "memory" and "sk-hidden" not in error["message"]
    assert updated["summary"] == summary
    rows = client.get(f"/api/conversations/{payload['conversation_id']}/messages").json()
    assistant = next(row for row in rows if row["id"] == done["message_id"])
    assert assistant["postprocess_errors"] == {"memory": "本轮记忆整理失败。"}
    assert "worker sk-hidden1234" not in json.dumps(rows, ensure_ascii=False)
    assert client.get("/api/memories").json() == []


def test_finalizer_capacity_rejects_instead_of_unbounded_queue():
    from stream_lifecycle import FinalizerPool, FinalizersBusy
    release = Event()
    pool = FinalizerPool(workers=1, capacity=1)
    try:
        pending = pool.submit([lambda: release.wait(4)])
        with pytest.raises(FinalizersBusy):
            pool.submit([lambda: None])
    finally:
        release.set()
        pool.close()
    assert pending[0].result() is True


def test_fixed_worker_http_failure_does_not_write_a_fallback_memory(tmp_path):
    requests = []
    def handler(req):
        requests.append((req.url.host, json.loads(req.content)["stream"]))
        return reply("chat ok") if req.url.host == "chat.example" else httpx.Response(503)
    client, payload = setup(tmp_path, handler)
    events = frames(client.post("/api/chat/stream", json={**payload, "worker_provider_id": "fixed", "worker_model": "model"}))
    assert [n for n, _ in events] == ["memory_context", "text_delta", "done", "memory_error"]
    assert requests == [("chat.example", True), ("fixed.example", False)]
    assert client.get("/api/memories").json() == []


def test_readonly_schema_is_clear_409_and_environment_selects_isolated_db(tmp_path, monkeypatch):
    import sqlite3
    from contextlib import closing
    from main import create_app
    db = tmp_path / "synthetic.db"
    with closing(sqlite3.connect(db)) as conn:
        conn.execute("CREATE TABLE unrelated (id INTEGER)")
    before = db.read_bytes()
    monkeypatch.setenv("MEMORYCHAT_DB_PATH", str(db))
    with TestClient(create_app(use_bge_if_cached=False, llm_transport=httpx.MockTransport(lambda _: reply("unused")))) as client:
        assert client.get("/api/health").json()["storage"]["status"] == "unsupported"
        denied = client.post("/api/chat/stream", json={"conversation_id": "x", "content": "hello"})
        assert denied.status_code == 409 and "备份" in denied.json()["detail"]
    assert db.read_bytes() == before


def test_stale_undo_cannot_reactivate_another_version(tmp_path):
    client, _ = setup(tmp_path, lambda _: reply("unused"))
    repo = Repository(tmp_path / "test.db")
    first = repo.add_memory(layer="profile", content="过去的偏好")
    second = repo.replace_memory(first.id, layer="profile", content="当前偏好")
    assert client.post(f"/api/memories/{first.id}/undo").status_code == 409
    assert [m.id for m in repo.list_injectable_memories()] == [second.id]
    assert client.delete(f"/api/memories/{second.id}").status_code == 200
    assert not repo.list_injectable_memories()


def test_truncated_upstream_is_failed_and_keeps_only_partial_text(tmp_path):
    def handler(req):
        assert json.loads(req.content)["stream"]
        return httpx.Response(200, text='data: {"choices":[{"delta":{"content":"片段"}}]}\n\n',
                              headers={"content-type": "text/event-stream"})
    client, payload = setup(tmp_path, handler)
    events = frames(client.post("/api/chat/stream", json=payload))
    assert [n for n, _ in events] == ["memory_context", "text_delta", "error"]
    rows = Repository(tmp_path / "test.db").list_messages(payload["conversation_id"])
    assert rows[1].content == "片段" and all(m.delivery_status == "failed" for m in rows)


@pytest.mark.parametrize("partial", [{"worker_provider_id": "fixed"}, {"worker_model": "model"}])
def test_partial_worker_selection_does_not_guess(tmp_path, partial):
    hosts = []
    def handler(req):
        hosts.append(req.url.host)
        return reply("仅对话")
    client, payload = setup(tmp_path, handler)
    events = frames(client.post("/api/chat/stream", json={**payload, **partial}))
    assert hosts == ["chat.example"]
    assert [n for n, _ in events][-2:] == ["done", "memory_error"]


@pytest.mark.parametrize("enabled,base", [(True, "https://changed.example/v1"), (False, "https://fixed.example/v1")])
def test_worker_changed_during_chat_never_receives_text(tmp_path, enabled, base):
    hosts = []
    def handler(req):
        hosts.append(req.url.host)
        Repository(tmp_path / "test.db").upsert_provider("fixed", "fixed", base, ["model"], is_enabled=enabled)
        return reply("ok")
    client, payload = setup(tmp_path, handler)
    events = frames(client.post("/api/chat/stream", json={**payload, "worker_provider_id": "fixed", "worker_model": "model"}))
    assert hosts == ["chat.example"]
    assert [n for n, _ in events][-2:] == ["done", "memory_error"]


def test_title_ignores_incognito_and_failed_text(tmp_path):
    def upstream(req):
        if json.loads(req.content)["messages"][-1]["content"] == "失败不命名":
            return httpx.Response(503)
        return reply("ok")
    client, payload = setup(tmp_path, upstream)
    cid = client.post("/api/conversations", json={}).json()["id"]
    def title():
        return next(c["title"] for c in client.get("/api/conversations").json() if c["id"] == cid)
    for content, enabled in [("无痕不命名", False), ("失败不命名", True)]:
        client.post("/api/chat/stream", json={**payload, "conversation_id": cid, "content": content, "memory_enabled": enabled})
        assert title() == "新对话"
    client.post("/api/chat/stream", json={**payload, "conversation_id": cid, "content": "第一次正常完成"})
    assert title() == "第一次正常完成"


def test_preserves_uncompressed_history_and_current_prompt_appears_once(tmp_path):
    requests = []
    def upstream(req):
        requests.append(json.loads(req.content))
        return reply("ok")
    client, payload = setup(tmp_path, upstream)
    repo = Repository(tmp_path / "test.db")
    for idx in range(6):
        for role in ("user", "assistant"):
            repo.add_message(payload["conversation_id"], role, f"{role}-{idx}", memory_allowed=True,
                             turn_id=str(idx), delivery_status="complete")
    events = frames(client.post("/api/chat/stream", json={**payload, "content": "当前问题"}))
    assert "done" in [n for n, _ in events]
    history = [m["content"] for m in requests[0]["messages"][1:]]
    assert history == [f"{role}-{idx}" for idx in range(6) for role in ("user", "assistant")] + ["当前问题"]


@pytest.mark.parametrize("outcome", ["complete", "failed", "cancel_during_text", "conflict", "disconnect_after_done"])
def test_tool_candidates_only_acknowledged_if_published(tmp_path, outcome):
    count = 0
    repo = Repository(tmp_path / "test.db")

    def upstream(req):
        nonlocal count
        assert json.loads(req.content)["stream"]
        count += 1
        if count > 2:
            if outcome in {"conflict", "disconnect_after_done"}:
                # 用户在模型生成尾声删除目标；候选替换不能在 finish 时覆盖此决定。
                repo.archive_memory(old.id)
            return httpx.Response(503) if outcome == "failed" else reply("回答完毕")
        args = {"layer": "profile", "category": "habit", "content": "喜欢 Python", "replace_id": old.id}
        call = {"id": "same-execution", "type": "function", "function": {"name": "memory_upsert",
                "arguments": json.dumps(args)}}
        return httpx.Response(200, json={"choices": [{"message": {"tool_calls": [call]}, "finish_reason": "tool_calls"}]})

    client, payload = setup(tmp_path, upstream)
    old = repo.add_memory(layer="profile", content="原来的偏好")
    if outcome in {"disconnect_after_done", "cancel_during_text"}:
        disconnect_at(client.app, payload, "done" if outcome == "disconnect_after_done" else "text_delta")
        events = []
    else:
        events = frames(client.post("/api/chat/stream", json=payload))
    updates = [d for n, d in events if n == "memory_updated"]
    user, assistant = repo.list_messages(payload["conversation_id"])
    if outcome == "complete":
        assert len(updates) == len(user.memory_events) == 1
        assert updates[0]["source_message_id"] == user.id and updates[0]["message_id"] == assistant.id
        snapshot = repo.get_published_memory(updates[0]["memory"]["id"])
        assert updates[0]["memory"] == snapshot.to_dict()
    else:
        assert updates == user.memory_events == []
        if outcome in {"failed", "cancel_during_text"}:
            assert user.delivery_status == assistant.delivery_status == ("failed" if outcome == "failed" else "cancelled")
            if events:
                assert events[-1][0] == "error"
            assert repo.get_injectable_memory(old.id) is not None
        else:
            if events:
                assert [n for n, _ in events][-2:] == ["done", "memory_error"]
                assert events[-1][1]["stage"] == "memory"
            assert assistant.delivery_status == "complete"
            assert assistant.postprocess_errors == {"memory": "本轮记忆整理失败。"}


def test_queue_rejection_is_readable_even_if_client_disconnects_at_done(tmp_path):
    from stream_lifecycle import FinalizersBusy
    client, payload = setup(tmp_path, lambda _: reply("正文已保存"))
    with patch("stream_lifecycle.FinalizerPool.submit", side_effect=FinalizersBusy("queue full")):
        disconnect_at(client.app, payload, "done")
    rows = client.get(f"/api/conversations/{payload['conversation_id']}/messages").json()
    assert rows[0]["postprocess_errors"] == {}
    assert rows[-1]["delivery_status"] == "complete"
    assert rows[-1]["postprocess_errors"] == {"memory": "本轮记忆整理失败。"}


def test_summary_failure_persists_only_fixed_message(tmp_path):
    client, payload = setup(tmp_path, lambda _: reply("ok"))
    with patch("memory.pipeline.MemoryPipeline.process_turn", return_value=None), \
         patch("memory.pipeline.MemoryPipeline.maybe_update_summary", side_effect=RuntimeError("private upstream detail")):
        events = frames(client.post("/api/chat/stream", json=payload))
    assert events[-1][0] == "memory_error" and events[-1][1]["stage"] == "summary"
    rows = client.get(f"/api/conversations/{payload['conversation_id']}/messages").json()
    assert rows[-1]["postprocess_errors"] == {"summary": "本轮摘要整理失败。"}
    assert "private upstream detail" not in json.dumps(rows)
