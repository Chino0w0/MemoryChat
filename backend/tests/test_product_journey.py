"""真实 HTTP/SSE + SQLite 旅程：仅模型供应商由本地确定性上游替代。"""
from __future__ import annotations

import importlib.util
import json
import sqlite3
from pathlib import Path

import httpx
import pytest
from fastapi.testclient import TestClient


TITLE_A = "自拟标题-银杏档案-746"
PREFERENCE = "我平时写Python后端偏爱用FastAPI，不太喜欢Django"
PROJECT = "澄光排班项目"
DECISION = f"{PROJECT}的试点范围定为夜班。"
QUESTION = f"{PROJECT}的试点范围是什么？我偏好哪个后端框架？"
# 仅供评估使用，不作为聊天输入、模型应答或整理结果。
REFERENCE_ANSWER = "先只在夜班试点，后端按你的偏好选 FastAPI。"
PRIVATE_USER = "private-user-6bd582"
PRIVATE_ASSISTANT = "private-assistant-e9aa12"
MODELS = {"alpha": "chat-a", "beta": "chat-b", "worker": "organizer"}


def dump(value):
    return json.dumps(value, ensure_ascii=False)


class Upstream:
    def __init__(self):
        self.calls = []

    def __call__(self, request):
        body = json.loads(request.content)
        self.calls.append(body)
        model = body["model"]
        provider = next(key for key, val in MODELS.items() if val == model)
        assert str(request.url) == f"https://{provider}.invalid/v1/chat/completions"
        assert body["stream"] is (provider != "worker"), "聊天和固定整理模型不能交叉路由"
        prompt = body["messages"][-1]["content"]
        if body["stream"]:
            reply = PRIVATE_ASSISTANT if PRIVATE_USER in prompt else "收到。"
            chunk = {"choices": [{"delta": {"content": reply}}]}
            return httpx.Response(200, headers={"content-type": "text/event-stream"},
                                  text=f"data: {dump(chunk)}\n\ndata: [DONE]\n\n")

        if '"summary_text"' in prompt:
            # 只复述 worker 真正收到的项目决策；没有原话就不能凭空生成正确摘要。
            lines = [line.removeprefix("user: ") for line in prompt.splitlines()
                     if line.startswith("user: " + PROJECT)]
            assert lines, "整理模型没收到公开项目讨论"
            result = {"summary_text": lines[0], "key_topics": [PROJECT]}
        elif prompt.endswith(PREFERENCE):
            result = {"action": "ADD", "layer": "profile", "category": "preference", "content": PREFERENCE}
        else:
            result = {"action": "NONE"}
        return httpx.Response(200, json={"choices": [{"message": {"content": dump(result)}}]})


@pytest.fixture
def journey(tmp_path, monkeypatch):
    # 收集测试时绝不导入 main；每次重新执行模块，先禁止所有 SQLite 连接，再开放唯一的临时库。
    db = tmp_path / "journey.db"
    monkeypatch.setenv("MEMORYCHAT_DB_PATH", str(db))
    monkeypatch.delenv("MEMORYCHAT_GATE_MODEL_PATH", raising=False)
    monkeypatch.delenv("MEMORYCHAT_BGE_MODEL_DIR", raising=False)
    def forbid_network(*args, **kwargs):
        pytest.fail("此旅程只能经过 TestClient 或 MockTransport，不得发起真实 HTTP 请求")

    monkeypatch.setattr(httpx.HTTPTransport, "handle_request", forbid_network)
    connect = sqlite3.connect
    importing = True

    def guarded_connect(database, *args, **kwargs):
        assert not importing, "仅导入 main 不得创建默认应用或连接数据库"
        assert str(database).split("?", 1)[0] in (str(db), db.as_uri()), "只允许测试临时库"
        return connect(database, *args, **kwargs)

    monkeypatch.setattr(sqlite3, "connect", guarded_connect)
    path = Path(__file__).resolve().parents[1] / "main.py"
    spec = importlib.util.spec_from_file_location("journey_main", path)
    main = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(main)
    assert "app" not in vars(main) and not db.exists(), "main 必须保持惰性初始化"
    importing = False
    # 只用内置种子分类器和确定性 hash 向量，不加载工作区或用户缓存的模型。
    monkeypatch.setattr(main, "BACKEND_ROOT", tmp_path / "backend")
    import ml.embedder as embedder
    monkeypatch.setattr(embedder, "REPO_ROOT", tmp_path)
    upstream = Upstream()
    gate_file = tmp_path / "journey-test-only.joblib"
    main.MemoryGateClassifier().save(gate_file)
    app = main.create_app(db_path=db, skills_dir=tmp_path / "skills", use_bge_if_cached=False, gate_model_path=gate_file,
                          llm_transport=httpx.MockTransport(upstream))
    with TestClient(app) as client:
        for provider, model in MODELS.items():
            client.post("/api/providers", json={"id": provider, "name": provider, "models": [model],
                                                "base_url": f"https://{provider}.invalid/v1"}).raise_for_status()
        yield client, upstream


def chat(client, conv_id, text, public=True):
    response = client.post("/api/chat/stream", json={"conversation_id": conv_id, "content": text,
                           "memory_enabled": public, "worker_provider_id": "worker", "worker_model": MODELS["worker"]})
    response.raise_for_status()
    assert response.headers["content-type"].startswith("text/event-stream")
    events = {}
    for frame in response.text.split("\n\n"):
        if not frame.strip():
            continue
        fields = dict(line.split(":", 1) for line in frame.splitlines())
        events.setdefault(fields["event"].strip(), []).append(json.loads(fields["data"]))
    assert not (events.keys() & {"error", "memory_error"}), events
    assert len(events["done"]) == len(events["memory_context"]) == 1
    return events


def test_project_recalled_across_models_without_private_turn_or_answer_key(journey):
    client, upstream = journey

    def conversation(provider, title):
        return client.post("/api/conversations", json={"title": title, "active_provider_id": provider,
                           "active_model": MODELS[provider]}).raise_for_status().json()["id"]

    def messages(conv):
        rows = client.get(f"/api/conversations/{conv}/messages").raise_for_status().json()
        return {row["id"]: row for row in rows}

    a = conversation("alpha", TITLE_A)
    profile_turn = chat(client, a, PREFERENCE)
    assert profile_turn["done"][0]["model"] == MODELS["alpha"]
    profile = profile_turn["memory_updated"][0]["memory"]
    source = profile_turn["done"][0]["source_message_id"]
    assert profile["source_message_id"] == source
    chat(client, a, DECISION)
    private_start = len(upstream.calls)
    private = chat(client, a, f"这一轮不记忆：{PRIVATE_USER}", public=False)
    assert len(upstream.calls) == private_start + 1, "无痕轮不得调用固定整理模型"
    assert PRIVATE_USER in upstream.calls[private_start]["messages"][-1]["content"]
    assert private["memory_context"][0]["items"] == []
    assert private["text_delta"][0]["delta"] == PRIVATE_ASSISTANT

    # 不改摘要窗口、不伪造数据库记录。足够多的合格轮次使真实整理流程越过阈值。
    for i in range(1, 25):
        turn = chat(client, a, f"请继续核对排班清单第 {i} 项。")
        if "summary_updated" in turn:
            break
    else:
        pytest.fail("24 个额外公开轮次后仍未看到摘要回执")
    summary = turn["summary_updated"][0]["summary"]
    assert summary["summary_text"] == DECISION and summary["conversation_id"] == a
    assert any(c["model"] == MODELS["worker"] and DECISION in dump(c) for c in upstream.calls)

    assert {c["model"] for c in upstream.calls if c["stream"]} == {MODELS["alpha"]}
    b = conversation("beta", "另一个会话")

    def ask():
        first = len(upstream.calls)
        events = chat(client, b, QUESTION)
        [payload] = [c for c in upstream.calls[first:] if c["stream"]]
        assert payload["model"] == events["done"][0]["model"] == MODELS["beta"]
        assert PRIVATE_USER not in dump(events) and PRIVATE_ASSISTANT not in dump(events)
        system = "\n".join(m["content"] for m in payload["messages"] if m["role"] == "system")
        return events, payload["messages"], system

    first, sent, system = ask()
    assert [m for m in sent if m["role"] != "system"] == [{"role": "user", "content": QUESTION}]
    refs = first["memory_context"][0]["items"]
    [history] = [r for r in refs if r["source_kind"] == "history_summary" and r["id"] == summary["id"]]
    [card] = [r for r in refs if r["source_kind"] == "profile" and r["id"] == profile["id"]]
    assert history["content"] == DECISION and card["content"] == PREFERENCE
    assert card["source_message_id"] == source
    assert history["conversation_id"] == card["conversation_id"] == a
    assert history["conversation_title"] == card["conversation_title"] == TITLE_A
    assert DECISION in system and PREFERENCE in system

    # 禁用与撤销是两个独立控制：先重新启用并确认卡片可见，再撤销同一份原始回执。
    path = f"/api/memories/{profile['id']}"
    for operation, enabled in (("disable", False), ("enable", True), ("undo", False)):
        if operation == "undo":
            client.post(path + "/undo").raise_for_status()
        else:
            client.patch(path, json={"is_enabled": enabled}).raise_for_status()
        later, _, later_system = ask()
        later_refs = later["memory_context"][0]["items"]
        assert any(r["id"] == profile["id"] for r in later_refs) is enabled
        assert (PREFERENCE in later_system) is enabled
        assert any(r["id"] == summary["id"] and r["source_kind"] == "history_summary" for r in later_refs)

    saved = messages(b)[first["done"][0]["message_id"]]
    assert saved["memory_refs"] == refs, "刷新后历史回复仍应解释当时的引用"
    [original_event] = messages(a)[source]["memory_events"]
    assert original_event["memory"]["id"] == profile["id"] and original_event["undone"] is True
    # 私聊本轮可见原话；所有其他请求（含 A 之后的历史、摘要 worker、B）一律不可见。
    others = upstream.calls[:private_start] + upstream.calls[private_start + 1:]
    assert all(PRIVATE_USER not in dump(c) and PRIVATE_ASSISTANT not in dump(c) for c in others)
    assert all(REFERENCE_ANSWER not in dump(c) and TITLE_A not in dump(c) for c in upstream.calls)

    # 引用标签仅在当轮有效：按回执关联正文，不能仅检查提示词中碰巧出现某个标签。
    assert card["source_label"] != history["source_label"]
    for ref in (card, history):
        assert any(f"[{ref['source_label']}]" in line and ref["content"] in line for line in system.splitlines())
