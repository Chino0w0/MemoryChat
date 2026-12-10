from __future__ import annotations

import json
from pathlib import Path
import sys
from types import ModuleType
from typing import Any

from fastapi.testclient import TestClient
import httpx
import numpy as np
import pytest

from agent.runner import AgentRunner
from agent.skills import SkillLoader
from agent.tools import build_default_tool_registry
from contracts import ProviderConfig, ToolExecutionContext
from db.repository import Repository
from llm.provider import MultiProviderClient
from main import create_app
from ml.embedder import EMBED_DIM, MemoryEmbedder, resolve_cached_bge_dir
from ml.memory_gate import MemoryGateClassifier


def _parse_sse(raw_text: str) -> list[tuple[str, dict[str, Any]]]:
    events: list[tuple[str, dict[str, Any]]] = []
    current_event = "message"
    for line in raw_text.splitlines():
        if line.startswith("event:"):
            current_event = line.split(":", 1)[1].strip()
        elif line.startswith("data:"):
            events.append((current_event, json.loads(line.split(":", 1)[1].strip())))
    return events


def test_agent_multistep_streaming_tool_loop_and_sse(tmp_path: Path):
    """Verifies streaming delta tool_calls accumulation, execution of all 4 built-in tools, and SSE frames."""
    step_counter = {"count": 0}

    def multi_step_handler(request: httpx.Request) -> httpx.Response:
        if request.url.path.endswith("/models"):
            return httpx.Response(200, json={"data": [{"id": "deepseek-chat"}]})

        body = json.loads(request.content.decode("utf-8"))
        if not body.get("stream"):
            return httpx.Response(200, json={"choices": [{"message": {"content": '{"action":"NONE"}'}}]})

        turn_idx = step_counter["count"]
        step_counter["count"] += 1

        if turn_idx == 0:
            # Step 1: Stream fragmented tool_calls for load_skill + memory_upsert in parallel
            sse = (
                'data: {"choices":[{"index":0,"delta":{"tool_calls":[{"index":0,"id":"call_sk","type":"function","function":{"name":"load_skill","arguments":"{\\"skill_"}}]}}]}\n\n'
                'data: {"choices":[{"index":0,"delta":{"tool_calls":[{"index":0,"function":{"arguments":"name\\":\\"study-planner\\"}"}},{"index":1,"id":"call_up","type":"function","function":{"name":"memory_upsert","arguments":"{\\"layer\\":\\"profile\\",\\"category\\":\\"preference\\","}}]}}]}\n\n'
                'data: {"choices":[{"index":0,"delta":{"tool_calls":[{"index":1,"function":{"arguments":"\\"content\\":\\"偏好在早晨8点高效学习\\"}"}}]}}]}\n\n'
                'data: {"choices":[{"index":0,"delta":{},"finish_reason":"tool_calls"}]}\n\n'
                "data: [DONE]\n\n"
            )
            return httpx.Response(200, text=sse, headers={"content-type": "text/event-stream"})

        if turn_idx == 1:
            # Step 2: Model receives tool results and invokes memory_search
            msgs = body["messages"]
            assert any(m.get("role") == "tool" and m.get("tool_call_id") == "call_sk" for m in msgs)
            assert any(m.get("role") == "tool" and m.get("tool_call_id") == "call_up" for m in msgs)
            sse = (
                'data: {"choices":[{"index":0,"delta":{"tool_calls":[{"index":0,"id":"call_srch","type":"function","function":{"name":"memory_search","arguments":"{\\"query\\":\\"早晨\\",\\"limit\\":3}"}}]}}]}\n\n'
                'data: {"choices":[{"index":0,"delta":{},"finish_reason":"tool_calls"}]}\n\n'
                "data: [DONE]\n\n"
            )
            return httpx.Response(200, text=sse, headers={"content-type": "text/event-stream"})

        # Step 3: Final streamed assistant text
        sse = (
            'data: {"choices":[{"index":0,"delta":{"content":"已按你的早晨高效时段制定学习计划。"}}]}\n\n'
            "data: [DONE]\n\n"
        )
        return httpx.Response(200, text=sse, headers={"content-type": "text/event-stream"})

    client = TestClient(create_app(db_path=tmp_path / "agent.db", llm_transport=httpx.MockTransport(multi_step_handler)))
    client.post(
        "/api/providers",
        json={
            "id": "deepseek",
            "name": "DeepSeek",
            "base_url": "https://api.deepseek.com/v1",
            "api_key": "sk-test-longkey1234",
            "models": ["deepseek-chat"],
        },
    )
    conv = client.post("/api/conversations", json={"title": "Agent工具链测试"}).json()

    resp = client.post(
        "/api/chat/stream",
        json={
            "conversation_id": conv["id"],
            "provider_id": "deepseek",
            "model": "deepseek-chat",
            "content": "记住我喜欢早晨8点学习，并帮我规划课设进度",
        },
    )
    assert resp.status_code == 200
    frames = _parse_sse(resp.text)

    tool_frames = [data for ev, data in frames if ev == "tool_call"]
    assert len(tool_frames) == 6  # 3 tools x (running + done)
    done_tools = [tf for tf in tool_frames if tf["status"] == "done"]
    assert [tf["name"] for tf in done_tools] == ["load_skill", "memory_upsert", "memory_search"]
    for tf in done_tools:
        assert {"call_id", "name", "status", "result_preview"}.issubset(tf.keys())
        assert tf["result_preview"]

    # memory_updated emitted once from memory_upsert without duplicate post-turn Gate write
    mem_updates = [data for ev, data in frames if ev == "memory_updated"]
    assert len(mem_updates) == 1
    assert "早晨8点" in mem_updates[0]["memory"]["content"]
    assert len(client.get("/api/memories").json()) == 1

    # Persisted assistant message retains completed tool_calls
    saved_msgs = client.get(f"/api/conversations/{conv['id']}/messages").json()
    asst_msg = next(m for m in saved_msgs if m["role"] == "assistant")
    assert len(asst_msg["tool_calls"]) == 3
    assert "早晨高效时段" in asst_msg["content"]


def test_agent_bounded_max_steps_prevents_infinite_loop(tmp_path: Path):
    llm_calls = {"n": 0}

    def infinite_tool_handler(_request: httpx.Request) -> httpx.Response:
        idx = llm_calls["n"]
        llm_calls["n"] += 1
        sse = (
            f'data: {{"choices":[{{"index":0,"delta":{{"tool_calls":[{{"index":0,"id":"c_{idx}","type":"function","function":{{"name":"memory_search","arguments":"{{\\"query\\":\\"loop\\"}}"}}}}]}}}}]}}\n\n'
            "data: [DONE]\n\n"
        )
        return httpx.Response(200, text=sse, headers={"content-type": "text/event-stream"})

    repo = Repository(tmp_path / "loop.db")
    repo.init_db()
    embedder = MemoryEmbedder(use_bge_if_cached=False)
    skills = SkillLoader(Path(__file__).resolve().parents[2] / "skills")
    tools = build_default_tool_registry(repo, embedder, skills)
    llm = MultiProviderClient(transport=httpx.MockTransport(infinite_tool_handler))
    runner = AgentRunner(llm=llm, skills=skills, tools=tools, max_steps=5)

    prov = ProviderConfig(id="local", name="Local", base_url="http://127.0.0.1:11434/v1", models=["qwen"])
    events = list(
        runner.run_turn(
            provider=prov,
            model="qwen",
            system_prompt="SYS",
            history=[],
            user_content="无限循环测试",
            tool_context=ToolExecutionContext(conversation_id="c1", memory_enabled=True),
        )
    )
    assert llm_calls["n"] == 5
    done_tool_events = [e for e in events if e.kind == "tool_call" and e.tool_call and e.tool_call.status == "done"]
    assert len(done_tool_events) == 5
    text_deltas = [e.text_delta for e in events if e.kind == "text_delta"]
    assert any("上限" in t for t in text_deltas)


def test_scoped_tools_incognito_isolation_and_memory_forget(tmp_path: Path):
    repo = Repository(tmp_path / "tools.db")
    repo.init_db()
    embedder = MemoryEmbedder(use_bge_if_cached=False)
    skills = SkillLoader(Path(__file__).resolve().parents[2] / "skills")
    registry = build_default_tool_registry(repo, embedder, skills)

    # Normal context: upsert -> search -> forget
    conv = repo.create_conversation()
    source = repo.add_message(conv.id, "user", "请记住我的羽毛球习惯", memory_allowed=True)
    normal_ctx = ToolExecutionContext(conversation_id=conv.id, memory_enabled=True, source_message_id=source.id)
    up = registry.execute(
        "memory_upsert",
        {"layer": "episodic", "category": "habit", "content": "周末习惯去打羽毛球"},
        context=normal_ctx,
    )
    assert up["ok"] is True
    mem_id = up["memory"]["id"]

    # Incognito context: search, upsert, and forget are all strictly blocked
    incog_ctx = ToolExecutionContext(conversation_id="conv_incog", memory_enabled=False)
    assert registry.execute("memory_search", {"query": "羽毛球"}, context=incog_ctx)["ok"] is False
    assert (
        registry.execute(
            "memory_upsert",
            {"layer": "profile", "content": "无痕下不应写入"},
            context=incog_ctx,
        )["ok"]
        is False
    )
    assert registry.execute("memory_forget", {"keyword_or_id": mem_id}, context=incog_ctx)["ok"] is False
    assert len(repo.list_memories(active_only=True)) == 1

    # Normal context: forget by keyword archives cleanly
    forgotten = registry.execute("memory_forget", {"keyword_or_id": "羽毛球"}, context=normal_ctx)
    assert forgotten["ok"] is True
    assert mem_id in forgotten["archived_ids"]
    assert repo.list_memories(active_only=True) == []


def test_bge_local_cache_detection_and_offline_fallback(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    fake_bge = tmp_path / "bge-small-zh-v1.5"
    fake_bge.mkdir(parents=True)
    (fake_bge / "config.json").write_text('{"hidden_size": 512}', encoding="utf-8")
    (fake_bge / "model.safetensors").write_bytes(b"weights")

    assert resolve_cached_bge_dir(fake_bge) == fake_bge

    # 1. Without sentence_transformers installed, falls back cleanly to deterministic 512-d hash
    emb_fallback = MemoryEmbedder(use_bge_if_cached=True, model_dir=fake_bge)
    assert emb_fallback.resolved_model_dir == fake_bge
    assert emb_fallback.backend_name == "hash-512"
    vec = emb_fallback.encode("测试离线哈希回退", is_query=True)
    assert vec.shape == (EMBED_DIM,)
    assert abs(float(np.linalg.norm(vec)) - 1.0) < 1e-4

    # 2. When sentence_transformers is available, loads resolved local directory with local_files_only=True
    recorded: dict[str, Any] = {}

    class DummySentenceTransformer:
        def __init__(self, model_name_or_path: str, local_files_only: bool = False):
            recorded["path"] = model_name_or_path
            recorded["local_files_only"] = local_files_only

        def encode(self, payload: str, normalize_embeddings: bool = True) -> np.ndarray:
            recorded["last_payload"] = payload
            out = np.zeros(EMBED_DIM, dtype=np.float32)
            out[7] = 1.0
            return out

    fake_mod = ModuleType("sentence_transformers")
    fake_mod.SentenceTransformer = DummySentenceTransformer  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "sentence_transformers", fake_mod)

    emb_bge = MemoryEmbedder(use_bge_if_cached=True, model_dir=fake_bge)
    assert emb_bge.backend_name == "bge-small-zh-v1.5"
    assert recorded["path"] == str(fake_bge)
    assert recorded["local_files_only"] is True
    q_vec = emb_bge.encode("检索个人画像", is_query=True)
    assert q_vec[7] == 1.0
    assert str(recorded["last_payload"]).startswith("为这个句子生成表示")


def test_memory_gate_joblib_bundle_and_host_artifact_compatibility(tmp_path: Path):
    import joblib

    base_gate = MemoryGateClassifier()
    bundle_path = tmp_path / "gate_bundle.joblib"
    joblib.dump({"pipeline": base_gate.pipeline, "threshold": 0.42}, bundle_path)

    loaded_bundle = MemoryGateClassifier(model_path=bundle_path)
    assert loaded_bundle.threshold == pytest.approx(0.42)
    assert loaded_bundle.predict("我是计算机专业学生，喜欢用FastAPI").label == "profile"

    host_artifact = Path(__file__).resolve().parents[1] / "data" / "memory_gate.joblib"
    if host_artifact.is_file():
        prod_gate = MemoryGateClassifier(model_path=host_artifact)
        res = prod_gate.predict("哈哈哈好的谢谢你")
        assert res.label in {"skip", "profile", "episodic"}
