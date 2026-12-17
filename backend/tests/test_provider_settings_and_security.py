from contextlib import closing
import json
import sqlite3

import httpx
import pytest
from fastapi.testclient import TestClient

from db.repository import Repository
from llm.provider import MultiProviderClient
from main import create_app


BASE_URL = "https://fixture.example/v1"
KEY = "fixture-only-private-value-3f2c"


def _app(db, remote=None):
    return create_app(db_path=db, use_bge_if_cached=False, gate_model_path=db.with_suffix(".missing"),
                      llm_transport=httpx.MockTransport(remote) if remote else None)


def _provider(**changes):
    return {"id": "provider", "name": "Fixture", "base_url": BASE_URL, "models": ["fixture-model"], **changes}


def test_preset_contract_keeps_provider_table_empty(tmp_path):
    with TestClient(_app(tmp_path / "db.sqlite")) as client:
        response = client.get("/api/providers/presets")
        assert response.status_code == 200
        presets = response.json()
        assert [(item["id"], item["name"], item["protocol"], item["base_url"], item["default_models"],
                 item["requires_key"]) for item in presets] == [
            ("openai", "OpenAI 兼容", "openai", "https://api.openai.com/v1", ["gpt-4o-mini"], True),
            ("deepseek", "DeepSeek", "deepseek", "https://api.deepseek.com", ["deepseek-chat", "deepseek-reasoner"], True),
            ("gemini", "Gemini", "gemini", "https://generativelanguage.googleapis.com/v1beta/openai",
             ["gemini-2.5-flash"], True),
            ("ollama", "本地 Ollama", "ollama", "http://127.0.0.1:11434/v1", ["qwen3:4b-instruct-2507-q4_K_M"], False),
            ("siliconflow", "硅基流动", "openai", "https://api.siliconflow.cn/v1", ["Qwen/Qwen2.5-7B-Instruct"], True),
        ]
        assert all(set(item) == {"id", "name", "protocol", "base_url", "default_models", "requires_key"} for item in presets)
        assert client.get("/api/providers").json() == []


@pytest.mark.parametrize("action,key,same_target,status,expected", [
    ("keep", " ", True, 200, KEY),
    ("keep", "", False, 200, ""),
    ("keep", "new-key", True, 422, KEY),
    ("clear", " ", True, 200, ""),
    ("clear", "new-key", True, 422, KEY),
    ("replace", " new-key ", True, 200, "new-key"),
    ("replace", " new-key ", False, 200, "new-key"),
    ("replace", "  ", True, 422, KEY),
    (None, "", True, 200, KEY),
    (None, "", False, 200, ""),
    (None, "new-key", False, 200, "new-key"),
])
def test_saved_key_action_precedence(tmp_path, action, key, same_target, status, expected):
    db = tmp_path / "db.sqlite"
    with TestClient(_app(db)) as client:
        assert client.post("/api/providers", json=_provider(api_key=KEY)).status_code == 200
        base = "HTTPS://FIXTURE.example/v1/" if same_target else "https://fixture.example/other"
        patch = _provider(base_url=base, api_key=key, api_key_action=action, protocol="deepseek")
        response = client.post("/api/providers", json=patch)
        assert response.status_code == status
        assert KEY not in response.text and "new-key" not in response.text and '"api_key"' not in response.text
        if status == 200:
            assert response.json()["has_key"] == bool(expected)
            assert client.get("/api/providers").json()[0]["protocol"] == "deepseek"
    assert Repository(db).get_provider_config("provider").api_key == expected


def test_validation_never_serializes_request_data(tmp_path):
    def unexpected_request(_request):
        pytest.fail("validation must fail before an upstream request")

    with TestClient(_app(tmp_path / "db.sqlite", unexpected_request)) as client:
        responses = [
            client.post("/api/providers", json=_provider(api_key=KEY * 25)),
            client.post("/api/providers", json=_provider(protocol=KEY, api_key=KEY)),
            client.post("/api/providers/test", json={"base_url": f"{KEY}://fixture.example", "api_key": KEY}),
            client.post("/api/providers/test", content=f'{{"api_key":"{KEY}"', headers={"Content-Type": "application/json"}),
            client.post("/api/conversations", json={"active_skills": ["/" + KEY]}),
            client.post("/api/providers/test", json={"base_url": "http://169.254.169.254", "api_key": KEY}),
        ]
        for response in responses:
            assert response.status_code == 422
            assert KEY not in response.text and '"input"' not in response.text and '"api_key"' not in response.text
        for path, data in (("/api/providers", _provider()), ("/api/providers/test", {})):
            response = client.post(path, json={**data, "base_url": BASE_URL + "/chat/completions/", "api_key": KEY})
            assert response.status_code == 422
            assert "/chat/completions" in response.text and "基础地址" in response.text
            assert KEY not in response.text


@pytest.mark.parametrize("body", [[], {}, {"data": None}, {"data": "fixture-model"}, {"data": {"id": "fixture-model"}}])
def test_models_probe_requires_data_array(tmp_path, body):
    def remote(request):
        assert request.method == "GET" and str(request.url) == BASE_URL + "/models"
        return httpx.Response(200, json=body)

    with TestClient(_app(tmp_path / "db.sqlite", remote)) as client:
        response = client.post("/api/providers/test", json={"base_url": BASE_URL})
        assert response.status_code == 400
        assert "data" in response.json()["detail"]


def test_chat_probe_is_minimal_non_persistent_and_never_claims_tool_support(tmp_path):
    requests = []

    def remote(request):
        requests.append(request)
        assert str(request.url) == BASE_URL + "/chat/completions" and request.method == "POST"
        payload = json.loads(request.content)
        assert payload["model"] == "fixture-model" and payload["max_tokens"] == 1 and payload["stream"] is False
        assert "tools" not in payload and len(payload["messages"]) == 1
        return httpx.Response(200, json={"choices": [{"message": {"content": "OK"}}]})

    db = tmp_path / "db.sqlite"
    with TestClient(_app(db, remote)) as client:
        probe = {"base_url": BASE_URL, "api_key": KEY, "probe_mode": "chat"}
        assert client.post("/api/providers/test", json=probe).status_code == 422
        result = client.post("/api/providers/test", json={**probe, "model": " fixture-model "})
        assert result.status_code == 200
        assert result.json() == {"ok": True, "models": ["fixture-model"], "probe_scope": "chat",
                                 "tool_support": "unverified", "message": "模型实测可连通"}
        assert len(requests) == 1 and requests[0].headers["Authorization"] == f"Bearer {KEY}"
        assert client.get("/api/providers").json() == []
        assert client.get("/api/conversations").json() == []
    with closing(sqlite3.connect(db)) as conn:
        assert conn.execute("SELECT COUNT(*) FROM messages").fetchone() == (0,)


def test_loopback_always_ignores_proxy_environment(monkeypatch):
    seen = []
    real_client = httpx.Client

    def observe(**kwargs):
        seen.append((kwargs["trust_env"], kwargs["follow_redirects"]))
        return real_client(**kwargs)

    monkeypatch.setattr(httpx, "Client", observe)
    monkeypatch.delenv("MEMORYCHAT_TRUST_ENV", raising=False)
    monkeypatch.setenv("MEMORYCHAT_ALLOW_LOCAL", "1")
    llm = MultiProviderClient(httpx.MockTransport(lambda _: httpx.Response(200, json={"data": []})))
    assert llm.test_connection(BASE_URL).models == []
    monkeypatch.setenv("MEMORYCHAT_TRUST_ENV", "yes")
    llm.test_connection(BASE_URL)
    for base in ("http://localhost:11434/v1", "http://127.0.0.2:11434/v1", "http://[::1]/v1", "http://[::ffff:127.0.0.1]/v1"):
        assert llm.test_connection(base).ok
    assert seen == [(False, False), (True, False)] + [(False, False)] * 4


def _sse(*deltas):
    return httpx.Response(200, headers={"Content-Type": "text/event-stream"}, text="".join(
        f"data: {json.dumps({'choices': [{'delta': delta}]})}\n\n" for delta in deltas
    ) + "data: [DONE]\n\n")


@pytest.mark.parametrize("streaming", [True, False])
def test_deepseek_reasoning_streams_only_as_reasoning_delta_not_text_or_storage(tmp_path, streaming):
    requests = []
    private = "never-store-this-reasoning"
    final_reasoning = "also-private-final-reasoning"

    def remote(request):
        payload = json.loads(request.content)
        requests.append(payload)
        if len(requests) == 1:
            tool = {"id": "lookup-1", "type": "function",
                    "function": {"name": "load_skill", "arguments": '{"skill_name":"fixture"}'}}
            if streaming:
                return _sse({"reasoning_content": private[:10]}, {"reasoning_content": private[10:]},
                            {"tool_calls": [{**tool, "index": 0}]})
            return httpx.Response(200, json={"choices": [{"message": {"reasoning_content": private, "tool_calls": [tool]}}]})
        if len(requests) == 2:
            assistant, tool = payload["messages"][-2:]
            assert assistant["reasoning_content"] == private and assistant["content"] is None
            assert assistant["tool_calls"][0]["id"] == tool["tool_call_id"] == "lookup-1"
            return _sse({"reasoning_content": final_reasoning}, {"content": "visible answer"})
        assert all("reasoning_content" not in message for message in payload["messages"])
        return _sse({"content": "new answer"})

    def parse_sse(raw: str) -> list[tuple[str, dict]]:
        parsed = []
        for block in raw.strip().split("\n\n"):
            lines = block.splitlines()
            if len(lines) >= 2 and lines[0].startswith("event:") and lines[1].startswith("data:"):
                parsed.append((lines[0].split(":", 1)[1].strip(), json.loads(lines[1].split(":", 1)[1].strip())))
        return parsed

    db = tmp_path / "db.sqlite"
    with TestClient(_app(db, remote)) as client:
        assert client.post("/api/providers", json=_provider(protocol="deepseek")).status_code == 200
        cid = client.post("/api/conversations", json={"memory_enabled": False}).json()["id"]
        for turn_idx, (user_message, answer) in enumerate((("first question", "visible answer"), ("next question", "new answer"))):
            response = client.post("/api/chat/stream", json={"conversation_id": cid, "content": user_message})
            assert "event: done" in response.text and answer in response.text
            events = parse_sse(response.text)
            visible_text = "".join(data.get("delta", "") for kind, data in events if kind == "text_delta")
            reasoning_text = "".join(data.get("delta", "") for kind, data in events if kind == "reasoning_delta")
            assert visible_text == answer
            assert private not in visible_text and final_reasoning not in visible_text
            if turn_idx == 0:
                assert private in reasoning_text and final_reasoning in reasoning_text
            else:
                assert reasoning_text == ""
        history = client.get(f"/api/conversations/{cid}/messages")
        assert private not in history.text and final_reasoning not in history.text
        assert [m["content"] for m in history.json() if m["role"] == "assistant"] == ["visible answer", "new answer"]
    with closing(sqlite3.connect(db)) as conn:
        assert private not in "".join(conn.iterdump()) and final_reasoning not in "".join(conn.iterdump())


def test_title_update_preserves_model_route_changed_during_chat(tmp_path):
    db = tmp_path / "db.sqlite"
    cid = ""

    def remote(_request):
        Repository(db).update_conversation(cid, active_provider_id="alternate", active_model="alternate-model")
        return _sse({"content": "visible answer"})

    with TestClient(_app(db, remote)) as client:
        assert client.post("/api/providers", json=_provider()).status_code == 200
        assert client.post("/api/providers", json=_provider(id="alternate", models=["alternate-model"])).status_code == 200
        cid = client.post("/api/conversations", json={"active_provider_id": "provider", "active_model": "fixture-model"}).json()["id"]
        response = client.post("/api/chat/stream", json={"conversation_id": cid, "content": "给本轮对话起标题"})
        assert "event: done" in response.text
        conversation = client.get("/api/conversations").json()[0]
        assert conversation["title"] == "给本轮对话起标题"
        assert (conversation["active_provider_id"], conversation["active_model"]) == ("alternate", "alternate-model")
