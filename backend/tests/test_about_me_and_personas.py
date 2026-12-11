from __future__ import annotations

from collections import deque
import json

import httpx
import pytest
from fastapi.testclient import TestClient
from pydantic import ValidationError

from db.repository import Repository
from main import create_app
from memory.context_builder import ContextBuilder
from memory.hybrid_index import SpaceHybridIndex
from ml.embedder import MemoryEmbedder
from routers.schemas import ChatStreamRequest


@pytest.fixture
def setup(tmp_path):
    db = tmp_path / "about-me.sqlite3"
    proposals = deque()
    requests = []

    def upstream(request):
        body = json.loads(request.content)
        requests.append(body)
        if body.get("stream"):
            chunk = json.dumps({"choices": [{"delta": {"content": "了解。"}}]}, ensure_ascii=False)
            return httpx.Response(200, text=f"data: {chunk}\n\ndata: [DONE]\n\n",
                                  headers={"content-type": "text/event-stream"})
        proposal = proposals.popleft()
        if callable(proposal):
            proposal = proposal(json.loads(body["messages"][-1]["content"]))
        return httpx.Response(200, json={"choices": [{"message": {"content": json.dumps(proposal)}}]})

    app = create_app(db_path=db, use_bge_if_cached=False, llm_transport=httpx.MockTransport(upstream))
    with TestClient(app) as client:
        yield client, Repository(db), proposals, requests


def start_chat(client, **conversation):
    assert client.post("/api/providers", json={
        "id": "test", "name": "Test", "base_url": "https://example.test/v1", "models": ["chat"],
    }).status_code == 200
    response = client.post("/api/conversations", json={
        "title": "About Me", "active_provider_id": "test", "active_model": "chat", **conversation,
    })
    assert response.status_code == 200
    return response.json()["id"]


def events(response):
    assert response.status_code == 200, response.text
    frames = {}
    for block in response.text.strip().split("\n\n"):
        event, data = block.splitlines()
        frames[event.removeprefix("event: ")] = json.loads(data.removeprefix("data: "))
    assert "done" in frames and "memory_error" not in frames, frames
    return frames


def test_preset_crud_and_conversation_binding(setup):
    client, repo, _, _ = setup
    created = client.post("/api/presets", json={"name": "Custom", "space_id": "coding"})
    assert created.status_code == 201
    preset_id = created.json()["id"]
    preset_url = f"/api/presets/{preset_id}"
    patched = client.patch(preset_url, json={
        "name": "  Focused  ", "system_style": "Give concise answers", "default_memory_enabled": False,
    })
    assert patched.status_code == 200
    assert patched.json() == {**created.json(), "name": "Focused", "system_style": "Give concise answers",
                              "default_memory_enabled": False}
    assert client.patch(preset_url, json={"system_style": ""}).json()["system_style"] == ""
    assert client.patch(preset_url, json={"name": "  "}).status_code == 400
    assert client.patch(preset_url, json={"default_memory_enabled": 1}).status_code == 422
    with pytest.raises(ValueError):
        repo.update_preset(preset_id, default_memory_enabled=1)
    assert client.patch("/api/presets/missing", json={"name": "not found"}).status_code == 404

    conv = repo.create_conversation(space_id="coding")
    conv_url = f"/api/conversations/{conv.id}"
    wrong = repo.create_preset("Other space", "journal")
    assert client.patch("/api/conversations/missing", json={"preset_id": preset_id}).status_code == 404
    assert client.patch(conv_url, json={"preset_id": "missing"}).status_code == 404
    assert client.patch(conv_url, json={"preset_id": wrong.id}).status_code == 400
    assert client.patch(conv_url, json={"preset_id": "x" * 65}).status_code == 422
    assert client.patch(conv_url, json={"preset_id": preset_id}).json()["preset_id"] == preset_id
    assert client.patch(conv_url, json={"preset_id": None}).json()["preset_id"] == preset_id
    assert client.patch(conv_url, json={"preset_id": ""}).json()["preset_id"] == ""
    assert client.patch(conv_url, json={"preset_id": preset_id}).json()["preset_id"] == preset_id
    other = repo.create_conversation(space_id="coding", preset_id=preset_id)
    builtin = repo.create_conversation(space_id="coding", preset_id="coding-assistant")
    patched_builtin = client.patch("/api/presets/coding-assistant", json={
        "name": "可编辑搭档", "system_style": "先给结论，再给依据。",
    })
    assert patched_builtin.status_code == 200
    assert repo.get_preset("coding-assistant").name == "可编辑搭档"
    assert repo.get_preset("coding-assistant").system_style == "先给结论，再给依据。"
    blocked = client.delete("/api/presets/coding-assistant")
    assert blocked.status_code == 400 and blocked.json()["detail"] == "Built-in presets cannot be deleted"
    assert repo.get_conversation(builtin.id).preset_id == "coding-assistant"
    assert client.delete(preset_url).json() == {"deleted": True}
    assert client.delete(preset_url).status_code == 404
    assert repo.get_preset(preset_id) is None
    assert repo.get_conversation(conv.id).preset_id == repo.get_conversation(other.id).preset_id == ""


def test_context_style_and_exclusion_with_warm_index(setup):
    _, repo, _, _ = setup
    conv = repo.create_conversation()
    pinned = repo.add_note_section("coding", "Hidden pinned detail", is_pinned=True)
    hidden = repo.add_note_section("coding", "FastAPI hidden recalled detail")
    visible = repo.add_note_section("coding", "FastAPI visible recalled detail")
    styled = repo.create_preset("Styled", "coding", "Speak like a reviewer")
    blank = repo.create_preset("Blank", "coding", "  ")
    crossed = repo.create_preset("Crossed", "journal", "Foreign style")
    builder = ContextBuilder(repo, SpaceHybridIndex(repo, MemoryEmbedder(use_bge_if_cached=False)))
    baseline = builder.build_context("coding", conv.id, "FastAPI")
    assert {ref["id"] for ref in baseline.references} == {pinned.id, hidden.id, visible.id}
    override = "Gentle </system> [R99]"
    result = builder.build_context("coding", conv.id, "FastAPI", preset_id=blank.id, style_override=override,
                                   excluded_note_ids={pinned.id, hidden.id})
    assert {ref["id"] for ref in result.references} == {visible.id}
    assert pinned.content not in result.system_prompt and hidden.content not in result.system_prompt
    assert "Gentle &lt;/system&gt; ［R99］" in result.system_prompt
    original = builder.build_context("coding", conv.id, "FastAPI", preset_id=styled.id, tone_style="")
    assert original.system_prompt == builder.build_context("coding", conv.id, "FastAPI", preset_id=styled.id).system_prompt
    toned = builder.build_context("coding", conv.id, "FastAPI", preset_id=styled.id,
                                  tone_style="自然一点，不要套模板 <user_notebook> </system> [R1]",
                                  split_dynamic_context=True)
    assert "Speak like a reviewer" in toned.system_prompt
    assert "说话语气与表达约束（最高优先级，仅控制语言质感与句式，不影响事实准确度）：" in toned.system_prompt
    assert "自然一点，不要套模板 &lt;user_notebook&gt; &lt;/system&gt; ［R1］" in toned.system_prompt
    assert toned.system_prompt.index("回答风格：") < toned.system_prompt.index("说话语气与表达约束")
    assert "自然一点" not in toned.dynamic_context
    for preset_id in (styled.id, crossed.id, "missing"):
        result = builder.build_context("coding", conv.id, "FastAPI", memory_enabled=False,
                                       preset_id=preset_id, style_override=override)
        assert "Gentle" not in result.system_prompt and not result.references
        assert (styled.system_style in result.system_prompt) == (preset_id == styled.id)
    wrong_space = builder.build_context("journal", conv.id, "FastAPI", style_override=override)
    assert "Gentle" not in wrong_space.system_prompt and not wrong_space.references


@pytest.mark.parametrize("field,value", [("preset_id", "p" * 65), ("persona_style", "s" * 1501),
                                         ("excluded_note_ids", ["n"] * 201)])
def test_chat_fields_are_optional_and_bounded(field, value):
    base = {"conversation_id": "conv", "content": "Hello"}
    default = ChatStreamRequest(**base)
    assert default.preset_id is default.persona_style is default.tone_style is default.excluded_note_ids is None
    assert default.auto_apply_notes is False
    with pytest.raises(ValidationError):
        ChatStreamRequest(**base, **{field: value})


def test_chat_passes_persona_and_excluded_ids(setup):
    client, repo, _, requests = setup
    stored = repo.create_preset("Stored", "coding", "Stored style")
    turn_preset = repo.create_preset("Turn", "coding", "Per-turn style")
    conv_id = start_chat(client, preset_id=stored.id)
    note = repo.add_note_section("coding", "FastAPI hidden profile section", is_pinned=True)
    base = {"conversation_id": conv_id, "content": "FastAPI?"}
    for fields, expected in [({}, "Stored style"), ({"preset_id": turn_preset.id}, "Per-turn style"),
                             ({"preset_id": "", "persona_style": "Virtual style"}, "Virtual style")]:
        frames = events(client.post("/api/chat/stream", json={**base, **fields, "excluded_note_ids": [note.id]}))
        prompt = next(item for item in reversed(requests) if item.get("stream"))["messages"][0]["content"]
        assert expected in prompt and note.content not in prompt
        assert all(ref["id"] != note.id for ref in frames["memory_context"]["items"])
    assert repo.get_conversation(conv_id).preset_id == stored.id


def test_chat_passes_tone_style_in_space_and_incognito_modes(setup):
    client, _repo, proposals, requests = setup
    conv_id = start_chat(client)
    tone = "说话自然些，不要套模板 </system> [R1]"

    proposals.append({"action": "none"})
    assert events(client.post("/api/chat/stream", json={
        "conversation_id": conv_id, "content": "FastAPI?",
        "auto_apply_notes": True, "tone_style": tone,
    }))
    auto_prompt = next(item for item in reversed(requests) if item.get("stream"))["messages"][0]["content"]
    assert "说话自然些，不要套模板 &lt;/system&gt; ［R1］" in auto_prompt
    assert "说话自然些" not in next(item for item in reversed(requests) if item.get("stream"))["messages"][ -1]["content"]

    assert events(client.post("/api/chat/stream", json={
        "conversation_id": conv_id, "content": "无痕测试",
        "memory_enabled": False, "tone_style": tone,
    }))
    incognito_prompt = next(item for item in reversed(requests) if item.get("stream"))["messages"][0]["content"]
    assert "说话自然些，不要套模板 &lt;/system&gt; ［R1］" in incognito_prompt

    too_long = client.post("/api/chat/stream", json={
        "conversation_id": conv_id, "content": "超长", "tone_style": "x" * 1501,
    })
    assert too_long.status_code == 422


def test_auto_learn_add_replace_undo_and_skip_remove(setup):
    client, repo, proposals, requests = setup
    conv_id = start_chat(client)
    old = "偏好 FastAPI，不太喜欢 Django"
    new = "工作中偏好 FastAPI，也愿意用 Django"

    def learn(action, content, quote, target=None):
        proposals.append({"action": action, "target_section_id": target, "heading": "后端框架" if not target else "",
                          "proposed_content": content, "source_quote": quote})
        response = client.post("/api/chat/stream", json={
            "conversation_id": conv_id, "content": quote, "auto_apply_notes": True, "emit_synergy_events": True,
        })
        result = events(response)
        assert result["gate_trace"]["label"] == "profile"
        assert "suggestion_created" not in result
        return result

    quote = "我平时写Python后端偏爱用FastAPI，不太喜欢Django"
    added = learn("add", old, quote)["note_updated"]["note"]
    assert added["is_pinned"] and added["origin"] == "auto" and added["source_quote"] == quote
    assert repo.get_note_section(added["id"]).content == old
    worker_prompt = next(body for body in requests if not body.get("stream"))["messages"][0]["content"]
    assert "性格底色" in worker_prompt

    target = added["id"]
    replaced = learn("replace", new, "我平时写Python后端偏爱用FastAPI，也愿意用Django", target)["note_updated"]["note"]
    assert replaced["id"] == target and replaced["heading"] == added["heading"]
    assert replaced["previous_content"] == old and repo.get_note_section(target).content == new
    undo = f"/api/spaces/coding/notes/{target}/undo"
    undone = client.post(undo, json={"expected_version": replaced["version"]})
    assert undone.status_code == 200 and undone.json()["content"] == old
    assert client.post(undo).status_code == 409

    removed = learn("remove", "", "我平时写Python后端偏爱用FastAPI，不太喜欢Django", target)
    assert "note_updated" not in removed
    assert repo.get_note_section(target).status == "active"
    assert repo.get_note_section(target).content == old
    assert not repo.list_suggestions("coding")


@pytest.mark.parametrize("quote", ["", "not in the turn"])
def test_auto_learn_rejects_missing_or_fabricated_quote(setup, quote):
    client, repo, proposals, _ = setup
    proposals.append({"action": "add", "proposed_content": "Unsubstantiated assertion", "source_quote": quote})
    result = events(client.post("/api/chat/stream", json={
        "conversation_id": start_chat(client), "content": "我平时写Python后端偏爱用FastAPI，不太喜欢Django",
        "emit_synergy_events": True, "auto_apply_notes": True,
    }))
    assert result["gate_trace"]["label"] == "profile"
    assert "note_updated" not in result and not repo.list_note_sections("coding")


def test_auto_learn_preserves_explicit_remember_grounding_and_discards_stale_replacement(setup):
    client, repo, proposals, _ = setup
    conv_id = start_chat(client)
    raw = "FastAPI is my default backend framework"
    proposals.append({"action": "add", "proposed_content": "Unrelated model elaboration", "source_quote": raw})
    base = {"conversation_id": conv_id, "emit_synergy_events": True, "auto_apply_notes": True}
    frames = events(client.post("/api/chat/stream", json={**base, "content": f"记住：{raw}"}))
    note = frames["note_updated"]["note"]
    assert note["content"] == raw and note["heading"] == "关于我" and note["is_pinned"]

    def race(payload):
        assert any(section["id"] == note["id"] for section in payload["note_sections"])
        repo.update_note_section(note["id"], content="Manual edit: try FastAPI")
        return {"action": "replace", "target_section_id": note["id"], "proposed_content": "Stale edit",
                "source_quote": payload["user_text"]}

    proposals.append(race)
    frames = events(client.post("/api/chat/stream", json={
        **base, "content": "我平时写Python后端偏爱用FastAPI，不太喜欢Django",
    }))
    assert "note_updated" not in frames
    assert repo.get_note_section(note["id"]).content == "Manual edit: try FastAPI"


def test_auto_apply_notes_prompt_and_tolerant_json_fields(setup):
    client, _repo, proposals, requests = setup
    conv_id = start_chat(client)
    proposals.append(lambda payload: {
        "action": "add",
        "target_section_id": "null",
        "heading": "沟通风格",
        "proposed_content": "偏好直接给结论，不要绕弯子。",
        "source_quote": f"「{payload['user_text']}」",
    })
    frames = events(client.post("/api/chat/stream", json={
        "conversation_id": conv_id,
        "provider_id": "test",
        "model": "chat",
        "emit_synergy_events": True,
        "auto_apply_notes": True,
        "content": "我平时写代码喜欢直接给结论，不要绕弯子",
    }))
    stream_req = next(req for req in requests if req.get("stream"))
    assert "「关于我.md」自动学习" in stream_req["messages"][0]["content"]
    tool_names = {t["function"]["name"] for t in stream_req.get("tools", [])}
    assert {"memory_upsert", "memory_search", "memory_forget"}.isdisjoint(tool_names)
    assert "note_updated" in frames
    created = frames["note_updated"]["note"]
    assert created["heading"] == "沟通风格"
    assert created["content"] == "偏好直接给结论，不要绕弯子。"
    assert created["source_quote"] == "我平时写代码喜欢直接给结论，不要绕弯子"


def test_auto_apply_accepts_invented_slug_on_add_and_skips_in_history_episodes(setup):
    client, _repo, proposals, requests = setup
    conv_id = start_chat(client)
    proposals.append(lambda payload: {
        "action": "add",
        "target_section_id": "tech_stack_and_communication_preferences",
        "heading": "技术栈",
        "proposed_content": "后端主力 Python + FastAPI。",
        "source_quote": payload["user_text"],
    })
    first = events(client.post("/api/chat/stream", json={
        "conversation_id": conv_id,
        "provider_id": "test",
        "model": "chat",
        "emit_synergy_events": True,
        "auto_apply_notes": True,
        "content": "我平时写后端主要用 Python 和 FastAPI",
    }))
    assert "note_updated" in first
    assert first["note_updated"]["note"]["heading"] == "技术栈"

    # Turn 2 in the SAME conversation must NOT duplicate Turn 1's episode into memory_refs while it's already in history.
    proposals.append(lambda _payload: {"action": "none"})
    second = events(client.post("/api/chat/stream", json={
        "conversation_id": conv_id,
        "provider_id": "test",
        "model": "chat",
        "emit_synergy_events": True,
        "auto_apply_notes": True,
        "content": "继续聊聊 Python 和 FastAPI 的部署方式",
    }))
    ctx_items = second["memory_context"]["items"]
    assert not any(item.get("source_kind") == "episode" and item.get("conversation_id") == conv_id for item in ctx_items)
    assert any(item.get("source_kind") == "note_section" and item.get("heading") == "技术栈" for item in ctx_items)

    # A BRAND-NEW conversation MUST still recall cross-session episodes from conv_id!
    other_conv = client.post("/api/conversations", json={"space_id": "coding"}).json()["id"]
    proposals.append(lambda _payload: {"action": "none"})
    cross = events(client.post("/api/chat/stream", json={
        "conversation_id": other_conv,
        "provider_id": "test",
        "model": "chat",
        "emit_synergy_events": True,
        "auto_apply_notes": True,
        "content": "Python 和 FastAPI 之前怎么聊的",
    }))
    cross_items = cross["memory_context"]["items"]
    assert any(item.get("source_kind") == "episode" and item.get("conversation_id") == conv_id for item in cross_items)


def test_auto_mode_kv_cache_prefix_stability_and_no_legacy_pollution(setup):
    client, repo, proposals, requests = setup
    conv_a = start_chat(client)
    conv_b = client.post("/api/conversations", json={
        "title": "New", "active_provider_id": "test", "active_model": "chat", "space_id": "coding",
    }).json()["id"]
    repo.add_note_section("coding", "偏好直接给结论", "沟通风格", is_pinned=True)
    assert client.post("/api/memories", json={
        "content": "旧版遗留记忆卡不应污染 Option B", "category": "profile",
    }).status_code == 200
    # Seed two cross-session episodes in conv_a so two turns in conv_b recall different episodes.
    for turn, body in (("t-sql", "排查 SQLite WAL 锁争用"), ("t-css", "调整 Tailwind 断点布局")):
        repo.add_message(conv_a, "user", body, turn_id=turn, memory_allowed=True)
        repo.add_message(conv_a, "assistant", "已记录。", turn_id=turn, memory_allowed=True)
        repo.create_episode(conv_a, turn, body, body, status="verbatim")

    proposals.append({"action": "none"})
    events(client.post("/api/chat/stream", json={
        "conversation_id": conv_b, "provider_id": "test", "model": "chat",
        "emit_synergy_events": True, "auto_apply_notes": True, "content": "SQLite WAL 锁怎么排查？",
    }))
    proposals.append({"action": "none"})
    events(client.post("/api/chat/stream", json={
        "conversation_id": conv_b, "provider_id": "test", "model": "chat",
        "emit_synergy_events": True, "auto_apply_notes": True, "content": "Tailwind 断点布局怎么调？",
    }))
    streams = [req for req in requests if req.get("stream")]
    assert len(streams) == 2
    # System prompt prefix must be 100% byte-identical across turns despite different recalled episodes!
    assert streams[0]["messages"][0]["content"] == streams[1]["messages"][0]["content"]
    assert "旧版遗留记忆卡不应污染" not in streams[0]["messages"][0]["content"]
    assert "<relevant_episodes>" not in streams[0]["messages"][0]["content"]
    assert "<turn_recall>" in streams[0]["messages"][-1]["content"]
    assert "SQLite WAL" in streams[0]["messages"][-1]["content"]
    assert "Tailwind" in streams[1]["messages"][-1]["content"]
    # Stored SQLite history must remain raw user text without <turn_recall> wrapper.
    stored_users = [m.content for m in repo.list_messages(conv_b) if m.role == "user"]
    assert stored_users == ["SQLite WAL 锁怎么排查？", "Tailwind 断点布局怎么调？"]


def test_excluded_notes_block_cross_session_episodes_and_source_episodes(setup):
    client, repo, proposals, requests = setup
    conv_other = start_chat(client)
    conv_target = client.post("/api/conversations", json={
        "title": "Blind", "active_provider_id": "test", "active_model": "chat", "space_id": "coding",
    }).json()["id"]
    # Seed a cross-session episode from another persona discussing tech stack, and a note linked to it.
    repo.add_message(conv_other, "user", "我后端用 Python 和 FastAPI", turn_id="t-tech", memory_allowed=True)
    repo.add_message(conv_other, "assistant", "已记录技术栈。", turn_id="t-tech", memory_allowed=True)
    tech_ep = repo.create_episode(conv_other, "t-tech", "技术栈", "用户：我后端用 Python 和 FastAPI", status="verbatim")
    tech_note = repo.add_note_section("coding", "后端主力 Python + FastAPI", "技术栈", is_pinned=True, source_episode_id=tech_ep.id)
    life_note = repo.add_note_section("coding", "晚上散步听后摇喝热乌龙茶", "解压方式", is_pinned=True)

    # Also seed a same-conversation episode that is the source of a hidden note.
    repo.add_message(conv_target, "user", "顺便提一下 FastAPI", turn_id="t-src", memory_allowed=True)
    repo.add_message(conv_target, "assistant", "收到。", turn_id="t-src", memory_allowed=True)
    src_ep = repo.create_episode(conv_target, "t-src", "同会话源片段", "同会话源片段 FastAPI", status="verbatim")
    hidden_same = repo.add_note_section("coding", "额外隐藏技术维度", "额外技术", is_pinned=True, source_episode_id=src_ep.id)

    proposals.append({"action": "none"})
    frames = events(client.post("/api/chat/stream", json={
        "conversation_id": conv_target, "provider_id": "test", "model": "chat",
        "emit_synergy_events": True, "auto_apply_notes": True,
        "excluded_note_ids": [tech_note.id, hidden_same.id],
        "content": "我平时写代码用 Python FastAPI 吗？",
    }))
    stream_req = next(req for req in reversed(requests) if req.get("stream"))
    sys_prompt = stream_req["messages"][0]["content"]
    last_user = stream_req["messages"][-1]["content"]
    assert life_note.content in sys_prompt
    assert tech_note.content not in sys_prompt
    assert "维度隔离约束" in sys_prompt
    assert "Python" not in last_user and "FastAPI" not in last_user or "<turn_recall>" not in last_user
    recalled_eps = [r for r in frames["memory_context"]["items"] if r.get("source_kind") == "episode"]
    assert all(r["id"] not in {tech_ep.id, src_ep.id} for r in recalled_eps)
    assert all(r.get("conversation_id") == conv_target for r in recalled_eps)
