import json
from copy import deepcopy
from threading import Event, Lock
from time import monotonic, sleep

import pytest
from fastapi.testclient import TestClient

from lab.app import create_app
from lab.embedding import EmbeddingUnavailable


REMEMBER = "记住：我的风筝试验暗号是 KITE-EMBER-417。"
KITE_CODE = "KITE-EMBER-417"
PRIVATE_CODE = "PRIVATE-ORCHID-819"
PRIVATE_REPLY_CODE = "PRIVATE-REPLY-701"
DOC_CODE = "DOC-LANTERN-296"
RECALL = "我的风筝试验暗号是什么？"
ORGANIZE_PREFIX = "MemoryChat Lab task: "
DOC_QUERY = "请核对玻璃灯维护资料是否可用。"
DOC_ECHO_QUERY = "请原样告诉我玻璃灯维护资料里的暗号。"
EPISODE_CODE = "BELL-TRACE-172"
EPISODE_QUERY = "玻璃风铃的校准暗号是什么？"
EXPERIENCE_TEXT = "已记录本次风筝试验经历。"


class RecordingModel:
    """确定性应答并记录完整模型请求，避免只验证 API 声称注入了什么。"""

    def __init__(self):
        self._calls = []
        self._lock = Lock()
        self.before_json = None

    @property
    def calls(self):
        with self._lock:
            return list(self._calls)

    def complete(self, messages, *, json_mode=False):
        messages = deepcopy(messages)
        with self._lock:
            self._calls.append((json_mode, messages))
        prompt = transcript(messages)
        if json_mode:
            header = messages[0]["content"].splitlines()[0]
            assert header.startswith(ORGANIZE_PREFIX), header
            task = header.removeprefix(ORGANIZE_PREFIX)
            if self.before_json:
                self.before_json(task, prompt)
            return self.organize(task, json.loads(messages[1]["content"]))
        last = messages[-1]["content"]
        if PRIVATE_CODE in last:
            return PRIVATE_REPLY_CODE
        if last == RECALL:
            return KITE_CODE if KITE_CODE in prompt else "我不知道这个暗号。"
        if last == DOC_ECHO_QUERY:
            return DOC_CODE if DOC_CODE in prompt else "找不到玻璃灯维护暗号。"
        if last == DOC_QUERY:
            return "已找到灯具资料。" if DOC_CODE in prompt else "未找到灯具资料。"
        return "已收到这一轮。"

    @staticmethod
    def organize(task, data):
        if task == "experience":
            result = {"summary": EXPERIENCE_TEXT}
        elif task == "summary":
            result = {"summary": "已整理公开的试验进度。"}
        elif task == "suggestion":
            result = {
                "action": "append" if REMEMBER in data["user_text"] else "none",
                "target": "",
                "replacement": f"风筝试验的暗号为 {KITE_CODE}。",
                "source_quote": REMEMBER,
            }
        else:
            raise AssertionError(f"未知整理任务：{task!r}")
        return json.dumps(result, ensure_ascii=False)

    def chat_prompt(self, text):
        matching = [
            messages for structured, messages in self.calls
            if not structured and messages[-1]["content"] == text
        ]
        assert matching, f"未观察到对 {text!r} 的模型请求"
        return transcript(matching[-1])


def transcript(messages):
    return json.dumps(messages, ensure_ascii=False)


class KeywordOnlyEmbedder:
    """禁止访问本机权重，让实验检索执行真实的关键词退化路径。"""

    def health(self):
        return {"backend": "keyword-only", "semantic": False, "reason": "test"}

    def encode_query(self, text):
        raise EmbeddingUnavailable("测试禁用语义模型")

    def encode_documents(self, texts):
        raise EmbeddingUnavailable("测试禁用语义模型")


@pytest.fixture
def lab(tmp_path):
    model = RecordingModel()
    app = create_app(
        db_path=tmp_path / "journey.sqlite", model_client=model,
        embedder=KeywordOnlyEmbedder(),
    )
    with TestClient(app) as client:
        assert state(client)["model"]["configured"]
        yield client, model


def payload(response):
    assert response.is_success, response.text
    return response.json()


def state(client, space=None, conversation=None):
    return payload(client.get("/api/state", params={
        key: value for key, value in {
            "space_id": space, "conversation_id": conversation,
        }.items() if value is not None
    }))


def new_space(client, name):
    return payload(client.post("/api/spaces", json={"name": name}))["id"]


def new_conversation(client, space, title):
    return payload(client.post("/api/conversations", json={
        "space_id": space, "title": title,
    }))["id"]


def chat(client, conversation, text, *, memory=True):
    return payload(client.post("/api/chat", json={
        "conversation_id": conversation, "text": text, "memory_allowed": memory,
    }))


def await_state(client, space, conversation, predicate):
    deadline = monotonic() + 5
    while True:
        snapshot = state(client, space, conversation)
        if predicate(snapshot):
            return snapshot
        if monotonic() >= deadline:
            pytest.fail(f"后台未达到预期状态：{snapshot['context']!r}")
        sleep(0.015)


def decide(client, space, suggestion, action):
    return payload(client.post(f"/api/spaces/{space}/suggestions/{suggestion}/{action}"))


def pending_suggestions(snapshot):
    return [item for item in snapshot["suggestions"] if item["status"] == "pending"]


def test_space_memory_is_recalled_in_the_actual_prompt_and_isolated(lab):
    client, model = lab
    space = new_space(client, "风筝工坊")
    origin = new_conversation(client, space, "会话 A：记录")
    target = new_conversation(client, space, "会话 B：召回")
    memory_off = new_conversation(client, space, "会话 C：关闭记忆")
    elsewhere = new_space(client, "独立空间")
    foreign = new_conversation(client, elsewhere, "异空间会话")

    first = chat(client, origin, REMEMBER + " 我在公开试验里检查提线与尾翼。" * 50)
    snapshot = await_state(client, space, origin, pending_suggestions)
    proposal, = pending_suggestions(snapshot)
    assert KITE_CODE not in snapshot["notebook"]["markdown"]
    decide(client, space, proposal["id"], "accept")
    saved = state(client, space, origin)
    assert KITE_CODE in saved["notebook"]["markdown"]
    assert any(item["id"] == proposal["id"] and item["status"] == "accepted"
               for item in saved["suggestions"])
    assert any(item["turn_id"] == first["turn_id"] and EXPERIENCE_TEXT in item["content"]
               for item in saved["episodes"]), "整理后的经历应绑定到原始轮次"
    assert any(ORGANIZE_PREFIX + "experience" in transcript(messages)
               for structured, messages in model.calls if structured)
    assert saved["turns"][-1]["id"] == first["turn_id"]

    recalled = chat(client, target, RECALL)
    assert KITE_CODE in model.chat_prompt(RECALL)
    assert KITE_CODE in recalled["text"]
    assert recalled["references"], "实际注入应有引用证据"
    assert len(state(client, space, target)["turns"]) == 1

    disabled = chat(client, memory_off, RECALL, memory=False)
    assert KITE_CODE not in model.chat_prompt(RECALL)
    assert KITE_CODE not in disabled["text"]
    assert not disabled["references"]

    isolated = chat(client, foreign, RECALL)
    assert KITE_CODE not in model.chat_prompt(RECALL)
    assert KITE_CODE not in isolated["text"]
    assert KITE_CODE not in transcript(state(client, elsewhere, foreign))


def test_private_turn_never_enters_notebook_or_summary_and_cursor_advances(lab):
    client, model = lab
    space = new_space(client, "轮次工作台")
    conversation = new_conversation(client, space, "校验摘要游标")
    starts_at = len(model.calls)
    private = chat(client, conversation, f"这一轮不要记住 {PRIVATE_CODE}", memory=False)
    public = []
    for index in range(9):
        text = f"公开进度样本 PUBLIC-STEP-{index:02d}：核对滑轮检查。"
        public.append((chat(client, conversation, text)["turn_id"], text))

    snapshot = await_state(client, space, conversation, lambda data: (
        bool(data["context"]["summary"]) and not data["context"]["processing"]
    ))
    turns = snapshot["turns"]
    assert turns[0]["id"] == private["turn_id"]
    assert turns[0]["memory_allowed"] is False
    assert PRIVATE_CODE in turns[0]["user"], "无痕不等于删除可见聊天"
    assert PRIVATE_REPLY_CODE in turns[0]["assistant"]
    ctx = snapshot["context"]
    # 游标是会话内 seq，覆盖轮数则只数允许记忆的完整轮次。
    covered = [turn for turn in turns if turn["memory_allowed"] and turn["seq"] <= ctx["covered_through"]]
    assert covered and covered[-1]["seq"] == ctx["covered_through"]
    assert ctx["covered_turns"] == len(covered)
    assert ctx["uncovered_turns"] == len(public) - len(covered) == 5
    assert ctx["recent_count"] == 5  # 最近四轮加一轮公开缓冲

    jobs = [transcript(messages) for structured, messages in model.calls[starts_at:] if structured]
    summaries = [job for job in jobs if ORGANIZE_PREFIX + "summary" in job]
    assert summaries, "必须真的整理过轮次，不只显示空摘要状态"
    for canary in (PRIVATE_CODE, PRIVATE_REPLY_CODE):
        assert all(canary not in prompt for prompt in jobs)
    summary_batches = [json.loads(messages[1]["content"])["turns"]
                       for structured, messages in model.calls[starts_at:]
                       if structured and messages[0]["content"].splitlines()[0] == ORGANIZE_PREFIX + "summary"]
    assert all(len(batch) == 2 for batch in summary_batches)
    assert [item["seq"] for batch in summary_batches for item in batch] == [row["seq"] for row in covered]
    assert [item["user"] for batch in summary_batches for item in batch] == [row["user"] for row in covered]
    memory_surfaces = {
        key: snapshot[key] for key in ("context", "notebook", "suggestions", "episodes")
    }
    for canary in (PRIVATE_CODE, PRIVATE_REPLY_CODE):
        assert canary not in transcript(memory_surfaces)


def test_late_model_cannot_overwrite_hand_edit_and_suggestion_can_be_rejected(lab):
    client, model = lab
    space = new_space(client, "保留人工编辑")
    conversation = new_conversation(client, space, "模拟晚到结果")
    entered, release, finished = Event(), Event(), Event()

    def pause_organizer(task, prompt):
        if task == "suggestion" and KITE_CODE in prompt:
            entered.set()
            assert release.wait(5), "测试没有释放整理请求"
            finished.set()

    model.before_json = pause_organizer
    try:
        chat(client, conversation, REMEMBER)
        assert entered.wait(5), "后台未进入整理"
        before = state(client, space, conversation)["notebook"]
        manual = "# 手改笔记\n只留下我手工确认的内容。"
        payload(client.put(f"/api/spaces/{space}/notebook", json={
            "markdown": manual, "version": before["version"],
        }))
    finally:
        release.set()
    snapshot = await_state(client, space, conversation, lambda data: (
        not data["context"]["processing"]
    ))
    assert finished.is_set(), "竞态必须实际返回模型建议，不能靠请求超时保住手改"
    assert snapshot["notebook"]["markdown"] == manual
    assert snapshot["notebook"]["version"] > before["version"]
    assert KITE_CODE not in snapshot["notebook"]["markdown"]
    # 即使实现主动丢弃过时结果，也另发一条明确请求，实际验证拒绝操作。
    model.before_json = None
    proposals = pending_suggestions(snapshot)
    if not proposals:
        chat(client, conversation, REMEMBER)
        proposals = pending_suggestions(await_state(client, space, conversation, pending_suggestions))
    for proposal in proposals:
        decide(client, space, proposal["id"], "reject")
    after = state(client, space, conversation)
    by_id = {item["id"]: item for item in after["suggestions"]}
    assert all(by_id[item["id"]]["status"] == "rejected" for item in proposals)
    assert not pending_suggestions(after)
    assert after["notebook"]["markdown"] == manual


def test_document_is_recalled_and_not_injected_after_withdrawal(lab):
    client, model = lab
    space = new_space(client, "资料实验空间")
    first = new_conversation(client, space, "文档在场")
    document = payload(client.post(f"/api/spaces/{space}/documents", json={
        "name": "玻璃灯维护资料.md", "text": f"玻璃灯维护暗号是 {DOC_CODE}。",
    }))
    assert any(item["id"] == document["id"] for item in state(client, space, first)["documents"])
    answer = chat(client, first, DOC_QUERY)
    assert DOC_CODE in model.chat_prompt(DOC_QUERY)
    # 探针不复述原文，避免在新的经历里产出独立于已撤回文档的拷贝。
    assert answer["text"] == "已找到灯具资料。"
    assert any(ref.get("document_id") == document["id"] for ref in answer["references"])

    assert client.delete(f"/api/spaces/{space}/documents/{document['id']}").is_success
    second = new_conversation(client, space, "撤回之后")
    withdrawn = chat(client, second, DOC_QUERY)
    assert DOC_CODE not in model.chat_prompt(DOC_QUERY)
    assert withdrawn["text"] == "未找到灯具资料。"
    after = state(client, space, second)
    assert not any(item["id"] == document["id"] for item in after["documents"])
    assert DOC_CODE not in transcript(withdrawn["references"])


def test_withdrawing_an_experience_keeps_chat_but_stops_cross_session_recall(lab):
    client, model = lab
    space = new_space(client, "风铃校准")
    origin = new_conversation(client, space, "校准记录")
    first = chat(client, origin, f"今天玻璃风铃的校准暗号为 {EPISODE_CODE}。")
    snapshot = state(client, space, origin)
    episode, = [item for item in snapshot["episodes"] if item["turn_id"] == first["turn_id"]]
    assert EPISODE_CODE in episode["content"]

    probe = new_conversation(client, space, "撤回前")
    before = chat(client, probe, EPISODE_QUERY)
    assert EPISODE_CODE in model.chat_prompt(EPISODE_QUERY)
    assert any(ref["id"] == episode["id"] for ref in before["references"])

    payload(client.delete(f"/api/spaces/{space}/episodes/{episode['id']}"))
    snapshot = state(client, space, origin)
    assert EPISODE_CODE in snapshot["turns"][0]["user"]
    assert not any(item["id"] == episode["id"] for item in snapshot["episodes"])
    probe = new_conversation(client, space, "撤回后")
    after = chat(client, probe, EPISODE_QUERY)
    assert EPISODE_CODE not in model.chat_prompt(EPISODE_QUERY)
    assert not any(ref["id"] == episode["id"] for ref in after["references"])


@pytest.mark.parametrize("same_conversation", [True, False], ids=["history", "experience"])
def test_withdrawn_document_echo_is_not_reinjected_as_history_or_experience(lab, same_conversation):
    client, model = lab
    space = new_space(client, "撤回被引用的资料")
    origin = new_conversation(client, space, "助手已经回显")
    document = payload(client.post(f"/api/spaces/{space}/documents", json={
        "name": "玻璃灯维护资料.md", "text": f"玻璃灯维护暗号是 {DOC_CODE}。",
    }))
    echo = chat(client, origin, DOC_ECHO_QUERY)
    assert DOC_CODE in model.chat_prompt(DOC_ECHO_QUERY)
    assert echo["text"] == DOC_CODE
    assert any(ref.get("document_id") == document["id"] for ref in echo["references"])
    before = await_state(client, space, origin, lambda data: not data["context"]["processing"])
    derived, = [item for item in before["episodes"] if item["turn_id"] == echo["turn_id"]]
    assert DOC_CODE in derived["content"], "必须先形成含回显原文的自动经历"

    payload(client.delete(f"/api/spaces/{space}/documents/{document['id']}"))
    assert state(client, space, origin)["turns"][0]["assistant"] == DOC_CODE, (
        "撤回模型上下文来源不应改写用户可见的历史对话"
    )
    # 两条路径独立建库，避免某条失败的探针再次产生可供另一条召回的经历。
    conversation = origin if same_conversation else new_conversation(client, space, "新的同空间会话")
    result = chat(client, conversation, DOC_ECHO_QUERY)
    assert DOC_CODE not in model.chat_prompt(DOC_ECHO_QUERY), "真实提示词仍有被撤回的文档暗号"
    assert DOC_CODE not in result["text"]
    assert DOC_CODE not in transcript(result["references"])
    assert not any(ref["id"] == derived["id"] for ref in result["references"])


def test_recent_history_is_not_repeated_as_experience_but_other_sessions_recall_it(lab):
    client, model = lab
    space = new_space(client, "同一份玻璃风铃校准记录")
    origin = new_conversation(client, space, "校准记录所在会话")
    source = chat(client, origin, f"今天玻璃风铃的校准暗号为 {EPISODE_CODE}。")
    snapshot = state(client, space, origin)
    episode, = [item for item in snapshot["episodes"] if item["turn_id"] == source["turn_id"]]

    other = new_conversation(client, space, "另一个会话")
    cross = chat(client, other, EPISODE_QUERY)
    assert EPISODE_CODE in model.chat_prompt(EPISODE_QUERY)
    assert any(ref["id"] == episode["id"] for ref in cross["references"])

    follow_up = chat(client, origin, EPISODE_QUERY)
    assert model.chat_prompt(EPISODE_QUERY).count(EPISODE_CODE) == 1, (
        "本会话近期原文已经提供暗号，不应再通过经历重复注入。"
    )
    assert not any(ref["id"] == episode["id"] for ref in follow_up["references"])
