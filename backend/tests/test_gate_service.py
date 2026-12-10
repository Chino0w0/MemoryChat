import json
from pathlib import Path
from tempfile import gettempdir
from uuid import uuid4

import pytest

from contracts import GateResult
from ml.gate_service import GateService, TorchRbt3GateClassifier


@pytest.fixture(autouse=True)
def isolate_gate(monkeypatch):
    # These unit tests use a stub or the in-memory LR seed, never a joblib artifact.
    monkeypatch.delenv("MEMORYCHAT_GATE_MODEL_PATH", raising=False)


@pytest.fixture
def checkpoint_dir():
    # Avoid pytest/TemporaryDirectory's mode-0700 ACL on sandboxed Windows.
    directory = Path(gettempdir()) / f"memorychat-gate-{uuid4().hex}"
    directory.mkdir()
    try:
        yield directory
    finally:
        for file in directory.iterdir():
            file.unlink()
        directory.rmdir()


class StubGate:
    def __init__(self, mapping):
        self.mapping = mapping
        self.calls = []

    def predict(self, text):
        self.calls.append(text)
        value = self.mapping.get(text, self.mapping.get("*"))
        if callable(value):
            value = value(text)
        return value


def result(label, confidence=0.9):
    return GateResult(label=label, confidence=confidence, probs={"skip": 0.05, "profile": 0.9 if label == "profile" else 0.03, "episodic": 0.9 if label == "episodic" else 0.02})


def test_explicit_remember_bypasses_gate():
    trace = GateService(lr_gate=StubGate({"*": result("skip")})).evaluate("请记住我喜欢无糖咖啡")
    assert trace.label == "profile"
    assert trace.bypassed is True
    assert trace.model_name == "explicit-rule"
    assert trace.skipped_llm_call is False


def test_short_confirmation_uses_previous_question():
    gate = StubGate({"*": result("skip"), "我选择：Python（针对：你平时使用什么编程语言？）": result("profile")})
    trace = GateService(lr_gate=gate).evaluate("Python", prev_assistant_text="你平时使用什么编程语言？")
    assert trace.label == "profile"
    assert trace.used_context is True
    assert gate.calls == ["Python", "我选择：Python（针对：你平时使用什么编程语言？）"]


def test_mixed_subject_clause_keeps_user_clause():
    def predict(text):
        if text.startswith("我习惯早起"):
            return result("profile")
        return result("skip")

    trace = GateService(lr_gate=StubGate({"*": predict})).evaluate("我习惯早起，但我室友喜欢熬夜")
    assert trace.label == "profile"
    assert trace.triggered_clause == "我习惯早起"


def test_third_person_negative_is_filtered():
    trace = GateService(lr_gate=StubGate({"*": result("profile")})).evaluate("我室友喜欢熬夜，但他周末打游戏")
    assert trace.label == "skip"


def test_rbt3_unavailable_falls_back_to_lr(checkpoint_dir):
    trace = GateService(lr_gate=StubGate({"*": result("profile")}), rbt3_checkpoint=checkpoint_dir / "missing.pt", preferred_backend="rbt3").evaluate("我是后端工程师")
    assert trace.label == "profile"
    assert trace.model_name == "memory-gate-lr"
    assert GateService(lr_gate=None).health()["available"] is True


def test_unavailable_is_safe():
    service = GateService.__new__(GateService)
    service.lr_gate = None
    service.rbt3_gate = None
    service.preferred_backend = "lr"
    trace = service.evaluate("普通句子")
    assert trace.model_name == "unavailable"
    assert trace.skipped_llm_call is True


@pytest.mark.parametrize("text", ["我室友喜欢熬夜", "不过他们周末打游戏", "网友爱看书", "请记住我朋友爱看书"])
def test_pure_third_person_never_reaches_classifier(text):
    gate = StubGate({"*": result("profile")})
    trace = GateService(lr_gate=gate).evaluate(text, prev_assistant_text="你有什么偏好？")
    assert trace.label == "skip"
    assert trace.skipped_llm_call is True
    assert trace.used_context is False
    assert not gate.calls


def test_mixed_subject_scores_only_first_person_clauses_before_full_text():
    gate = StubGate({"*": result("profile", 0.99), "我习惯早起": result("profile", 0.6),
                     "我今天参加比赛": result("episodic", 0.8)})
    trace = GateService(lr_gate=gate).evaluate("网友喜欢熬夜但是我习惯早起，而我同事喜欢晚起，不过我今天参加比赛")
    assert gate.calls == ["我习惯早起", "我今天参加比赛"]
    assert trace.label == "episodic"
    assert trace.triggered_clause == "我今天参加比赛"


@pytest.mark.parametrize(("text", "previous"), [
    ("是的", "建议使用第二个方案"), ("Python", "你平时用什么语言？"),
    ("pytest", "你偏好哪个测试工具？"), ("8012", "你偏好什么端口？"),
])
def test_short_context_fallback_for_downstream_validation(text, previous):
    gate = StubGate({"*": GateResult(label="skip", confidence=0.6,
                                   probs={"skip": 0.6, "profile": 0.35, "episodic": 0.05})})
    trace = GateService(lr_gate=gate).evaluate(text, prev_assistant_text=previous)
    assert gate.calls == [text, f"我选择：{text}（针对：{previous}）"]
    assert trace.label == "episodic"
    assert trace.confidence == 0.55
    assert trace.probs == {"skip": 0.6, "profile": 0.35, "episodic": 0.05}
    assert trace.used_context is True and trace.skipped_llm_call is False
    assert trace.triggered_clause == text


@pytest.mark.parametrize(("text", "previous", "scored"), [
    ("Python", "我已完成处理。", ["Python"]),
    ("确认" + "用" * 47, "选择第一项还是第二项？", ["确认" + "用" * 47]),
    ("好的，谢谢！", "你偏好什么语言？", []),
    ("哈哈哈哈", "你偏好什么语言？", []),
    ("thanks", "你偏好什么语言？", []),
    ("再见", "你偏好什么语言？", []),
])
def test_context_not_used_for_unqualified_turns(text, previous, scored):
    gate = StubGate({"*": result("skip"), f"我选择：{text}（针对：{previous}）": result("profile")})
    trace = GateService(lr_gate=gate).evaluate(text, prev_assistant_text=previous)
    assert trace.label == "skip" and trace.used_context is False
    assert gate.calls == scored


def test_weak_context_without_confirmation_or_entity_still_skips():
    gate = StubGate({"*": result("skip")})
    trace = GateService(lr_gate=gate).evaluate("我需要想想", prev_assistant_text="你偏好什么工具？")
    assert trace.label == "skip" and trace.used_context is False
    assert len(gate.calls) == 2


def _make_toy_rbt3(torch, directory, prefix="bert.", pooler=True):
    vocab = "[PAD]\n[UNK]\n[CLS]\n[SEP]\n我\n爱\npy\n##thon\n"
    cfg = {"model_type": "bert", "hidden_size": 4, "num_attention_heads": 2,
           "num_hidden_layers": 3, "intermediate_size": 8, "max_position_embeddings": 8,
           "vocab_size": len(vocab.splitlines()), "type_vocab_size": 2, "layer_norm_eps": 1e-5}
    (directory / "config.json").write_text(json.dumps(cfg), encoding="utf-8")
    (directory / "vocab.txt").write_text(vocab, encoding="utf-8")
    state = {prefix + "embeddings.word_embeddings.weight": torch.zeros(cfg["vocab_size"], 4),
             prefix + "embeddings.position_embeddings.weight": torch.zeros(8, 4),
             prefix + "embeddings.token_type_embeddings.weight": torch.zeros(2, 4)}
    state[prefix + "embeddings.word_embeddings.weight"][2] = torch.tensor([1., -1., 1., -1.])

    def pair(stem, weight, bias):
        state[prefix + stem + ".weight"] = weight
        state[prefix + stem + ".bias"] = bias

    pair("embeddings.LayerNorm", torch.ones(4), torch.zeros(4))
    for layer in range(3):
        enc = f"encoder.layer.{layer}."
        for name in ("query", "key", "value"):
            pair(enc + "attention.self." + name, torch.zeros(4, 4), torch.zeros(4))
        pair(enc + "attention.output.dense", torch.zeros(4, 4), torch.zeros(4))
        pair(enc + "attention.output.LayerNorm", torch.ones(4), torch.zeros(4))
        pair(enc + "intermediate.dense", torch.zeros(8, 4), torch.zeros(8))
        pair(enc + "output.dense", torch.zeros(4, 8), torch.zeros(4))
        pair(enc + "output.LayerNorm", torch.ones(4), torch.zeros(4))
    if pooler:
        pair("pooler.dense", -torch.eye(4), torch.zeros(4))
    state["classifier.weight"] = torch.tensor([[0., 0., 0., 0.], [5., 0., 0., 0.], [-5., 0., 0., 0.]])
    state["classifier.bias"] = torch.zeros(3)
    return state


@pytest.mark.parametrize(("prefix", "pooler", "label"), [("bert.", True, "episodic"), ("", False, "profile")])
def test_rbt3_cpu_tensor_checkpoint(checkpoint_dir, monkeypatch, prefix, pooler, label):
    torch = pytest.importorskip("torch")
    checkpoint = checkpoint_dir / "gate.bin"
    torch.save(_make_toy_rbt3(torch, checkpoint_dir, prefix=prefix, pooler=pooler), checkpoint)
    load = torch.load

    def weights_only_load(path, *, map_location, weights_only):
        assert map_location == "cpu" and weights_only is True
        return load(path, map_location=map_location, weights_only=weights_only)

    monkeypatch.setattr(torch, "load", weights_only_load)
    service = GateService(rbt3_checkpoint=checkpoint, preferred_backend="rbt3")
    assert service.health()["active_backend"] == "rbt3"
    assert service.rbt3_gate._tokenize("我爱Pýthon") == [2, 4, 5, 6, 7, 3]
    trace = service.evaluate("我爱Python")
    assert trace.model_name == "memory-gate-rbt3"
    assert trace.label == label and trace.confidence > 0.95
    assert list(trace.probs) == ["skip", "profile", "episodic"]
    assert sum(trace.probs.values()) == pytest.approx(1.0, abs=0.0002)


@pytest.mark.parametrize("bias", [[0.0, 0.1, 0.0], [2.5, 2.4, -1.0]])
def test_rbt3_threshold_and_skip_comparison(checkpoint_dir, bias):
    torch = pytest.importorskip("torch")
    checkpoint = checkpoint_dir / "gate.bin"
    state = _make_toy_rbt3(torch, checkpoint_dir)
    state["classifier.weight"].zero_()
    state["classifier.bias"] = torch.tensor(bias)
    torch.save(state, checkpoint)
    response = TorchRbt3GateClassifier(checkpoint).predict("我爱Python")
    assert response.label == "skip" and response.confidence == response.probs["skip"]


@pytest.mark.parametrize("fault", ["missing_key", "shape", "non_tensor", "corrupt"])
def test_invalid_rbt3_checkpoint_falls_back_to_lr(checkpoint_dir, fault):
    torch = pytest.importorskip("torch")
    checkpoint = checkpoint_dir / "bad.bin"
    state = _make_toy_rbt3(torch, checkpoint_dir)
    if fault == "missing_key":
        del state["bert.encoder.layer.2.attention.self.query.weight"]
    elif fault == "shape":
        state["classifier.weight"] = torch.ones(2, 4)
    elif fault == "non_tensor":
        state["label"] = "profile"
    if fault == "corrupt":
        checkpoint.write_bytes(b"not a checkpoint")
    else:
        torch.save(state, checkpoint)
    service = GateService(lr_gate=StubGate({"*": result("profile")}), rbt3_checkpoint=checkpoint,
                          preferred_backend="rbt3")
    assert service.health()["available_backends"] == ["lr"]
    assert service.evaluate("我爱Python").model_name == "memory-gate-lr"


@pytest.mark.parametrize("version", ["2.9.1", "2.14.1+cpu"])
def test_affected_torch_versions_fall_back(checkpoint_dir, monkeypatch, version):
    torch = pytest.importorskip("torch")
    checkpoint = checkpoint_dir / "gate.bin"
    torch.save(_make_toy_rbt3(torch, checkpoint_dir), checkpoint)
    monkeypatch.setattr(torch, "__version__", version)

    def unexpected_load(*args, **kwargs):
        pytest.fail("Known vulnerable torch version must not load a checkpoint")

    monkeypatch.setattr(torch, "load", unexpected_load)
    service = GateService(lr_gate=StubGate({"*": result("profile")}), rbt3_checkpoint=checkpoint,
                          preferred_backend="rbt3")
    assert service.health()["active_backend"] == "lr"


@pytest.mark.parametrize("text", [
    "我有个室友前两天刚入坑 Rust 和 Go，他特别喜欢熬夜写微服务",
    "我有个好朋友失恋或者压力大的时候最喜欢约人唱 K 吃火锅",
    "我一个朋友爱吃川菜，不过他最近在控糖",
    "我室友喜欢熬夜，但他怕别人打扰",
    "别人说 Rust 很好用",
    "有人说 Python 太慢了",
])
def test_third_person_quantifier_and_non_self_reaction_stay_blocked(text):
    gate = StubGate({"*": result("profile")})
    trace = GateService(lr_gate=gate).evaluate(text)
    assert trace.label == "skip"
    assert trace.skipped_llm_call is True
    assert not gate.calls


def test_rbt3_split_probability_deadzone_is_recovered(checkpoint_dir):
    torch = pytest.importorskip("torch")
    checkpoint = checkpoint_dir / "gate.bin"
    state = _make_toy_rbt3(torch, checkpoint_dir)
    cfg_path = checkpoint_dir / "config.json"
    cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
    cfg["threshold"] = 0.70
    cfg_path.write_text(json.dumps(cfg), encoding="utf-8")
    state["classifier.weight"].zero_()
    # softmax([0.0, 2.0, 1.9]) -> skip ~0.066, profile ~0.491, episodic ~0.443 (non_skip=0.934 >= 0.80)
    state["classifier.bias"] = torch.tensor([0.0, 2.0, 1.9])
    torch.save(state, checkpoint)
    response = TorchRbt3GateClassifier(checkpoint).predict("我爱Python")
    assert response.label == "profile"
    assert response.probs["skip"] < 0.10
    assert response.confidence == response.probs["profile"]


@pytest.mark.parametrize("text", [
    "其实我性格里有个挺矛盾的地方：平时在外人面前看着挺扛事、挺理性的，但真正累到临界点的时候特别怕别人轻描淡写来一句“你想太多了”。反而只要有人安静听我说完，我就一下子松快很多。",
    "我作息一直偏夜猫子，另外我特别不喜欢别人半夜催进度或者发长语音条。",
])
def test_first_person_boundary_involving_others_is_not_dropped(text):
    gate = StubGate({"*": result("profile", 0.85)})
    trace = GateService(lr_gate=gate).evaluate(text)
    assert trace.label == "profile"
    assert trace.skipped_llm_call is False
    assert gate.calls == [text]
