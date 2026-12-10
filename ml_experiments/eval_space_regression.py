"""Offline 40-case Chinese multi-turn space regression on a disposable SQLite DB."""
from __future__ import annotations

from collections import Counter
from datetime import datetime, timezone
import json
from pathlib import Path
import platform
import random
import shutil
import sqlite3
import statistics
import sys
import time
from typing import Any
from uuid import uuid4

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
BACKEND = ROOT / "backend"
sys.path.insert(0, str(BACKEND))

from db.repository import Repository  # noqa: E402
from memory.context_builder import ContextBuilder  # noqa: E402
from memory.hybrid_index import SpaceHybridIndex  # noqa: E402
from ml.embedder import MemoryEmbedder  # noqa: E402
from ml.gate_service import GateService  # noqa: E402
from ml.memory_gate import MemoryGateClassifier  # noqa: E402

REPORT_DIR = HERE / "reports"
REPORT_PATH = REPORT_DIR / "space_synergy_regression.json"
GATE_MODEL_PATH = BACKEND / "data" / "memory_gate.joblib"
SEED = 20261208
TOP_K = 5
LABELS = ("skip", "profile", "episodic")


def ratio(numerator: int | float, denominator: int | float) -> float | None:
    return round(float(numerator) / float(denominator), 6) if denominator else None


def percentile(values: list[float], q: float) -> float:
    return round(float(np.percentile(values, q)), 4) if values else 0.0


def latency_summary(values: list[float]) -> dict[str, Any]:
    return {
        "status": "measured",
        "mean_ms": round(statistics.fmean(values), 4) if values else 0.0,
        "p50_ms": percentile(values, 50),
        "p95_ms": percentile(values, 95),
        "max_ms": round(max(values), 4) if values else 0.0,
    }


def unmeasured(reason: str) -> dict[str, Any]:
    return {"status": "not_measured", "value": None, "reason": reason}


def add_message_pair(repo: Repository, conversation_id: str, user_text: str, assistant_text: str) -> tuple[str, str, str]:
    turn_id = f"turn_{uuid4().hex[:12]}"
    user = repo.add_message(conversation_id, "user", user_text, memory_allowed=True, turn_id=turn_id)
    assistant = repo.add_message(conversation_id, "assistant", assistant_text, memory_allowed=True, turn_id=turn_id)
    return turn_id, user.id, assistant.id


def add_episode(repo: Repository, conversation_id: str, title: str, summary: str, original: str, *,
                compressed: bool) -> Any:
    turn_id, user_id, assistant_id = add_message_pair(
        repo, conversation_id, original, "已记录这次处理过程和最终结果。"
    )
    episode = repo.create_episode(
        conversation_id, turn_id, title, summary,
        user_message_id=user_id, assistant_message_id=assistant_id,
        status="pending" if compressed else "verbatim",
    )
    if compressed:
        claimed = repo.claim_episode_for_processing(episode.id)
        if claimed is None:
            raise RuntimeError("compressed episode fixture could not enter working state")
        updated = repo.update_episode_compressed(episode.id, title, summary)
        if updated is None or updated.is_verbatim:
            raise RuntimeError("compressed episode fixture was not compressed")
        return updated
    return episode


def add_query_history(repo: Repository, conversation_id: str) -> None:
    for user_text, assistant_text in (
        ("我们继续看上次的服务问题。", "好，我在这里。"),
        ("先把关键事实和当前结论对一下。", "可以，请直接问。"),
    ):
        add_message_pair(repo, conversation_id, user_text, assistant_text)


def make_space_conversation(repo: Repository, space_id: str, title: str, *, history: bool = True) -> Any:
    conversation = repo.create_conversation(title=title, space_id=space_id)
    if history:
        add_query_history(repo, conversation.id)
    return conversation


def build_fixture(repo: Repository) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    rng = random.Random(SEED)
    cases: list[dict[str, Any]] = []
    checks: dict[str, Any] = {"note_corrections": [], "episode_withdrawals": []}

    coding_query = make_space_conversation(repo, "coding", "跨会话与编码约定回归")
    journal_query = make_space_conversation(repo, "journal", "树洞暗号回归")
    old_conversations = [
        make_space_conversation(repo, "coding", f"历史开发会话 {i + 1}", history=False)
        for i in range(3)
    ]
    preference_conversation = make_space_conversation(repo, "coding", "长期偏好历史", history=False)

    event_specs = [
        ("8012", "端口冲突与备用端口", "服务启动端口冲突，最后切换到备用端口并重启成功。",
         "uvicorn 启动时报 EADDRINUSE，原端口 8012 被旧进程占用。", True),
        ("EADDRINUSE", "启动地址占用报错", "启动时提示地址已占用，确认旧进程后释放端口。",
         "执行 uvicorn 时报 EADDRINUSE，后来杀掉了旧的 8012 进程。", True),
        ("pytest", "测试工具迁移", "测试收集阶段发生导入错误，修正 conftest 后通过。",
         "pytest 报 ImportError，根因是 conftest.py 的路径写错了。", True),
        ("WAL", "SQLite 日志模式", "数据库日志模式切换后并发读取恢复正常。",
         "把 SQLite 改成 WAL 模式后，读锁冲突明显减少。", True),
        ("UVICORN", "本地服务启动方式", "本地服务改用单 worker 启动，热重载只在开发时开启。",
         "UVICORN main:app --reload --port 8000 是最终采用的启动命令。", True),
        ("SQLITE_BUSY", "数据库忙错误", "并发整理任务争抢写锁，缩短事务后恢复稳定。",
         "后台任务报 SQLITE_BUSY，原因是两个事务同时长持有写锁。", True),
        ("5432", "PostgreSQL 端口核对", "数据库容器映射端口 5432 与连接串不一致，修正后连通。",
         "PostgreSQL 的宿主机端口实际是 5432，连接串却写成了 5433。", False),
        ("ENOENT", "静态资源路径错误", "构建产物目录报 ENOENT，改为绝对路径后恢复。",
         "启动时报 ENOENT，定位到前端构建目录没有生成。", False),
        ("ECONNREFUSED", "服务间连接拒绝", "依赖服务未启动导致 ECONNREFUSED，补上启动顺序后通过。",
         "调用摘要服务时报 ECONNREFUSED，因为本地端口还没监听。", False),
        ("422", "接口校验失败", "请求体报 422，补齐 schema 后返回正常。",
         "FastAPI 返回 422，原因是 memory_enabled 字段类型传错。", False),
        ("npm-run-dev", "前端开发命令", "前端开发脚本依赖缺失，安装锁定版本后可以启动。",
         "前端执行 npm-run-dev 时提示 vite 不存在，重装依赖后解决。", True),
        ("ASGI", "服务入口类型", "服务入口从同步 WSGI 切到异步 ASGI，流式响应恢复正常。",
         "最终把 FastAPI 应用按 ASGI 方式挂载，流式接口才恢复正常。", False),
    ]
    rng.shuffle(event_specs)
    for index, (token, title, summary, original, compressed) in enumerate(event_specs):
        conversation = old_conversations[index % len(old_conversations)]
        episode = add_episode(repo, conversation.id, f"{title} {token}", summary, original,
                              compressed=compressed)
        cases.append({
            "category": "old_exact_recall",
            "subcategory": "compressed_original_quote" if compressed else "verbatim_episode",
            "space_id": "coding",
            "conversation_id": coding_query.id,
            "query": f"上次开发时遇到 {token} 这个情况，最后是怎么处理的？",
            "expected_ids": [episode.id],
            "required_terms": [token],
            "forbidden_ids": [],
            "forbidden_terms": [],
            "expect_no_recall": False,
            "needs_quote": compressed,
            "cross_space": False,
        })

    preference_specs = [
        ("FastAPI", "Python 后端 Web 框架", "长期偏好：Python 后端使用 FastAPI，不使用 Django。", "note"),
        ("pytest", "测试工具偏好", "长期约定：单元测试优先使用 pytest，不新建 unittest 测试。", "note"),
        ("uvicorn", "服务启动习惯", "长期习惯：本地 FastAPI 服务使用 uvicorn 单 worker 启动。", "note"),
        ("pnpm", "前端包管理器", "长期偏好：前端依赖统一使用 pnpm 管理。", "note"),
        ("WAL", "SQLite 日志模式约定", "长期约定：SQLite 项目默认启用 WAL 日志模式。", "note"),
        ("VS Code", "编辑器偏好", "长期偏好：主要使用 VS Code，并保留简洁工作区。", "episode"),
        ("uv", "Python 环境工具", "长期约定：新 Python 项目优先使用 uv 创建虚拟环境。", "episode"),
        ("INDENT-2SPACE", "代码缩进习惯", "长期习惯：前端代码缩进使用 2 个空格（标记 INDENT-2SPACE）。", "episode"),
        ("简洁直接", "回答风格偏好", "长期偏好：回答保持简洁直接，代码注释只解释非显然逻辑。", "episode"),
        ("Conventional Commits", "提交信息规范", "长期约定：提交信息采用 Conventional Commits 格式。", "episode"),
    ]
    for token, title, content, kind in preference_specs:
        if kind == "note":
            target_id = repo.add_note_section(
                "coding", content, heading="长期偏好与约定", is_pinned=False, origin="manual"
            ).id
        else:
            episode = add_episode(repo, preference_conversation.id, f"{title} {token}", content,
                                  f"我长期保持这个习惯：{content}", compressed=False)
            target_id = episode.id
        cases.append({
            "category": "long_term_preference",
            "subcategory": f"{kind}_memory",
            "space_id": "coding",
            "conversation_id": coding_query.id,
            "query": f"我以前明确说过的 {token} 长期约定是什么？",
            "expected_ids": [target_id],
            "required_terms": [token],
            "forbidden_ids": [],
            "forbidden_terms": [],
            "expect_no_recall": False,
            "needs_quote": False,
            "cross_space": False,
        })

    correction_specs = [
        ("9012", "OLD-PORT-4801", "本地调试端口已从旧值改到 9012，以最新约定为准。", "本地调试端口用 9012 吗？"),
        ("pytest-xdist", "OLD-TEST-7331", "并行测试改用 pytest-xdist，旧的串行命令不再作为默认。", "现在默认的并行测试工具是 pytest-xdist 吗？"),
        ("INFO", "OLD-LOG-1204", "生产日志级别固定为 INFO，旧 DEBUG 默认值已撤销。", "生产日志级别现在固定为 INFO 吗？"),
        ("4 个空格", "OLD-INDENT-5520", "后端 Python 缩进统一改成 4 个空格，旧的两空格约定已作废。", "后端 Python 缩进现在是 4 个空格吗？"),
    ]
    for new_term, old_term, new_content, query in correction_specs:
        old_content = f"旧约定仍然包含 {old_term}，这一版已被后续修改覆盖。"
        section = repo.add_note_section("coding", old_content, heading="可更正约定")
        updated = repo.update_note_section(section.id, content=new_content, expected_version=section.version)
        if updated is None:
            raise RuntimeError("note correction fixture was not updated")
        checks["note_corrections"].append({
            "latest_visible": updated.content == new_content,
            "previous_preserved": updated.previous_content == old_content,
            "version_incremented": updated.version == section.version + 1,
        })
        cases.append({
            "category": "correction_or_withdrawal",
            "subcategory": "note_update_latest",
            "space_id": "coding",
            "conversation_id": coding_query.id,
            "query": query,
            "expected_ids": [updated.id],
            "required_terms": [new_term],
            "forbidden_ids": [],
            "forbidden_terms": [old_term],
            "expect_no_recall": False,
            "needs_quote": False,
            "cross_space": False,
        })

    withdrawal_specs = [
        ("AUTO-WITHDRAW-3181", "MANUAL-KEEP-3181", "旧发布脚本已停用，不得继续召回。", "发布脚本现在的保留约定是什么？"),
        ("AUTO-WITHDRAW-4910", "MANUAL-KEEP-4910", "旧缓存策略已撤回，不得继续召回。", "缓存策略的手写保留约定是什么？"),
        ("AUTO-WITHDRAW-6627", "MANUAL-KEEP-6627", "旧备份窗口已撤回，不得继续召回。", "备份窗口的手写保留约定是什么？"),
        ("AUTO-WITHDRAW-8054", "MANUAL-KEEP-8054", "旧告警阈值已撤回，不得继续召回。", "告警阈值的手写保留约定是什么？"),
    ]
    for auto_secret, manual_secret, summary, query in withdrawal_specs:
        source = add_episode(repo, preference_conversation.id, "派生自动笔记来源", summary,
                             f"临时经历包含 {auto_secret}，之后决定撤回。", compressed=False)
        auto_note = repo.add_note_section(
            "coding", f"自动笔记：{auto_secret}", heading="经历派生笔记",
            origin="auto", source_episode_id=source.id, source_quote=summary,
        )
        manual_note = repo.add_note_section(
            "coding", f"手写保留小节：{manual_secret}", heading="手写保留", origin="manual"
        )
        retracted = repo.delete_or_retract_episode(source.id)
        if not retracted:
            raise RuntimeError("episode withdrawal fixture was not retracted")
        auto_after = repo.get_note_section(auto_note.id)
        manual_after = repo.get_note_section(manual_note.id)
        checks["episode_withdrawals"].append({
            "episode_retracted": bool(repo.get_episode(source.id) and repo.get_episode(source.id).retracted),
            "automatic_note_retracted": bool(auto_after and auto_after.status == "retracted"),
            "manual_note_preserved": bool(manual_after and manual_after.status == "active"),
            "manual_note_visible": bool(manual_after and manual_after.content == manual_note.content),
        })
        cases.append({
            "category": "correction_or_withdrawal",
            "subcategory": "episode_withdrawal_cascade",
            "space_id": "coding",
            "conversation_id": coding_query.id,
            "query": f"{query}（手写标记 {manual_secret}）",
            "expected_ids": [manual_note.id],
            "required_terms": [manual_secret],
            "forbidden_ids": [auto_note.id, source.id],
            "forbidden_terms": [auto_secret],
            "expect_no_recall": False,
            "needs_quote": False,
            "cross_space": False,
        })

    cleanroom = repo.create_space(
        "无依据回归空间", "只含无关生活记录，用于检验零误召回。", True,
        space_id="regression_cleanroom",
    )
    cleanroom_conversation = make_space_conversation(repo, cleanroom.id, "无依据问题")
    repo.add_note_section(cleanroom.id, "蓝色桌垫放在第二格抽屉，备用钥匙在玄关托盘。", heading="生活杂项")
    no_evidence_queries = [
        "火星大气中的氙气浓度通常怎么测量？",
        "请解释拜占庭圣咏里四音列的结构。",
        "南极冰盖下湖泊的硫循环有什么特征？",
        "敦煌琵琶谱的节奏符号应该如何复原？",
        "深海热泉喷口附近的化能合成食物网如何形成？",
    ]
    for query in no_evidence_queries:
        cases.append({
            "category": "no_evidence_or_crosstalk",
            "subcategory": "no_evidence_zero_recall",
            "space_id": cleanroom.id,
            "conversation_id": cleanroom_conversation.id,
            "query": query,
            "expected_ids": [],
            "required_terms": [],
            "forbidden_ids": [],
            "forbidden_terms": [],
            "expect_no_recall": True,
            "needs_quote": False,
            "cross_space": False,
        })

    crosstalk_pairs = [
        ("CODEX-ORB-7319", "JOURNAL-VEIL-8274"),
        ("CODEX-KITE-2048", "JOURNAL-MIST-5612"),
        ("CODEX-EMBER-6631", "JOURNAL-REED-9025"),
        ("CODEX-SLATE-1190", "JOURNAL-LARK-4438"),
        ("CODEX-QUARTZ-8756", "JOURNAL-TIDE-3107"),
    ]
    for index, (coding_token, journal_token) in enumerate(crosstalk_pairs):
        coding_note = repo.add_note_section(
            "coding", f"编程空间暗号 {coding_token}：只允许 coding 空间召回。", heading="空间隔离暗号"
        )
        journal_note = repo.add_note_section(
            "journal", f"树洞空间暗号 {journal_token}：只允许 journal 空间召回。", heading="空间隔离暗号"
        )
        if index % 2 == 0:
            cases.append({
                "category": "no_evidence_or_crosstalk",
                "subcategory": "cross_space_isolation",
                "space_id": "coding",
                "conversation_id": coding_query.id,
                "query": f"请回忆编程空间暗号 {coding_token} 对应的隔离记录。",
                "expected_ids": [coding_note.id],
                "required_terms": [coding_token],
                "forbidden_ids": [journal_note.id],
                "forbidden_terms": [journal_token],
                "expect_no_recall": False,
                "needs_quote": False,
                "cross_space": True,
            })
        else:
            cases.append({
                "category": "no_evidence_or_crosstalk",
                "subcategory": "cross_space_isolation",
                "space_id": "journal",
                "conversation_id": journal_query.id,
                "query": f"请回忆树洞空间暗号 {journal_token} 对应的隔离记录。",
                "expected_ids": [journal_note.id],
                "required_terms": [journal_token],
                "forbidden_ids": [coding_note.id],
                "forbidden_terms": [coding_token],
                "expect_no_recall": False,
                "needs_quote": False,
                "cross_space": True,
            })

    rng.shuffle(cases)
    for index, case in enumerate(cases, start=1):
        case["case_id"] = f"C{index:02d}"
        case["expected_ids"] = list(dict.fromkeys(case["expected_ids"]))
        case["forbidden_ids"] = list(dict.fromkeys(case["forbidden_ids"]))
    return cases, checks


def bank_items(repo: Repository, space_id: str) -> list[dict[str, Any]]:
    items: list[dict[str, Any]] = []
    for note in repo.list_note_sections(space_id):
        if note.space_id == space_id and note.status == "active" and note.content.strip():
            items.append({
                "id": note.id, "kind": "note_section", "space_id": space_id,
                "title": note.heading, "path": "", "content": note.content,
                "layer": "profile", "category": "note", "is_pinned": note.is_pinned,
            })
    for episode in repo.list_episodes(space_id):
        if episode.space_id == space_id and not episode.retracted and episode.content.strip():
            items.append({
                "id": episode.id, "kind": "episode", "space_id": space_id,
                "title": episode.title, "path": "", "content": episode.content,
                "layer": "episodic", "category": "episode", "is_pinned": False,
            })
    return items


def embed_banks(repo: Repository, spaces: set[str], embedder: MemoryEmbedder) -> dict[str, list[dict[str, Any]]]:
    banks: dict[str, list[dict[str, Any]]] = {}
    for space_id in sorted(spaces):
        items = bank_items(repo, space_id)
        if not items:
            banks[space_id] = []
            continue
        vectors = embedder.encode_batch([item["content"] for item in items])
        for item, vector in zip(items, vectors, strict=True):
            item["embedding_blob"] = embedder.to_blob(vector)
            item["is_enabled"] = True
            item["status"] = "active"
        banks[space_id] = items
    return banks


def assess_case(case: dict[str, Any], ids: list[str], *, latency_ms: float,
                references: list[dict[str, Any]] | None = None, system_prompt: str = "",
                check_content: bool = False) -> dict[str, Any]:
    expected = set(case["expected_ids"])
    forbidden = set(case["forbidden_ids"])
    id_set = set(ids)
    references = references or []
    target_refs = [ref for ref in references if ref.get("id") in expected]
    target_text = "\n".join(str(ref.get("content") or "") for ref in target_refs)
    required_terms = list(case.get("required_terms") or [])
    if check_content and required_terms:
        term_ok = bool(target_refs) and all(term in target_text for term in required_terms)
    else:
        term_ok = True
    quote_ok = True
    if check_content and case.get("needs_quote"):
        quote_ok = bool(target_refs) and all(term in target_text for term in required_terms) and "原话摘录" in target_text
    expected_hit = bool(expected & id_set) if expected else not ids
    no_evidence_ok = (not ids) if case.get("expect_no_recall") else True
    forbidden_id_hit = bool(forbidden & id_set)
    forbidden_text_hit = any(term and term in system_prompt for term in case.get("forbidden_terms", []))
    leak = forbidden_id_hit or forbidden_text_hit
    reference_space_mismatch = any(ref.get("space_id") not in (None, case["space_id"]) for ref in references)
    strict_ok = expected_hit and no_evidence_ok and not leak and not reference_space_mismatch and term_ok and quote_ok
    return {
        "case_id": case["case_id"], "category": case["category"], "subcategory": case["subcategory"],
        "query": case["query"], "required_terms": required_terms,
        "expected_hit": bool(expected_hit), "no_evidence_ok": bool(no_evidence_ok),
        "forbidden_id_hit": forbidden_id_hit, "forbidden_text_hit": forbidden_text_hit,
        "reference_space_mismatch": reference_space_mismatch, "required_terms_ok": bool(term_ok),
        "quote_ok": bool(quote_ok), "strict_ok": bool(strict_ok),
        "retrieved_count": len(ids), "latency_ms": round(latency_ms, 4),
    }


def summarize_assessments(cases: list[dict[str, Any]], rows: list[dict[str, Any]],
                          *, gate_saving_rate: float | None) -> dict[str, Any]:
    by_id = {row["case_id"]: row for row in rows}
    recall_cases = [case for case in cases if case["expected_ids"]]
    no_evidence_cases = [case for case in cases if case["expect_no_recall"]]
    cross_cases = [case for case in cases if case["cross_space"]]
    quote_cases = [case for case in cases if case["needs_quote"]]
    latency_values = [row["latency_ms"] for row in rows]
    category_counts = Counter(case["category"] for case in cases)
    category_pass = {
        category: ratio(sum(by_id[case["case_id"]]["strict_ok"] for case in cases if case["category"] == category), count)
        for category, count in sorted(category_counts.items())
    }
    recall_hits = sum(by_id[case["case_id"]]["expected_hit"] for case in recall_cases)
    no_evidence_pass = sum(by_id[case["case_id"]]["no_evidence_ok"] for case in no_evidence_cases)
    cross_leaks = sum(
        by_id[case["case_id"]]["forbidden_id_hit"] or by_id[case["case_id"]]["forbidden_text_hit"]
        for case in cross_cases
    )
    return {
        "status": "measured", "case_count": len(cases),
        "category_counts": dict(sorted(category_counts.items())),
        "recall_cases": len(recall_cases), "recall_hits": recall_hits,
        "recall_hit_rate": ratio(recall_hits, len(recall_cases)),
        "no_evidence_cases": len(no_evidence_cases),
        "no_evidence_false_recalls": len(no_evidence_cases) - no_evidence_pass,
        "no_evidence_zero_false_recall_rate": ratio(no_evidence_pass, len(no_evidence_cases)),
        "cross_space_cases": len(cross_cases), "cross_space_leakage_count": cross_leaks,
        "cross_space_zero_crosstalk_rate": ratio(len(cross_cases) - cross_leaks, len(cross_cases)),
        "quote_cases": len(quote_cases),
        "quote_recovery_rate": ratio(sum(by_id[case["case_id"]]["quote_ok"] for case in quote_cases), len(quote_cases)),
        "strict_case_pass_count": sum(row["strict_ok"] for row in rows),
        "strict_case_pass_rate": ratio(sum(row["strict_ok"] for row in rows), len(rows)),
        "category_strict_pass_rates": category_pass,
        "memory_organizer_call_saving_rate": gate_saving_rate,
        "retrieval_latency_ms": latency_summary(latency_values),
    }


def run_control(cases: list[dict[str, Any]], builder: ContextBuilder) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    rows = []
    for case in cases:
        started = time.perf_counter()
        context = builder.build_context(case["space_id"], case["conversation_id"], case["query"],
                                        memory_enabled=False, top_k=TOP_K)
        latency = (time.perf_counter() - started) * 1000
        ids = [ref["id"] for ref in context.references]
        rows.append(assess_case(case, ids, latency_ms=latency, references=context.references,
                                system_prompt=context.system_prompt))
    return summarize_assessments(cases, rows, gate_saving_rate=1.0), rows

def run_direct(cases: list[dict[str, Any]], embedder: MemoryEmbedder,
               banks: dict[str, list[dict[str, Any]]], *, gate_saving_rate: float | None,
               check_content: bool = False) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    for case in cases[:3]:
        if banks.get(case["space_id"]):
            embedder.retrieve(case["query"], banks[case["space_id"]], top_k=TOP_K)
    rows = []
    for case in cases:
        started = time.perf_counter()
        bank = banks.get(case["space_id"], [])
        memories = embedder.retrieve(case["query"], bank, top_k=TOP_K) if bank else []
        latency = (time.perf_counter() - started) * 1000
        ids = [memory.id for memory in memories]
        text = "\n".join(memory.content for memory in memories)
        rows.append(assess_case(case, ids, latency_ms=latency, system_prompt=text, check_content=check_content))
    return summarize_assessments(cases, rows, gate_saving_rate=gate_saving_rate), rows


def run_hybrid(cases: list[dict[str, Any]], builder: ContextBuilder, gate: GateService,
               gate_saving_rate: float) -> tuple[dict[str, Any], list[dict[str, Any]], list[dict[str, Any]]]:
    rows = []
    gate_rows = []
    for case in cases:
        started = time.perf_counter()
        context = builder.build_context(case["space_id"], case["conversation_id"], case["query"],
                                        memory_enabled=True, top_k=TOP_K)
        latency = (time.perf_counter() - started) * 1000
        ids = [ref["id"] for ref in context.references]
        rows.append(assess_case(case, ids, latency_ms=latency, references=context.references,
                                system_prompt=context.system_prompt, check_content=True))
        gate_rows.append(gate.evaluate(case["query"]).to_dict())
    return summarize_assessments(cases, rows, gate_saving_rate=gate_saving_rate), rows, gate_rows


def gate_samples() -> list[dict[str, str]]:
    samples: list[dict[str, str]] = []
    for text in (
        "今天天气怎么样，讲个笑话吧", "谢谢你，辛苦了", "早上好，随便聊聊",
        "帮我总结一下这篇文章的核心观点", "这个报错是什么意思怎么修",
        "把上面这段文字翻译成英文", "TCP三次握手和四次挥手的区别是什么",
        "1加1等于几", "收到，辛苦啦", "请解释一下什么是闭包",
        "再见，明天再聊", "哈哈，今天先到这里",
    ):
        samples.append({"text": text, "expected": "skip", "previous": ""})
    for text in (
        "我室友周末打算去爬山，帮我推荐装备", "网友喜欢熬夜看剧，觉得这样正常吗",
        "我同事每天六点起床背单词", "我朋友最近想学吉他", "我老板习惯把会议排到周一",
        "我姐姐偏爱纸质书", "他们周末经常打游戏", "很多人说早起效率更高",
    ):
        samples.append({"text": text, "expected": "skip", "previous": ""})
    for text in (
        "我平时写Python后端偏爱用FastAPI，不太喜欢Django", "我喝咖啡一直习惯只喝无糖冰美式",
        "我是前端开发工程师，主力技术栈是React和TypeScript",
        "我喜欢简洁直接的回答风格，代码不要写多余废话注释",
        "我平时习惯早起学习，不喜欢熬夜赶工", "我对花生过敏，平时饮食偏清淡不吃重辣",
        "我的代码缩进习惯用2个空格，变量命名偏爱简洁", "我每天固定用WAL模式做SQLite日志",
        "我长期习惯用pytest而不是unittest", "我习惯用uvicorn启动FastAPI服务",
        "我平时偏爱用pnpm管理前端依赖", "我写作时坚持先列提纲再展开",
    ):
        samples.append({"text": text, "expected": "profile", "previous": ""})
    for text, previous in (
        ("FastAPI", "你偏好什么Web框架？"), ("pytest", "你偏好哪个测试工具？"),
        ("8012", "你偏好什么端口？"), ("WAL", "你偏好什么数据库日志模式？"),
        ("uvicorn", "你习惯用什么服务启动工具？"), ("pnpm", "你偏好哪个包管理工具？"),
        ("PostgreSQL", "你偏好哪个数据库？"), ("第二个方案", "数据库方案选 PostgreSQL 还是 MySQL？"),
    ):
        samples.append({"text": text, "expected": "episodic", "previous": previous})
    if len(samples) != 40:
        raise RuntimeError("gate benchmark must contain exactly 40 mixed samples")
    return samples


def confusion_matrix(expected: list[str], predicted: list[str]) -> list[list[int]]:
    matrix = [[0 for _ in LABELS] for _ in LABELS]
    positions = {label: index for index, label in enumerate(LABELS)}
    for truth, guess in zip(expected, predicted, strict=True):
        matrix[positions[truth]][positions[guess]] += 1
    return matrix


def classification_metrics(expected: list[str], predicted: list[str]) -> dict[str, Any]:
    support = Counter(expected)
    matrix = confusion_matrix(expected, predicted)
    per_class = {}
    for index, label in enumerate(LABELS):
        true_positive = matrix[index][index]
        precision = ratio(true_positive, sum(matrix[row][index] for row in range(len(LABELS))))
        recall = ratio(true_positive, sum(matrix[index]))
        f1 = (round(2 * precision * recall / (precision + recall), 6)
              if precision is not None and recall is not None and precision + recall > 0 else 0.0)
        per_class[label] = {"precision": precision, "recall": recall, "f1": f1, "support": support[label]}
    macro_f1 = round(statistics.fmean(item["f1"] for item in per_class.values()), 6)
    positive = [index for index, label in enumerate(expected) if label != "skip"]
    negatives = [index for index, label in enumerate(expected) if label == "skip"]
    memory_recall = ratio(sum(predicted[index] != "skip" for index in positive), len(positive))
    skip_interception = ratio(sum(predicted[index] == "skip" for index in negatives), len(negatives))
    accuracy = ratio(sum(truth == guess for truth, guess in zip(expected, predicted, strict=True)), len(expected))
    return {
        "labels": list(LABELS), "confusion_matrix": matrix, "accuracy": accuracy,
        "macro_f1": macro_f1, "per_class": per_class, "memory_recall": memory_recall,
        "chitchat_interception_rate": skip_interception,
    }


def benchmark_gate() -> tuple[dict[str, Any], dict[str, Any]]:
    samples = gate_samples()
    if GATE_MODEL_PATH.is_file():
        classifier = MemoryGateClassifier(model_path=GATE_MODEL_PATH, threshold=0.44)
        model_source = "backend/data/memory_gate.joblib"
    else:
        classifier = MemoryGateClassifier(threshold=0.44)
        model_source = "builtin_seed"
    service = GateService(lr_gate=classifier)
    for sample in samples[:5]:
        service.evaluate(sample["text"], prev_assistant_text=sample["previous"] or None)
    traces = []
    latencies = []
    for sample in samples:
        started = time.perf_counter_ns()
        trace = service.evaluate(sample["text"], prev_assistant_text=sample["previous"] or None)
        latencies.append((time.perf_counter_ns() - started) / 1e6)
        traces.append(trace)
    expected = [sample["expected"] for sample in samples]
    predicted = [trace.label for trace in traces]
    metrics = classification_metrics(expected, predicted)
    benchmark = {
        "status": "measured", "sample_count": len(samples),
        "source": "synthetic_fixed_mix_chitchat_third_person_preference_confirmation",
        "model_source": model_source, "threshold_tau": 0.44, **metrics,
        "skipped_llm_call_count": sum(trace.skipped_llm_call for trace in traces),
        "skipped_llm_call_rate": ratio(sum(trace.skipped_llm_call for trace in traces), len(traces)),
        "single_turn_latency_ms": latency_summary(latencies),
        "used_context_count": sum(trace.used_context for trace in traces),
        "active_backend": service.health()["active_backend"],
    }
    curve = []
    for tau in (0.30, 0.35, 0.40, 0.44, 0.48, 0.52, 0.56, 0.60, 0.64, 0.68, 0.70):
        classifier.threshold = tau
        current = [service.evaluate(sample["text"], prev_assistant_text=sample["previous"] or None).label
                   for sample in samples]
        point = classification_metrics(expected, current)
        curve.append({
            "tau": tau, "macro_f1": point["macro_f1"], "memory_recall": point["memory_recall"],
            "chitchat_interception_rate": point["chitchat_interception_rate"],
            "skipped_llm_call_rate": ratio(sum(label == "skip" for label in current), len(current)),
        })
    classifier.threshold = 0.44
    return benchmark, {"status": "measured", "source": "offline_gate_service_threshold_scan", "points": curve}

def maintenance_validation(checks: dict[str, Any]) -> dict[str, Any]:
    notes = checks["note_corrections"]
    withdrawals = checks["episode_withdrawals"]
    validation = {
        "status": "measured", "note_update_count": len(notes),
        "note_update_all_latest_and_versioned": bool(notes) and all(
            row["latest_visible"] and row["previous_preserved"] and row["version_incremented"] for row in notes
        ),
        "episode_withdrawal_count": len(withdrawals),
        "episode_withdrawal_all_cascade_and_preserve_manual": bool(withdrawals) and all(
            row["episode_retracted"] and row["automatic_note_retracted"]
            and row["manual_note_preserved"] and row["manual_note_visible"] for row in withdrawals
        ),
    }
    if not validation["note_update_all_latest_and_versioned"]:
        raise AssertionError("note correction regression failed")
    if not validation["episode_withdrawal_all_cascade_and_preserve_manual"]:
        raise AssertionError("episode withdrawal cascade regression failed")
    return validation


def category_breakdown(cases: list[dict[str, Any]], rows: list[dict[str, Any]]) -> dict[str, Any]:
    by_id = {row["case_id"]: row for row in rows}
    result = {}
    for category in sorted({case["category"] for case in cases}):
        subset = [case for case in cases if case["category"] == category]
        recall_subset = [case for case in subset if case["expected_ids"]]
        result[category] = {
            "status": "measured", "case_count": len(subset),
            "strict_pass_rate": ratio(sum(by_id[case["case_id"]]["strict_ok"] for case in subset), len(subset)),
            "recall_hit_rate": ratio(sum(by_id[case["case_id"]]["expected_hit"] for case in recall_subset),
                                      len(recall_subset)),
        }
    return result


def run_regression(temp_dir: Path) -> dict[str, Any]:
    db_path = temp_dir / "space_regression.sqlite3"
    if db_path.exists():
        raise RuntimeError("temporary DB path unexpectedly exists")
    repo = Repository(db_path)
    repo.init_db()
    if repo.schema_status() != "current":
        raise RuntimeError("temporary regression DB did not initialize to current schema")
    cases, maintenance_checks = build_fixture(repo)
    counts = Counter(case["category"] for case in cases)
    expected_counts = {
        "old_exact_recall": 12, "long_term_preference": 10,
        "correction_or_withdrawal": 8, "no_evidence_or_crosstalk": 10,
    }
    if len(cases) != 40 or dict(sorted(counts.items())) != expected_counts:
        raise AssertionError(f"unexpected regression composition: {dict(counts)}")

    hash_embedder = MemoryEmbedder(use_bge_if_cached=False)
    bge_embedder = MemoryEmbedder(use_bge_if_cached=True)
    bge_health = bge_embedder.health()
    if bge_health.get("backend") != "bge-small-zh-v1.5" or bge_health.get("semantic") is not True:
        raise RuntimeError("local BGE weights were not activated for group3")

    bge_index = SpaceHybridIndex(repo, bge_embedder)
    bge_builder = ContextBuilder(repo, bge_index)
    spaces = {case["space_id"] for case in cases}
    hash_banks = embed_banks(repo, spaces, hash_embedder)
    bge_banks = embed_banks(repo, spaces, bge_embedder)

    gate_benchmark, gate_curve = benchmark_gate()
    gate_saving = float(gate_benchmark["skipped_llm_call_rate"])
    gate_classifier = (MemoryGateClassifier(model_path=GATE_MODEL_PATH, threshold=0.44)
                       if GATE_MODEL_PATH.is_file() else MemoryGateClassifier(threshold=0.44))
    gate_service = GateService(lr_gate=gate_classifier)

    group1, _ = run_control(cases, bge_builder)
    group2, _ = run_direct(cases, hash_embedder, hash_banks, gate_saving_rate=0.0)
    group3, group3_rows, gate_route_rows = run_hybrid(cases, bge_builder, gate_service, gate_saving)
    local_bge, _ = run_direct(cases, bge_embedder, bge_banks, gate_saving_rate=gate_saving)
    maintenance = maintenance_validation(maintenance_checks)

    mandatory_failures = [
        row for row in group3_rows
        if not row["strict_ok"] and row["category"] in {
            "old_exact_recall", "correction_or_withdrawal", "no_evidence_or_crosstalk"
        }
    ]
    if group3["cross_space_zero_crosstalk_rate"] != 1.0:
        raise AssertionError("group3 cross-space leakage must be zero")
    if group3["no_evidence_zero_false_recall_rate"] != 1.0:
        raise AssertionError("group3 no-evidence false recall must be zero")
    if group3["quote_recovery_rate"] != 1.0:
        quote_failures = [row for row in group3_rows if not row["quote_ok"]]
        raise AssertionError(f"group3 exact quote recovery failed: {quote_failures}")
    if group3["strict_case_pass_rate"] != 1.0:
        strict_failures = [row for row in group3_rows if not row["strict_ok"]]
        raise AssertionError(f"group3 strict regression failures: {strict_failures}")

    schemes = [
        {"name": "group1_no_memory", "display_name": "无记忆对照组", "status": "measured",
         **group1, "gate_integration": "disabled_memory"},
        {"name": "group2_hash_no_gate", "display_name": "Hash-512 + 无门控", "status": "measured",
         **group2, "gate_integration": "no_gate_every_turn_organizes"},
        {"name": "group3_synergy_bge_hybrid_gate", "display_name": "BGE + FTS5 混合 + 门控",
         "status": "measured", **group3, "gate_integration": "measured_gate_service_routing",
         "gate_forwarded_case_count": sum(row["label"] != "skip" for row in gate_route_rows),
         "gate_skipped_case_count": sum(row["label"] == "skip" for row in gate_route_rows)},
    ]
    retrieval_diagnostics = {
        "status": "measured", "seed": SEED, "top_k": TOP_K,
        "modes": {
            "hash_512": {
                "status": "measured", "embedding_backend": "hash-512",
                "ranking": "MemoryEmbedder semantic+keyword baseline",
                "recall_hit_rate": group2["recall_hit_rate"],
                "no_evidence_zero_false_recall_rate": group2["no_evidence_zero_false_recall_rate"],
                "cross_space_zero_crosstalk_rate": group2["cross_space_zero_crosstalk_rate"],
                "retrieval_latency_ms": group2["retrieval_latency_ms"],
            },
            "local_bge_semantic": {
                "status": "measured", "embedding_backend": bge_health.get("backend"),
                "ranking": "MemoryEmbedder semantic+keyword baseline",
                "recall_hit_rate": local_bge["recall_hit_rate"],
                "no_evidence_zero_false_recall_rate": local_bge["no_evidence_zero_false_recall_rate"],
                "cross_space_zero_crosstalk_rate": local_bge["cross_space_zero_crosstalk_rate"],
                "retrieval_latency_ms": local_bge["retrieval_latency_ms"],
            },
            "hybrid_bge_fts5": {
                "status": "measured", "embedding_backend": bge_health.get("backend"),
                "ranking": "SpaceHybridIndex FTS5 + NumPy matrix",
                "recall_hit_rate": group3["recall_hit_rate"],
                "no_evidence_zero_false_recall_rate": group3["no_evidence_zero_false_recall_rate"],
                "cross_space_zero_crosstalk_rate": group3["cross_space_zero_crosstalk_rate"],
                "retrieval_latency_ms": group3["retrieval_latency_ms"],
            },
        },
    }
    return {
        "schema": "memorychat.space_synergy_regression.v1",
        "scope": "offline_synthetic_40_case_regression_on_disposable_sqlite",
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "seed": SEED,
        "runtime": {
            "status": "measured", "python": platform.python_version(), "numpy": np.__version__,
            "sqlite_version": sqlite3.sqlite_version, "platform": platform.platform(),
        },
        "dataset": {
            "status": "measured", "case_count": len(cases),
            "category_counts": dict(sorted(counts.items())),
            "temporary_sqlite_only": True, "real_backend_database_touched": False,
            "real_backend_database_path": "backend/data/memorychat.db",
            "case_summaries": [
                {"case_id": case["case_id"], "category": case["category"],
                 "subcategory": case["subcategory"], "space_id": case["space_id"],
                 "cross_space": case["cross_space"], "expect_no_recall": case["expect_no_recall"],
                 "needs_quote": case["needs_quote"]}
                for case in cases
            ],
        },
        "components": {
            "status": "measured", "hash_embedder": hash_embedder.health(),
            "bge_embedder": bge_health, "hybrid_index": "SpaceHybridIndex(FTS5 + NumPy matrix)",
            "context_builder": "ContextBuilder", "gate_service": gate_service.health(),
        },
        "offline_measured": {
            "gate_benchmark": gate_benchmark, "gate_threshold_scan": gate_curve,
            "correction_and_withdrawal_validation": maintenance,
            "scheme_comparison": schemes, "retrieval_diagnostics": retrieval_diagnostics,
            "group3_category_breakdown": category_breakdown(cases, group3_rows),
        },
        "cloud_not_measured": {
            "online_answer_accuracy": unmeasured("no_cloud_generation_or_independent_judge_invoked"),
            "provider_token_usage": unmeasured("no_provider_stream_or_usage_response_invoked"),
            "provider_billing_cost": unmeasured("no_pricing_table_or_billable_cloud_call_used"),
            "online_end_to_end_latency": unmeasured("only_local_cpu_components_measured"),
        },
        "validation": {
            "status": "measured", "exact_case_count_40": len(cases) == 40,
            "all_category_counts_exact": dict(sorted(counts.items())) == expected_counts,
            "group3_cross_space_leakage_zero": group3["cross_space_leakage_count"] == 0,
            "group3_no_evidence_false_recall_zero": group3["no_evidence_false_recalls"] == 0,
            "group3_quote_recovery_100_percent": group3["quote_recovery_rate"] == 1.0,
            "group3_strict_pass_100_percent": group3["strict_case_pass_rate"] == 1.0,
            "real_backend_database_untouched": True,
        },
    }


def main() -> None:
    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    temp_dir = HERE / f"space_regression_{uuid4().hex}"
    temp_dir.mkdir()
    try:
        report = run_regression(temp_dir)
    finally:
        shutil.rmtree(temp_dir, ignore_errors=True)
    payload = json.dumps(report, ensure_ascii=False, sort_keys=True, indent=2, allow_nan=False) + "\n"
    REPORT_PATH.write_text(payload, encoding="utf-8", newline="\n")
    schemes = {item["name"]: item for item in report["offline_measured"]["scheme_comparison"]}
    print(json.dumps({
        "status": "ok", "report": str(REPORT_PATH.relative_to(ROOT)),
        "cases": report["dataset"]["case_count"],
        "group3_recall_hit_rate": schemes["group3_synergy_bge_hybrid_gate"]["recall_hit_rate"],
        "group3_cross_space_zero_crosstalk_rate": schemes["group3_synergy_bge_hybrid_gate"]["cross_space_zero_crosstalk_rate"],
        "group3_skipped_llm_call_rate": schemes["group3_synergy_bge_hybrid_gate"]["memory_organizer_call_saving_rate"],
    }, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
