from __future__ import annotations

"""
Real Chinese Persona & Episodic Memory Dataset Builder (`DuLeMon` + `KvPI`).

Sources & Open-Source Licenses:
  1. Baidu `DuLeMon` (ACL 2022 Findings: "Long Time No See! Open-Domain Conversation
     with Long-Term Persona Memory", Xu et al., 2022)
     - Official Repo: https://github.com/PaddlePaddle/Research/tree/master/NLP/ACL2022-DuLeMon
     - Official Archive: https://dialogue.bj.bcebos.com/Knover/DuLeMon.zip
     - SHA-256: 797680b350dcb401cbe6255362c84e32c37363c983ffccaa0c0000bc75e3bde3
     - License: Apache-2.0 (PaddlePaddle Research / LUGE Open Dataset)

  2. `KvPI` Chinese Profile Consistency Corpus (ACL 2021: "BoB: BERT Over BERT for
     Training Persona-based Dialogue Models from Limited Personalized Data", Song et al.)
     - Official Repo: https://github.com/songhaoyu/KvPI
     - Direct File: https://raw.githubusercontent.com/songhaoyu/KvPI/master/data/KvPI_test.txt
     - License: MIT

Output Splits (`ml_experiments/data/`):
  - `train.jsonl`, `dev.jsonl`, `test.jsonl`:
    Unified schema:
      {
        "id": "train_00001",
        "session_id": "dulemon_self_train_00042",
        "text": "从小就住在这，不过我会在两个月内搬去上海定居。",
        "context": "你是苏州人吧，你在这住多少年了呀？",
        "label": "skip" | "profile" | "episodic",
        "source": "dulemon_both" | "dulemon_self" | "kvpi" | "ai_assistant_hard_neg"
      }
  - `dulemon_eval_sessions.jsonl`:
    50 real multi-turn sessions from `DuLeMon/both/test.json` for Experiment 2
    (end-to-end Group 1 / Group 2 / Group 3 small-large model linkage evaluation).
  - `dataset_stats.json`:
    Full split counts, class balance, source provenance, and 0-leakage verification.
"""

import argparse
import ast
from collections import Counter
import hashlib
import json
from pathlib import Path
import random
import re
from typing import Any
import zipfile

import httpx

ROOT = Path(__file__).resolve().parents[1]
HOST_REPO_DATA_DIR = Path(r"e:\AgentProject\MemoryChat\ml_experiments\data")

DULEMON_URL = "https://dialogue.bj.bcebos.com/Knover/DuLeMon.zip"
DULEMON_SHA256 = "797680b350dcb401cbe6255362c84e32c37363c983ffccaa0c0000bc75e3bde3"
KVPI_URL = "https://raw.githubusercontent.com/songhaoyu/KvPI/master/data/KvPI_test.txt"

# Explicit first-person time-bounded event / plan / recent change triggers -> `episodic`
EPISODIC_PATTERN = re.compile(
    r"(最近|近期|这几天|这段时间|这阵子|这周|下周|上周|这个月|下个月|上个月|"
    r"明天|后天|今晚|待会儿|一会儿还得|一会还得|下班后|"
    r"周末打算|周末准备|周末要去|周末计划|打算去|准备去|计划去|计划在|准备考|打算考|打算换|打算买|准备搬|"
    r"正在准备|正在学|正在找工作|正在忙|正在装修|正在减肥|正在备考|正在实习|正在住院|正在写|"
    r"快要|马上要|即将|\d+\s*(?:天|周|星期|个月|礼拜)(?:内|后|前|以内|之后)|"
    r"刚换了|刚搬|刚辞职|刚毕业|刚买|刚考完|刚生病|刚失业|刚回|现在失业|"
    r"今天请假|今天打算|今天准备|放假打算|寒假打算|暑假打算|年底打算|月底要)"
)

# Durable first-person identity / occupation / trait / habit / preference triggers -> `profile`
PROFILE_SELF_PATTERN = re.compile(
    r"(我是|我叫|我的名字|我在.{1,12}(?:工作|上班|打工|读书|上学|读研|定居)|"
    r"我住|我家在|我家住|我老家|我来自|我毕业于|我学的是|我的专业|"
    r"我喜欢|我最喜欢|我特别喜欢|我超级爱|我爱吃|我爱看|我爱听|我平时|我习惯|我一般|我每天|我经常|我常常|"
    r"我不喜欢|我不爱|我不吃|我从不|我戒了|我对.{1,8}过敏|"
    r"我养了|我有一只|我有一条|我家狗|我家猫|我的小狗|我的小猫|"
    r"我有个|我有孩子|我是个|我性格|我比较内向|我比较外向|我擅长|我会弹|我会说)"
)

# Any first-person cue that could leak personal state into `skip` if left unfiltered
ANY_FIRST_PERSON_MEMORY_CUE = re.compile(
    r"(我是|我叫|我在|我住|我家|我们家|我爸|我妈|我父母|我老婆|我老公|我男朋友|我女朋友|我孩子|我儿子|我女儿|"
    r"我哥|我姐|我弟|我妹|我养|我有|我喜欢|我爱|我平时|我习惯|我每天|我经常|我不吃|我不喜欢|过敏|"
    r"我最近|我打算|我准备|我计划|我刚|我现在|我明天|我下周|我周末|我去|我学|我的工作|我的专业|我失业|我辞职)"
)

# Real third-person subjects in DuLeMon/KvPI where speaker describes OTHERS, not themselves
THIRD_PERSON_SUBJECT_PATTERN = re.compile(
    r"(新闻上说|听说有人|我听说有家长|很多家长|很多人|有些人|别人常说|网友说|"
    r"他平时|她平时|他们平时|他喜欢|她喜欢|他最近|她最近|我朋友他|我同事他|我室友他)"
)


# Realistic AI-Chat client queries + adversarial third-person / negation hard negatives
# Partitioned strictly by group index into train / dev / test so zero templates leak.
CURATED_AI_CHAT_AND_HARD_NEGATIVES: list[tuple[str, str, str]] = [
    # --- Pure AI Tool / Programming / Knowledge Queries (`skip`) ---
    ("帮我用 Python 写一段非递归的二叉树中序遍历代码。", "", "skip"),
    ("TCP 三次握手和四次挥手各自解决的核心问题是什么？", "", "skip"),
    ("请把上面这段中文项目简介翻译成地道的学术英文。", "", "skip"),
    ("SQLite 开启 WAL 模式后为什么并发读性能会明显提升？", "", "skip"),
    ("帮我检查一下这段 SQL 多表左连接语句有没有索引失效的问题。", "", "skip"),
    ("用三句话总结一下 Transformer 自注意力机制的计算复杂度来源。", "", "skip"),
    ("React 里面 useMemo 和 useCallback 在什么场景下才真正有必要使用？", "", "skip"),
    ("帮我把这份杂乱的会议纪要整理成带行动项的 Markdown 表格。", "", "skip"),
    ("为什么交叉熵损失函数在多分类任务中比均方误差收敛更快？", "", "skip"),
    ("Git rebase 和 git merge 在团队分支管理上各有什么优缺点？", "", "skip"),
    ("帮我解释一下这个 KeyError 异常堆栈应该从哪一行开始排查。", "", "skip"),
    ("HTTP 状态码 401 和 403 在权限设计上的语义区别是什么？", "", "skip"),
    ("帮我生成 5 个测试正则表达式边界情况的邮箱字符串样例。", "", "skip"),
    ("Linux 下怎么查看某个端口目前被哪个进程占用了？", "", "skip"),
    ("请对比一下 TF-IDF 稀疏检索和稠密向量检索各自的优缺点。", "", "skip"),
    ("FastAPI 里面的 Depends 依赖注入底层是怎么管理生命周期的？", "", "skip"),
    ("帮我润色一下这段毕业论文致谢，语气真挚自然一点，不要太浮夸。", "", "skip"),
    ("Docker 镜像多阶段构建是怎么减小最终产物提交体积的？", "", "skip"),
    ("能用通俗的例子解释一下什么是余弦相似度和内积的关系吗？", "", "skip"),
    ("收到，非常清楚，那先按刚才说的第二个方案往下推进吧。", "", "skip"),
    ("哈哈太形象了，刚才那个比喻一下就让我看懂了，谢谢！", "", "skip"),
    ("早上好呀，先帮我列一下快速排序和归并排序的稳定性对比。", "", "skip"),
    ("好的明白了，不用再展开细节了，直接给我最终命令就行。", "", "skip"),
    ("这几段日志看起来没有明显报错，会不会是超时时间设得太短了？", "", "skip"),
    # --- Adversarial Third-Person & Negation Hard Negatives (`skip`) ---
    ("我室友平时每天早上六点起床背单词，帮他推荐一款安静的闹钟吧。", "你想买什么类型的闹钟？", "skip"),
    ("我同事特别喜欢喝无糖冰美式，每次下午开会都要点超大杯。", "你们办公室下午一般喝什么？", "skip"),
    ("我表哥下周三要去深圳出差，帮他查一下福田高铁站附近的酒店。", "需要查哪里的住宿？", "skip"),
    ("我闺蜜对芒果和海鲜严重过敏，周末请她吃饭选什么菜系比较稳妥？", "周末聚餐想吃什么？", "skip"),
    ("我朋友是做前端开发的，他平时最讨厌别人写没有类型的 JavaScript。", "为什么聊起 TypeScript 了？", "skip"),
    ("我们部门新来的实习生最近在准备考研复试，大家都在帮他分担杂活。", "最近团队里忙不忙？", "skip"),
    ("我大学同学上个月刚搬去杭州工作，听说那边互联网节奏还挺快的。", "有朋友在浙江发展吗？", "skip"),
    ("我邻居家养了一只金毛和两只布偶猫，每天傍晚在小区里遛弯特别热闹。", "小区里养宠物的人多吗？", "skip"),
    ("还不确定下周末要不要去爬山，如果下大雨的话可能就取消不去啦。", "这周末有什么安排吗？", "skip"),
    ("我以前好像听说过 Rust 这门语言，不过从来没有真正动手写过。", "你用过系统级编程语言吗？", "skip"),
    ("其实我也说不准到底哪家咖啡好喝，平时根本没怎么研究过咖啡豆。", "你平时挑咖啡豆看产地吗？", "skip"),
    ("不是说我要换工作啦，我是替我大学室友打听一下广州的算法岗行情。", "你最近在看新的工作机会吗？", "skip"),
    ("我弟弟今年刚上高二，天天熬夜刷物理竞赛题，家里人都挺心疼他的。", "家里小孩学业压力大吗？", "skip"),
    ("网上很多人都在推荐生酮饮食减肥，这种做法长期坚持真的安全吗？", "怎么看待流行的饮食法？", "skip"),
    ("我老板平时开会特别讲究结论先行，帮我把这页汇报 PPT 改得精炼点。", "这页幻灯片给谁汇报？", "skip"),
    ("刚才提到的那位博主是北大法学院毕业的，并不是说我自己学法律哈。", "哦哦我是不是记错你的专业了？", "skip"),
    ("听说隔壁课题组的师兄下个月要去参加 ACL 国际会议做口头报告。", "你们学院最近有什么学术动态？", "skip"),
    ("我发小准备今年十一假期去冰岛自驾游，让我帮他参谋一下防风冲锋衣。", "怎么突然看起户外装备了？", "skip"),
    # --- Realistic Developer / Student `profile` & `episodic` Contrast Pairs ---
    ("我是计算机科学与技术专业的大四学生，主力语言是 Python 和 TypeScript。", "可以先简单介绍一下你的技术背景吗？", "profile"),
    ("我平时写代码习惯函数名尽量自解释，不喜欢在每行后面写废话注释。", "你对代码生成风格有什么偏好？", "profile"),
    ("我对花生和乳糖过敏，平时点饮品只喝燕麦奶或者纯美式。", "饮食上有什么需要我长期留意的忌口吗？", "profile"),
    ("记住我叫林宇，目前在广州一家做企业级 SaaS 的团队担任后端工程师。", "怎么称呼你比较好？", "profile"),
    ("我平时回答问题喜欢直接看核心结论和对比表格，不需要冗长的客套铺垫。", "希望我用什么样的风格回复你？", "profile"),
    ("我每天晚上十一点半之前必须睡觉，不喜欢熬夜赶代码。", "你平时的作息习惯是怎样的？", "profile"),
    ("下周五下午两点我要进行计算机应用综合实习答辩，这几天正在打磨 PPT。", "近期有什么重要的截止节点吗？", "episodic"),
    ("最近这两周我正在集中攻关 MemoryChat 个人记忆小模型联动实验。", "你这段时间主要在忙什么项目？", "episodic"),
    ("明天上午十点我约了校医院拔智齿，下午估计得在宿舍休息半天。", "明天的日程安排紧不紧？", "episodic"),
    ("下个月初我要去深圳南山区的新公司报到实习，这周末打算过去看房。", "毕业实习定下来了吗？", "episodic"),
    ("这周日我打算和实验室同学一起参加校园黑客松，准备做一个本地知识库插件。", "周末有什么计划？", "episodic"),
    ("我刚把后端的 SQLite 数据库迁移脚本调通，今晚准备继续跑通评测流水线。", "今天开发进度怎么样？", "episodic"),
]


def detokenize_zh(raw: str) -> str:
    """Removes word-segmentation whitespace between CJK characters while keeping ASCII tokens clean."""
    text = raw.strip()
    cjk = r"\u4e00-\u9fff\u3000-\u303f\uff00-\uffef"
    text = re.sub(rf"(?<=[{cjk}])\s+(?=[{cjk}0-9])", "", text)
    text = re.sub(rf"(?<=[0-9])\s+(?=[{cjk}])", "", text)
    text = re.sub(rf"(?<=[{cjk}])\s+(?=[a-zA-Z])", " ", text)
    text = re.sub(rf"(?<=[a-zA-Z])\s+(?=[{cjk}])", " ", text)
    text = re.sub(r"\s{2,}", " ", text)
    return text.strip()


def normalize_for_dedup(text: str) -> str:
    return re.sub(r"[\s\W_]+", "", text.lower())


def ensure_raw_datasets(raw_dir: Path) -> tuple[Path, Path]:
    """Downloads and extracts Baidu DuLeMon.zip (with SHA-256 check) + KvPI_test.txt if needed."""
    raw_dir.mkdir(parents=True, exist_ok=True)
    zip_path = raw_dir / "DuLeMon.zip"
    extracted_root = raw_dir / "dulemon_extracted" / "DuLeMon"

    if not zip_path.exists():
        print(f"[Download] Streaming Baidu DuLeMon -> {zip_path}")
        with httpx.stream("GET", DULEMON_URL, timeout=120.0, follow_redirects=True) as resp:
            resp.raise_for_status()
            with zip_path.open("wb") as fw:
                for chunk in resp.iter_bytes(256 * 1024):
                    fw.write(chunk)

    digest = hashlib.sha256(zip_path.read_bytes()).hexdigest()
    if digest != DULEMON_SHA256:
        raise ValueError(f"DuLeMon.zip SHA256 mismatch: got {digest}, expected {DULEMON_SHA256}")
    print(f"[Verified] DuLeMon.zip ({zip_path.stat().st_size:,} B, sha256={digest[:16]}...)")

    if not (extracted_root / "both" / "train.json").exists():
        with zipfile.ZipFile(zip_path) as zf:
            zf.extractall(raw_dir / "dulemon_extracted")

    kvpi_path = raw_dir / "KvPI_test.txt"
    if not kvpi_path.exists():
        print(f"[Download] Fetching KvPI corpus -> {kvpi_path}")
        resp = httpx.get(KVPI_URL, timeout=60.0, follow_redirects=True)
        resp.raise_for_status()
        kvpi_path.write_bytes(resp.content)
    print(f"[Verified] KvPI_test.txt ({kvpi_path.stat().st_size:,} B)")

    return extracted_root, kvpi_path


def extract_candidates_from_dulemon_file(
    json_path: Path,
    source_tag: str,
    session_prefix: str,
    start_idx: int = 0,
    end_idx: int | None = None,
) -> dict[str, list[dict[str, Any]]]:
    """Extracts clean `profile`, `episodic`, `skip_regular`, and `skip_hard` candidates from a DuLeMon JSONL split."""
    buckets: dict[str, list[dict[str, Any]]] = {
        "profile": [],
        "episodic": [],
        "skip_regular": [],
        "skip_hard": [],
    }
    lines = [ln for ln in json_path.read_text(encoding="utf-8").splitlines() if ln.strip()]
    subset = lines[start_idx:end_idx]

    for offset, line in enumerate(subset):
        sess_idx = start_idx + offset
        session_id = f"{session_prefix}_{sess_idx:05d}"
        obj = json.loads(line)

        persona_map: dict[str, str] = {}
        for key in ("user_said_persona", "p1_persona", "p2_persona"):
            for raw_p in obj.get(key, []):
                if ":" in raw_p:
                    pid, pbody = raw_p.split(":", 1)
                    persona_map[pid.strip()] = detokenize_zh(pbody)

        prev_utt = ""
        for turn in obj.get("conversation", []):
            parts = turn.split("\t")
            raw_head = parts[0]
            tags = [t.strip() for t in parts[1].split(",") if t.strip()] if len(parts) > 1 else []
            if ":" not in raw_head:
                continue

            speaker, raw_body = raw_head.split(":", 1)
            speaker = speaker.strip()
            text = detokenize_zh(raw_body)
            if not (8 <= len(text) <= 96):
                prev_utt = text
                continue

            u_tags = [t for t in tags if t.startswith("U")]
            is_human_speaker = (source_tag == "dulemon_both" and speaker == "Usr") or (
                source_tag == "dulemon_self" and speaker in ("p1", "p2")
            )

            if is_human_speaker and u_tags:
                grounded_personas = " ".join(persona_map.get(t, "") for t in u_tags)
                has_self_subject = "我" in text or "咱" in text
                if has_self_subject and (EPISODIC_PATTERN.search(text) or EPISODIC_PATTERN.search(grounded_personas)):
                    buckets["episodic"].append(
                        {
                            "session_id": session_id,
                            "text": text,
                            "context": prev_utt,
                            "label": "episodic",
                            "source": source_tag,
                        }
                    )
                elif PROFILE_SELF_PATTERN.search(text):
                    buckets["profile"].append(
                        {
                            "session_id": session_id,
                            "text": text,
                            "context": prev_utt,
                            "label": "profile",
                            "source": source_tag,
                        }
                    )
            elif not tags:
                # Strictly exclude any hidden first-person memory disclosures from `skip`
                if not ANY_FIRST_PERSON_MEMORY_CUE.search(text) and not EPISODIC_PATTERN.search(text):
                    if THIRD_PERSON_SUBJECT_PATTERN.search(text):
                        buckets["skip_hard"].append(
                            {
                                "session_id": session_id,
                                "text": text,
                                "context": prev_utt,
                                "label": "skip",
                                "source": source_tag,
                            }
                        )
                    else:
                        buckets["skip_regular"].append(
                            {
                                "session_id": session_id,
                                "text": text,
                                "context": prev_utt,
                                "label": "skip",
                                "source": source_tag,
                            }
                        )

            prev_utt = text

    return buckets


def extract_candidates_from_kvpi(
    kvpi_path: Path,
    start_idx: int,
    end_idx: int,
    split_name: str,
) -> dict[str, list[dict[str, Any]]]:
    """Extracts profile-consistent (`entailed`) vs irrelevant dialogue turns from KvPI."""
    buckets: dict[str, list[dict[str, Any]]] = {"profile": [], "skip_regular": []}
    lines = [ln for ln in kvpi_path.read_text(encoding="utf-8").splitlines() if ln.strip()][start_idx:end_idx]

    for offset, line in enumerate(lines):
        cols = line.split("\t")
        if len(cols) < 3 or "<SEP>" not in cols[0]:
            continue
        prof_raw, post_raw = cols[0].split("<SEP>", 1)
        consistency_flag = cols[2].strip()  # 0=entailed, 1=irrelevant, 2=contradicted
        post_text = detokenize_zh(post_raw)
        if not (8 <= len(post_text) <= 80):
            continue

        session_id = f"kvpi_{split_name}_{start_idx + offset:05d}"
        if consistency_flag == "0" and PROFILE_SELF_PATTERN.search(post_text) and not EPISODIC_PATTERN.search(post_text):
            buckets["profile"].append(
                {
                    "session_id": session_id,
                    "text": post_text,
                    "context": "",
                    "label": "profile",
                    "source": "kvpi",
                }
            )
        elif consistency_flag == "1" and not ANY_FIRST_PERSON_MEMORY_CUE.search(post_text) and not EPISODIC_PATTERN.search(post_text):
            buckets["skip_regular"].append(
                {
                    "session_id": session_id,
                    "text": post_text,
                    "context": "",
                    "label": "skip",
                    "source": "kvpi",
                }
            )
    return buckets


def sample_deduped(
    pool: list[dict[str, Any]],
    target_n: int,
    seen_texts: set[str],
    rng: random.Random,
    max_per_session: int = 2,
) -> list[dict[str, Any]]:
    """Samples up to `target_n` items with global normalized-text deduplication and per-session cap."""
    shuffled = list(pool)
    rng.shuffle(shuffled)
    chosen: list[dict[str, Any]] = []
    per_sess_counts: Counter[str] = Counter()

    for item in shuffled:
        if len(chosen) >= target_n:
            break
        norm = normalize_for_dedup(item["text"])
        if len(norm) < 5 or norm in seen_texts:
            continue
        if per_sess_counts[item["session_id"]] >= max_per_session:
            continue
        seen_texts.add(norm)
        per_sess_counts[item["session_id"]] += 1
        chosen.append(item)
    return chosen


def export_eval_sessions(dulemon_root: Path, out_path: Path, count: int = 50) -> int:
    """Exports 50 real multi-turn sessions from DuLeMon/both/test.json for Experiment 2."""
    test_file = dulemon_root / "both" / "test.json"
    lines = [ln for ln in test_file.read_text(encoding="utf-8").splitlines() if ln.strip()]
    exported: list[dict[str, Any]] = []

    for idx, line in enumerate(lines):
        if len(exported) >= count:
            break
        obj = json.loads(line)
        personas: list[dict[str, str]] = []
        for raw_p in obj.get("user_said_persona", []):
            if ":" in raw_p:
                pid, body = raw_p.split(":", 1)
                personas.append({"id": pid.strip(), "fact": detokenize_zh(body)})
        if len(personas) < 2:
            continue

        turns: list[dict[str, Any]] = []
        for raw_turn in obj.get("conversation", []):
            parts = raw_turn.split("\t")
            head = parts[0]
            tags = [t.strip() for t in parts[1].split(",") if t.strip().startswith("U")] if len(parts) > 1 else []
            if ":" not in head:
                continue
            spk, body = head.split(":", 1)
            role = "user" if spk.strip() == "Usr" else "assistant"
            turns.append(
                {
                    "role": role,
                    "text": detokenize_zh(body),
                    "grounded_persona_ids": tags,
                }
            )
        if len(turns) >= 8:
            exported.append(
                {
                    "session_id": f"dulemon_eval_{idx:03d}",
                    "user_personas": personas,
                    "turns": turns,
                }
            )

    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8") as fw:
        for row in exported:
            fw.write(json.dumps(row, ensure_ascii=False) + "\n")
    return len(exported)


def build_all_splits(raw_dir: Path, out_dirs: list[Path], seed: int = 42) -> dict[str, Any]:
    rng = random.Random(seed)
    dulemon_root, kvpi_path = ensure_raw_datasets(raw_dir)

    # Strictly disjoint session partitions across train / dev / test!
    #   train: DuLeMon/both/train (0..2401) + DuLeMon/self/train (0..17000) + KvPI (0..2200)
    #   dev:   DuLeMon/both/dev   (0..300)  + DuLeMon/self/train (17000..20000) + KvPI (2200..2800)
    #   test:  DuLeMon/both/test  (0..300)  + DuLeMon/self/train (20000..23000) + KvPI (2800..3500)
    split_configs = {
        "train": {
            "both_file": dulemon_root / "both" / "train.json",
            "both_prefix": "dulemon_both_train",
            "self_range": (0, 17000),
            "self_prefix": "dulemon_self_train",
            "kvpi_range": (0, 2200),
            "targets": {"skip": 1720, "profile": 1240, "episodic": 880},
            "curated_slice": (0, 38),
        },
        "dev": {
            "both_file": dulemon_root / "both" / "dev.json",
            "both_prefix": "dulemon_both_dev",
            "self_range": (17000, 20000),
            "self_prefix": "dulemon_self_dev",
            "kvpi_range": (2200, 2800),
            "targets": {"skip": 220, "profile": 160, "episodic": 120},
            "curated_slice": (38, 46),
        },
        "test": {
            "both_file": dulemon_root / "both" / "test.json",
            "both_prefix": "dulemon_both_test",
            "self_range": (20000, 23000),
            "self_prefix": "dulemon_self_test",
            "kvpi_range": (2800, 3500),
            "targets": {"skip": 220, "profile": 160, "episodic": 120},
            "curated_slice": (46, len(CURATED_AI_CHAT_AND_HARD_NEGATIVES)),
        },
    }

    global_seen_texts: set[str] = set()
    splits_data: dict[str, list[dict[str, Any]]] = {}

    for split_name in ("train", "dev", "test"):
        cfg = split_configs[split_name]
        b_both = extract_candidates_from_dulemon_file(
            cfg["both_file"], "dulemon_both", cfg["both_prefix"]
        )
        b_self = extract_candidates_from_dulemon_file(
            dulemon_root / "self" / "train.json",
            "dulemon_self",
            cfg["self_prefix"],
            start_idx=cfg["self_range"][0],
            end_idx=cfg["self_range"][1],
        )
        b_kvpi = extract_candidates_from_kvpi(
            kvpi_path, cfg["kvpi_range"][0], cfg["kvpi_range"][1], split_name
        )

        # Curated AI-assistant & adversarial third-person/negation hard negatives (disjoint slice per split)
        c_start, c_end = cfg["curated_slice"]
        curated_rows: list[dict[str, Any]] = []
        for idx, (txt, ctx, lbl) in enumerate(CURATED_AI_CHAT_AND_HARD_NEGATIVES[c_start:c_end]):
            norm = normalize_for_dedup(txt)
            if norm not in global_seen_texts:
                global_seen_texts.add(norm)
                curated_rows.append(
                    {
                        "session_id": f"curated_{split_name}_{idx:03d}",
                        "text": txt,
                        "context": ctx,
                        "label": lbl,
                        "source": "ai_assistant_hard_neg",
                    }
                )

        curated_by_label = Counter(r["label"] for r in curated_rows)
        targets = cfg["targets"]

        # Prioritize `dulemon_both` + `skip_hard` before filling remainder from `dulemon_self` & `kvpi`
        need_skip = max(0, targets["skip"] - curated_by_label["skip"])
        hard_pool = b_both["skip_hard"] + b_self["skip_hard"]
        skip_hard_picked = sample_deduped(hard_pool, min(len(hard_pool), need_skip // 5), global_seen_texts, rng)
        rem_skip = need_skip - len(skip_hard_picked)
        reg_skip_pool = b_both["skip_regular"] + b_kvpi["skip_regular"] + b_self["skip_regular"]
        skip_reg_picked = sample_deduped(reg_skip_pool, rem_skip, global_seen_texts, rng)

        need_profile = max(0, targets["profile"] - curated_by_label["profile"])
        prof_both = sample_deduped(b_both["profile"], min(len(b_both["profile"]), need_profile // 3), global_seen_texts, rng)
        prof_kvpi = sample_deduped(b_kvpi["profile"], min(len(b_kvpi["profile"]), need_profile // 8), global_seen_texts, rng)
        rem_profile = need_profile - len(prof_both) - len(prof_kvpi)
        prof_self = sample_deduped(b_self["profile"], rem_profile, global_seen_texts, rng)

        need_episodic = max(0, targets["episodic"] - curated_by_label["episodic"])
        epi_both = sample_deduped(b_both["episodic"], min(len(b_both["episodic"]), need_episodic // 3), global_seen_texts, rng)
        rem_epi = need_episodic - len(epi_both)
        epi_self = sample_deduped(b_self["episodic"], rem_epi, global_seen_texts, rng)

        merged = (
            curated_rows
            + skip_hard_picked
            + skip_reg_picked
            + prof_both
            + prof_kvpi
            + prof_self
            + epi_both
            + epi_self
        )
        rng.shuffle(merged)

        finalized: list[dict[str, Any]] = []
        for i, row in enumerate(merged, start=1):
            finalized.append(
                {
                    "id": f"{split_name}_{i:05d}",
                    "session_id": row["session_id"],
                    "text": row["text"],
                    "context": row["context"],
                    "label": row["label"],
                    "source": row["source"],
                }
            )
        splits_data[split_name] = finalized

    # Strict Zero-Leakage Verification (both session_id AND normalized text!)
    sessions_by_split = {sp: {r["session_id"] for r in rows} for sp, rows in splits_data.items()}
    texts_by_split = {sp: {normalize_for_dedup(r["text"]) for r in rows} for sp, rows in splits_data.items()}

    leakage_checks = {
        "session_overlap_train_dev": len(sessions_by_split["train"] & sessions_by_split["dev"]),
        "session_overlap_train_test": len(sessions_by_split["train"] & sessions_by_split["test"]),
        "session_overlap_dev_test": len(sessions_by_split["dev"] & sessions_by_split["test"]),
        "text_overlap_train_dev": len(texts_by_split["train"] & texts_by_split["dev"]),
        "text_overlap_train_test": len(texts_by_split["train"] & texts_by_split["test"]),
        "text_overlap_dev_test": len(texts_by_split["dev"] & texts_by_split["test"]),
    }
    if any(v != 0 for v in leakage_checks.values()):
        raise RuntimeError(f"Data leakage detected across splits: {leakage_checks}")

    stats: dict[str, Any] = {
        "dataset_name": "MemoryChat-DuLeMon-KvPI-Gate-v1",
        "sources": [
            {
                "name": "Baidu DuLeMon (ACL 2022 Findings)",
                "url": DULEMON_URL,
                "repo": "https://github.com/PaddlePaddle/Research/tree/master/NLP/ACL2022-DuLeMon",
                "sha256": DULEMON_SHA256,
                "license": "Apache-2.0",
            },
            {
                "name": "KvPI Chinese Profile Consistency Dataset (ACL 2021)",
                "url": KVPI_URL,
                "repo": "https://github.com/songhaoyu/KvPI",
                "license": "MIT",
            },
            {
                "name": "MemoryChat Curated AI-Assistant & Adversarial Hard Negatives",
                "description": "Disjoint programming/tool instructions + third-person/negation hard negatives",
                "license": "MIT",
            },
        ],
        "total_samples": sum(len(rows) for rows in splits_data.values()),
        "leakage_verification": leakage_checks,
        "splits": {},
    }

    for sp, rows in splits_data.items():
        stats["splits"][sp] = {
            "count": len(rows),
            "unique_sessions": len({r["session_id"] for r in rows}),
            "avg_text_chars": round(sum(len(r["text"]) for r in rows) / max(1, len(rows)), 1),
            "with_context_ratio": round(sum(1 for r in rows if r["context"]) / max(1, len(rows)), 4),
            "by_label": dict(sorted(Counter(r["label"] for r in rows).items())),
            "by_source": dict(sorted(Counter(r["source"] for r in rows).items())),
        }

    for target_dir in out_dirs:
        target_dir.mkdir(parents=True, exist_ok=True)
        for sp, rows in splits_data.items():
            sp_file = target_dir / f"{sp}.jsonl"
            with sp_file.open("w", encoding="utf-8") as fw:
                for row in rows:
                    fw.write(json.dumps(row, ensure_ascii=False) + "\n")
        eval_sess_cnt = export_eval_sessions(dulemon_root, target_dir / "dulemon_eval_sessions.jsonl", count=50)
        stats["eval_multi_turn_sessions"] = eval_sess_cnt
        (target_dir / "dataset_stats.json").write_text(
            json.dumps(stats, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
        )
        print(f"[Saved Splits] -> {target_dir} (eval_sessions={eval_sess_cnt})")

    return stats


def main() -> None:
    parser = argparse.ArgumentParser(description="Download and process Baidu DuLeMon + KvPI into MemoryGate splits")
    default_raw = (
        HOST_REPO_DATA_DIR / "raw"
        if HOST_REPO_DATA_DIR.parent.parent.exists()
        else Path(__file__).parent / "data" / "raw"
    )
    parser.add_argument("--raw-dir", type=Path, default=default_raw)
    parser.add_argument("--out-dir", type=Path, default=Path(__file__).parent / "data")
    parser.add_argument("--sync-host-dir", type=Path, default=HOST_REPO_DATA_DIR)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    out_dirs = [args.out_dir.resolve()]
    if args.sync_host_dir.parent.parent.exists() and args.sync_host_dir.resolve() not in out_dirs:
        out_dirs.append(args.sync_host_dir.resolve())

    stats = build_all_splits(raw_dir=args.raw_dir, out_dirs=out_dirs, seed=args.seed)
    print(json.dumps(stats, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
