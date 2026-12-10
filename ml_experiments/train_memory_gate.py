from __future__ import annotations

r"""
MemoryChat 自训门控小模型训练与校准流水线 (Plan A Small Model #1: MemoryGate)
================================================================================

【课程设计核心讲解定位】
本脚本承接《计算机应用综合实习》中“构建适应主题的小模型并与大模型联动调优”的核心任务。
在个人长期记忆对话系统中，日常约 70%～85% 的用户发言属于日常寒暄、一次性编程/翻译工具请求
或谈论无关他人（如“我室友喜欢早起”）。若每轮对话都盲目调用百亿参数大模型提取记忆，不仅会造成
成倍的 API Token 浪费与首字延迟，还容易引发“过度脑补”导致的记忆库污染。

因此，我们训练一个毫秒级本地三分类守门员小模型 `MemoryGate`：
  - `0: skip`     —— 日常闲聊、客观知识问答、单次工具指令、或第三人称他人描述（直接拦截，不调大模型）
  - `1: profile`  —— 用户的长期核心画像：身份职业、专业背景、稳定生活习惯与回复偏好（放行提炼）
  - `2: episodic` —— 用户的阶段性情景动态：近期计划、正在推进的项目、短期状态变化（放行提炼）

【数学门控决策规则（与 backend/ml/memory_gate.py 严格对齐）】
记模型对单条用户话轮 $x$ 输出的三分类后验概率为 $(P_{\text{skip}}, P_{\text{profile}}, P_{\text{episodic}})$，
令最高非闲聊类别 $c^* = \arg\max_{c \in \{\text{profile}, \text{episodic}\}} P_c$。
当且仅当同时满足：
    1) $P_{c^*} \ge \tau$（开发集校准的最优置信度阈值 $\tau$）
    2) $P_{c^*} > P_{\text{skip}}$（非闲聊类别概率严格高于闲聊类）
时，门控器输出类别 $c^*$ 并放行至后台大模型增量决策管线（ADD / UPDATE / NONE）；否则输出 `skip`。

【双模型对照架构】
  1. `--arch lr`（默认，纯 CPU 秒级训练，产生产线上线权重 `memory_gate.joblib`）：
     采用 `FeatureUnion` 融合多粒度中文字符级 N-Gram、词边界 N-Gram 与中英混合词元 TF-IDF 特征，
     配合类别均衡正则化逻辑回归（L2 Multinomial Logistic Regression）。具备 < 1ms 极速推理与极强的
     线性权重可解释性，且 100% 由标准 scikit-learn 算子构成，可被后端 `MemoryGateClassifier` 直接加载。
  2. `--arch rbt3`（深度学习微调对照架构）：
     基于哈工大讯飞联合实验室开源的 3 层轻量中文预训练编码器 `hfl/rbt3`（38.48M 参数，加载自本地
     `models/rbt3/`），使用带类别权重交叉熵、分层权重衰减（LayerNorm 免衰减）与线性预热学习率调度
     进行端到端微调，展示深层双向自注意力在复杂主语归属（区分“我”与“我室友”）上的表征优势。
"""

import argparse
from collections import Counter
from dataclasses import dataclass
import json
from pathlib import Path
import re
import sys
import time
from typing import Any, Literal

import joblib
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    precision_recall_fscore_support,
)
from sklearn.pipeline import FeatureUnion, Pipeline

# 仓库根目录与标准宿主机落盘目录解析
ROOT = Path(__file__).resolve().parents[1]
CANONICAL_HOST_ROOT = Path(r"e:\AgentProject\MemoryChat")

GateLabel = Literal["skip", "profile", "episodic"]
ORDERED_LABELS: tuple[GateLabel, ...] = ("skip", "profile", "episodic")
LABEL_TO_ID: dict[GateLabel, int] = {"skip": 0, "profile": 1, "episodic": 2}
ID_TO_LABEL: dict[int, GateLabel] = {0: "skip", 1: "profile", 2: "episodic"}


@dataclass(frozen=True)
class GateSample:
    """统一训练/验证/测试样本数据结构（对应 data/{train,dev,test}.jsonl）。"""

    sample_id: str
    session_id: str
    text: str
    context: str
    label: GateLabel
    source: str


# ==============================================================================
# 第一阶段：数据集加载与严格的跨集零泄漏校验 (Data Loading & Zero-Leakage Check)
# ==============================================================================


def _normalize_text_for_leakage_check(text: str) -> str:
    """去除标点与空白并转小写，用于严格校验训练/验证/测试集之间是否存在重复文本泄漏。"""
    return re.sub(r"[\s\W_]+", "", text.lower())


def load_jsonl_split(path: Path) -> list[GateSample]:
    """
    从 JSONL 文件加载单一切分集（train / dev / test）。

    每条样本包含：
      - `session_id`: 原始对话会话 ID（保证同一场多轮对话绝不横跨训练集与测试集）
      - `text`: 当前轮用户发言原文（线上推理时 `MemoryGateClassifier.predict(text)` 的直接输入）
      - `context`: 上一轮对话上下文（可供深度模型拼接消歧）
      - `label`: 三分类金标准标签 (`skip` / `profile` / `episodic`)
    """
    if not path.exists():
        raise FileNotFoundError(f"未找到数据集切分文件: {path}（请确认 ml_experiments/data/ 已就绪）")

    samples: list[GateSample] = []
    for line_no, raw_line in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
        line = raw_line.strip()
        if not line:
            continue
        row = json.loads(line)
        text = str(row.get("text") or "").strip()
        label = str(row.get("label") or "").strip()
        if not text or label not in LABEL_TO_ID:
            raise ValueError(f"{path.name}:{line_no} 存在非法样本或标签: {row}")
        samples.append(
            GateSample(
                sample_id=str(row.get("id") or f"{path.stem}_{line_no:05d}"),
                session_id=str(row.get("session_id") or f"sess_{line_no:05d}"),
                text=text,
                context=str(row.get("context") or "").strip(),
                label=label,  # type: ignore[arg-type]
                source=str(row.get("source") or "unknown"),
            )
        )
    return samples


def verify_split_isolation(splits: dict[str, list[GateSample]]) -> dict[str, int]:
    """
    在训练启动前强制验证 Session 级隔离与归一化文本级零泄漏。
    答辩讲解要点：若同一段对话的不同轮次同时出现在 train 和 test 中，模型可能靠记忆特定说话人名字虚高指标；
    本检查确保评测得到的泛化 Macro-F1 完全真实可信。
    """
    sessions = {name: {s.session_id for s in rows} for name, rows in splits.items()}
    texts = {name: {_normalize_text_for_leakage_check(s.text) for s in rows} for name, rows in splits.items()}

    report = {
        "session_overlap_train_dev": len(sessions["train"] & sessions["dev"]),
        "session_overlap_train_test": len(sessions["train"] & sessions["test"]),
        "session_overlap_dev_test": len(sessions["dev"] & sessions["test"]),
        "text_overlap_train_dev": len(texts["train"] & texts["dev"]),
        "text_overlap_train_test": len(texts["train"] & texts["test"]),
        "text_overlap_dev_test": len(texts["dev"] & texts["test"]),
    }
    if any(count != 0 for count in report.values()):
        raise RuntimeError(f"检测到数据集跨切分泄漏，拒绝训练: {report}")
    return report


# ==============================================================================
# 第二阶段：多粒度 TF-IDF 特征工程与逻辑回归管线 (FeatureUnion + LogisticRegression)
# ==============================================================================


def build_lr_pipeline(c_value: float = 2.5) -> Pipeline:
    """
    构建纯 scikit-learn 原生算子组成的 `MemoryGate-LR` 分类管线。

    【为什么采用三路 FeatureUnion 特征融合？】
      1. `char` (字符级 1~4 gram, sublinear_tf=True)：
         无需依赖外部中文分词器即可精准捕捉“我平时”“我喜欢”“最近在”“下周”“我是”等核心触发短语，
         同时避免分词错误切碎关键人称与时间副词组合。
      2. `char_wb` (句/词边界感知 2~4 gram)：
         会在文本首尾自动注入空白边界符，从而区分句首主语（如句首 `我是...`、`帮我...`）与句末语气词
         （如句末 `吗？`、`呀？`、`呢？` —— 中文疑问寒暄几乎全部属于 `skip` 负样本！）。
      3. `word` (中英混合词块 1~2 gram)：
         使用正则同时提取完整英文技术名词（如 `Python`, `FastAPI`, `React`, `SQLite`, `TCP`）与 2~4 字中文词块，
         强化开发者工具指令（如 `写一段 Python`）与个人技术栈画像（如 `主力语言是 Python`）的区分能力。

    【工程兼容性保证】
      整条 `Pipeline` 仅包含 scikit-learn 标准类（无任何自定义函数或 Lambda），因此保存为
      `memory_gate.joblib` 后，后端 `backend/ml/memory_gate.py` 中的 `MemoryGateClassifier`
      可在任意工作目录下通过 `joblib.load()` 零依赖加载并调用 `pipeline.predict_proba()`。
    """
    features = FeatureUnion(
        transformer_list=[
            (
                "char",
                TfidfVectorizer(
                    analyzer="char",
                    ngram_range=(1, 4),
                    sublinear_tf=True,
                    min_df=2,
                    max_features=40000,
                ),
            ),
            (
                "char_wb",
                TfidfVectorizer(
                    analyzer="char_wb",
                    ngram_range=(2, 4),
                    sublinear_tf=True,
                    min_df=2,
                    max_features=20000,
                ),
            ),
            (
                "word",
                TfidfVectorizer(
                    analyzer="word",
                    token_pattern=r"(?u)\b[a-zA-Z0-9_+#.-]{2,}\b|[\u4e00-\u9fff]{2,4}",
                    ngram_range=(1, 2),
                    sublinear_tf=True,
                    min_df=1,
                    max_features=20000,
                ),
            ),
        ]
    )

    classifier = LogisticRegression(
        C=c_value,
        class_weight="balanced",  # 自动按类别样本数反比加权，防止样本数最多的 skip 压制 episodic 召回率
        max_iter=1000,
        random_state=42,
    )

    return Pipeline(
        steps=[
            ("features", features),
            ("clf", classifier),
        ]
    )


# ==============================================================================
# 第三阶段：门控阈值决策与开发集网格校准 (Threshold Calibration on Dev Set)
# ==============================================================================


def predict_labels_with_threshold(
    texts: list[str],
    prob_matrix: np.ndarray,
    classes: list[str],
    threshold: float,
) -> list[GateLabel]:
    """
    严格复现 `backend/ml/memory_gate.py` 中 `MemoryGateClassifier.predict()` 的门控判定逻辑。

    给定预测概率矩阵 `prob_matrix` (N x 3) 与门控阈值 `threshold` (τ)：
      - 若清洗后文本长度 < 4，直接判定为 `skip`；
      - 取 `profile` 与 `episodic` 中概率较高者作为候选记忆类别 `best_non_skip`；
      - 当 `P(best_non_skip) >= τ` 且 `P(best_non_skip) > P(skip)` 时放行该类别，否则拦截为 `skip`。
    """
    idx_map = {str(cls): idx for idx, cls in enumerate(classes)}
    skip_idx = idx_map["skip"]
    prof_idx = idx_map["profile"]
    epi_idx = idx_map["episodic"]

    predictions: list[GateLabel] = []
    for text, row_probs in zip(texts, prob_matrix):
        if len(text.strip()) < 4:
            predictions.append("skip")
            continue
        p_skip = round(float(row_probs[skip_idx]), 4)
        p_prof = round(float(row_probs[prof_idx]), 4)
        p_epi = round(float(row_probs[epi_idx]), 4)

        best_non_skip: GateLabel = "profile" if p_prof >= p_epi else "episodic"
        non_skip_conf = p_prof if best_non_skip == "profile" else p_epi

        if non_skip_conf >= threshold and non_skip_conf > p_skip:
            predictions.append(best_non_skip)
        else:
            predictions.append("skip")
    return predictions


def tune_threshold_on_dev(
    dev_texts: list[str],
    dev_labels: list[GateLabel],
    dev_probs: np.ndarray,
    classes: list[str],
) -> tuple[float, list[dict[str, float]]]:
    """
    在独立开发集 `dev.jsonl` 上扫描门控阈值 τ ∈ [0.30, 0.70]（步长 0.02），寻找三分类 Macro-F1 最优点。

    答辩讲解要点：
      - τ 过低时：大量模棱两可的闲聊被误放行给大模型，导致后台 API 调用浪费；
      - τ 过高时：隐晦的个人记忆被误杀为 `skip`（漏记率上升，且大模型无法挽回被小模型拦截的样本）；
      - 在 `dev.jsonl` 而非 `test.jsonl` 上搜索 τ，严格遵守机器学习超参数调优规范。
    """
    curve: list[dict[str, float]] = []
    best_tau = 0.45
    best_macro_f1 = -1.0

    y_true_bin = [0 if y == "skip" else 1 for y in dev_labels]

    for step in range(21):
        tau = round(0.30 + step * 0.02, 2)
        preds = predict_labels_with_threshold(dev_texts, dev_probs, classes, threshold=tau)
        macro_p, macro_r, macro_f1, _ = precision_recall_fscore_support(
            dev_labels, preds, labels=list(ORDERED_LABELS), average="macro", zero_division=0
        )

        y_pred_bin = [0 if p == "skip" else 1 for p in preds]
        bin_p, bin_r, bin_f1, _ = precision_recall_fscore_support(
            y_true_bin, y_pred_bin, average="binary", zero_division=0
        )
        true_skips = sum(1 for y in dev_labels if y == "skip")
        intercepted_skips = sum(1 for y, p in zip(dev_labels, preds) if y == "skip" and p == "skip")
        interception_rate = intercepted_skips / max(1, true_skips)

        point = {
            "tau": tau,
            "macro_precision": round(float(macro_p), 4),
            "macro_recall": round(float(macro_r), 4),
            "macro_f1": round(float(macro_f1), 4),
            "binary_memory_precision": round(float(bin_p), 4),
            "binary_memory_recall": round(float(bin_r), 4),
            "binary_memory_f1": round(float(bin_f1), 4),
            "skip_interception_rate": round(float(interception_rate), 4),
        }
        curve.append(point)

        # 若 Macro-F1 并列，优先选取与后端默认阈值 0.45 更接近的稳健工作点
        if point["macro_f1"] > best_macro_f1 or (
            point["macro_f1"] == best_macro_f1 and abs(tau - 0.45) < abs(best_tau - 0.45)
        ):
            best_macro_f1 = point["macro_f1"]
            best_tau = tau

    return best_tau, curve


# ==============================================================================
# 第四阶段：测试集细粒度指标计算与线性权重可解释性导出 (Evaluation & Explainability)
# ==============================================================================


def compute_detailed_metrics(
    y_true: list[GateLabel],
    y_pred: list[GateLabel],
) -> dict[str, Any]:
    """计算三分类细粒度指标、二分类守门指标以及 3x3 混淆矩阵。"""
    acc = accuracy_score(y_true, y_pred)
    per_p, per_r, per_f1, per_sup = precision_recall_fscore_support(
        y_true, y_pred, labels=list(ORDERED_LABELS), average=None, zero_division=0
    )
    macro_p, macro_r, macro_f1, _ = precision_recall_fscore_support(
        y_true, y_pred, labels=list(ORDERED_LABELS), average="macro", zero_division=0
    )
    weighted_p, weighted_r, weighted_f1, _ = precision_recall_fscore_support(
        y_true, y_pred, labels=list(ORDERED_LABELS), average="weighted", zero_division=0
    )

    # 二分类视角：是否值得进入记忆提炼管线（memory_worthy = profile ∪ episodic vs skip）
    y_true_bin = [0 if y == "skip" else 1 for y in y_true]
    y_pred_bin = [0 if p == "skip" else 1 for p in y_pred]
    bin_p, bin_r, bin_f1, _ = precision_recall_fscore_support(
        y_true_bin, y_pred_bin, average="binary", zero_division=0
    )

    true_skip_total = sum(1 for y in y_true if y == "skip")
    true_skip_intercepted = sum(1 for y, p in zip(y_true, y_pred) if y == "skip" and p == "skip")

    cm = confusion_matrix(y_true, y_pred, labels=list(ORDERED_LABELS))
    per_class: dict[str, dict[str, float | int]] = {}
    for idx, cls_name in enumerate(ORDERED_LABELS):
        per_class[cls_name] = {
            "precision": round(float(per_p[idx]), 4),
            "recall": round(float(per_r[idx]), 4),
            "f1": round(float(per_f1[idx]), 4),
            "support": int(per_sup[idx]),
        }

    return {
        "accuracy": round(float(acc), 4),
        "macro_precision": round(float(macro_p), 4),
        "macro_recall": round(float(macro_r), 4),
        "macro_f1": round(float(macro_f1), 4),
        "weighted_f1": round(float(weighted_f1), 4),
        "binary_gate": {
            "memory_precision": round(float(bin_p), 4),
            "memory_recall": round(float(bin_r), 4),
            "memory_f1": round(float(bin_f1), 4),
            "invalid_chitchat_interception_rate": round(true_skip_intercepted / max(1, true_skip_total), 4),
        },
        "per_class": per_class,
        "confusion_matrix": {
            "labels": list(ORDERED_LABELS),
            "matrix": [[int(v) for v in row] for row in cm.tolist()],
        },
    }


def extract_top_discriminative_ngrams(
    pipeline: Pipeline,
    top_k: int = 15,
) -> dict[str, list[dict[str, float | str]]]:
    """
    从训练好的逻辑回归权重矩阵 `clf.coef_` (3 x V) 中导出每个类别权重最高的 Top-K 判别特征。

    答辩亮点：线性模型的每个维度权重直接对应该 N-Gram 对某类别对数几率（Log-Odds）的贡献，
    能够直观向评委展示模型究竟学到了哪些语言学规律（例如 `episodic` 自动学到“最近”“打算”“刚”，
    `profile` 自动学到“我喜欢”“我平时”“我是”，`skip` 自动学到句末疑问词“吗？”“呢？”与第二人称“你”）。
    """
    union: FeatureUnion = pipeline.named_steps["features"]
    clf: LogisticRegression = pipeline.named_steps["clf"]
    raw_names = union.get_feature_names_out()
    classes = [str(c) for c in clf.classes_]

    top_features_by_class: dict[str, list[dict[str, float | str]]] = {}
    for cls_idx, cls_name in enumerate(classes):
        weights = clf.coef_[cls_idx]
        sorted_indices = np.argsort(weights)[::-1]

        seen_surfaces: set[str] = set()
        picked: list[dict[str, float | str]] = []
        for feat_idx in sorted_indices:
            raw_feat = str(raw_names[feat_idx])
            source_group, _, token = raw_feat.partition("__")
            surface = token.strip().strip("，。、；：！!,. ")
            if not surface or surface in seen_surfaces:
                continue
            seen_surfaces.add(surface)
            picked.append(
                {
                    "ngram": surface,
                    "feature_group": source_group,
                    "weight": round(float(weights[feat_idx]), 4),
                }
            )
            if len(picked) >= top_k:
                break
        top_features_by_class[cls_name] = picked

    # 按固定类别顺序输出，便于阅读对比
    return {cls: top_features_by_class[cls] for cls in ORDERED_LABELS if cls in top_features_by_class}


def verify_backend_classifier_compatibility(joblib_path: Path, threshold: float) -> dict[str, Any]:
    """
    导入 `backend/ml/memory_gate.py` 中的生产类 `MemoryGateClassifier`，验证其零报错加载
    刚落盘的 `memory_gate.joblib` 并准确完成典型话轮三分类推理。
    """
    backend_dir = str(ROOT / "backend")
    if backend_dir not in sys.path:
        sys.path.insert(0, backend_dir)

    from ml.memory_gate import MemoryGateClassifier  # noqa: E402

    gate = MemoryGateClassifier(model_path=joblib_path, threshold=threshold)
    smoke_cases: list[tuple[str, set[str]]] = [
        ("哈哈哈好的谢谢，帮我写一段快速排序代码", {"skip"}),
        ("我是计算机专业学生，平时写Python后端偏爱用FastAPI", {"profile"}),
        ("下周五之前我要提交综合实习报告，这几天都在赶进度", {"episodic"}),
        ("我平时喝咖啡只喝无糖美式", {"profile"}),
        ("我室友平时每天早上六点起床背单词，帮他推荐一款闹钟吧", {"skip"}),
    ]

    results: list[dict[str, Any]] = []
    all_passed = True
    for utterance, expected_set in smoke_cases:
        decision = gate.predict(utterance)
        passed = decision.label in expected_set
        all_passed = all_passed and passed
        results.append(
            {
                "text": utterance,
                "predicted": decision.label,
                "expected_any_of": sorted(expected_set),
                "confidence": decision.confidence,
                "probs": decision.probs,
                "passed": passed,
            }
        )

    if not all_passed:
        raise RuntimeError(f"MemoryGateClassifier 生产兼容性校验存在未通过样例: {results}")

    return {
        "compatible": True,
        "loaded_from": str(joblib_path),
        "smoke_cases": results,
    }


def train_and_evaluate_lr(args: argparse.Namespace) -> dict[str, Any]:
    """执行 `--arch lr` 完整训练、开发集阈值寻优、测试集评测、特征导出与生产权重保存。"""
    splits = {
        "train": load_jsonl_split(args.data_dir / "train.jsonl"),
        "dev": load_jsonl_split(args.data_dir / "dev.jsonl"),
        "test": load_jsonl_split(args.data_dir / "test.jsonl"),
    }
    leakage_report = verify_split_isolation(splits)

    x_train = [s.text for s in splits["train"]]
    y_train = [s.label for s in splits["train"]]
    x_dev = [s.text for s in splits["dev"]]
    y_dev = [s.label for s in splits["dev"]]
    x_test = [s.text for s in splits["test"]]
    y_test = [s.label for s in splits["test"]]

    print("=" * 78)
    print("【MemoryGate-LR 训练流水线】多粒度 TF-IDF + 类别均衡逻辑回归")
    print("=" * 78)
    for split_name, rows in splits.items():
        dist = dict(sorted(Counter(r.label for r in rows).items()))
        print(f"  [{split_name:5s}] 样本数={len(rows):4d} | 类别分布={dist}")
    print(f"  [零泄漏校验] 跨集重叠数={sum(leakage_report.values())} (Session & Text 100% 隔离)")

    # 1. 在训练集 (3,840 条) 上拟合模型（绝不混入 dev/test，确保测试集评测真实无偏）
    t0 = time.perf_counter()
    pipeline = build_lr_pipeline(c_value=args.c_reg)
    pipeline.fit(x_train, y_train)
    train_seconds = time.perf_counter() - t0
    vocab_dim = int(len(pipeline.named_steps["features"].get_feature_names_out()))
    print(f"\n[阶段 1/4] 训练集拟合完成: 耗时 {train_seconds:.3f}s | 联合 TF-IDF 词表维度={vocab_dim:,}")

    # 2. 在开发集 (500 条) 上校准最优门控阈值 τ
    classes = [str(c) for c in pipeline.classes_]
    dev_probs = pipeline.predict_proba(x_dev)
    best_tau, threshold_curve = tune_threshold_on_dev(x_dev, y_dev, dev_probs, classes)
    dev_best_preds = predict_labels_with_threshold(x_dev, dev_probs, classes, threshold=best_tau)
    dev_metrics = compute_detailed_metrics(y_dev, dev_best_preds)
    print(
        f"[阶段 2/4] 开发集阈值校准完成: 最优阈值 τ*={best_tau:.2f} | "
        f"Dev Macro-F1={dev_metrics['macro_f1']:.4f} | "
        f"记忆召回率={dev_metrics['binary_gate']['memory_recall']:.4f}"
    )

    # 3. 在独立测试集 (500 条) 上评测性能（同时记录 τ* 与后端默认阈值 0.45 下的表现）
    t_infer0 = time.perf_counter()
    test_probs = pipeline.predict_proba(x_test)
    batch_infer_ms = (time.perf_counter() - t_infer0) * 1000.0

    test_preds_opt = predict_labels_with_threshold(x_test, test_probs, classes, threshold=best_tau)
    test_metrics_opt = compute_detailed_metrics(y_test, test_preds_opt)

    test_preds_default = predict_labels_with_threshold(x_test, test_probs, classes, threshold=0.45)
    test_metrics_default = compute_detailed_metrics(y_test, test_preds_default)

    print(f"\n[阶段 3/4] 独立测试集评测结果 (test.jsonl, N={len(x_test)}, τ*={best_tau:.2f}):")
    print(classification_report(y_test, test_preds_opt, labels=list(ORDERED_LABELS), digits=4, zero_division=0))

    cm = test_metrics_opt["confusion_matrix"]["matrix"]
    print("  混淆矩阵 (行=真实标签, 列=预测标签: skip / profile / episodic):")
    for lbl, row in zip(ORDERED_LABELS, cm):
        print(f"    {lbl:8s} -> {row}")

    # 4. 导出各分类权重最高的 Top-15 判别特征词
    top_ngrams = extract_top_discriminative_ngrams(pipeline, top_k=15)
    print("\n  各类别权重最高的 Top-15 判别 N-Gram 特征（线性可解释性展示）:")
    for cls_name in ORDERED_LABELS:
        formatted = ", ".join(f"{item['ngram']}({item['weight']:+.2f})" for item in top_ngrams[cls_name])
        print(f"    [{cls_name:8s}]: {formatted}")

    # 5. 保存生产权重 `memory_gate.joblib` 并执行后端加载校验
    args.out.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(pipeline, args.out, compress=3)
    size_kb = round(args.out.stat().st_size / 1024.0, 2)

    compat_report = verify_backend_classifier_compatibility(args.out, threshold=0.45)
    print(
        f"\n[阶段 4/4] 生产权重已落盘并通过 MemoryGateClassifier 兼容性校验!\n"
        f"  路径: {args.out} ({size_kb:.1f} KB)\n"
        f"  测试集 Macro-F1 (τ*={best_tau:.2f}): {test_metrics_opt['macro_f1']:.4f} | "
        f"测试集 Macro-F1 (默认 τ=0.45): {test_metrics_default['macro_f1']:.4f}"
    )

    summary_payload: dict[str, Any] = {
        "architecture": "MemoryGate-LR (Multi-Granularity TF-IDF + Balanced L2 LogisticRegression)",
        "train_samples": len(x_train),
        "dev_samples": len(x_dev),
        "test_samples": len(x_test),
        "leakage_verification": leakage_report,
        "hyperparameters": {
            "C": args.c_reg,
            "class_weight": "balanced",
            "char_ngram_range": [1, 4],
            "char_wb_ngram_range": [2, 4],
            "word_ngram_range": [1, 2],
            "vocabulary_size": vocab_dim,
        },
        "training_time_seconds": round(train_seconds, 4),
        "batch_500_infer_ms": round(batch_infer_ms, 3),
        "artifact_path": str(args.out),
        "artifact_size_kb": size_kb,
        "calibrated_threshold_tau": best_tau,
        "threshold_scan_curve": threshold_curve,
        "dev_metrics_at_best_tau": dev_metrics,
        "test_metrics_at_best_tau": test_metrics_opt,
        "test_metrics_at_default_045": test_metrics_default,
        "top_15_discriminative_ngrams": top_ngrams,
        "backend_compatibility": compat_report,
    }

    args.summary_out.parent.mkdir(parents=True, exist_ok=True)
    args.summary_out.write_text(json.dumps(summary_payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"  训练摘要已写入: {args.summary_out}")
    return summary_payload


# ==============================================================================
# 第五阶段：轻量预训练模型微调管线 (`hfl/rbt3` + PyTorch + HuggingFace Transformers)
# ==============================================================================


def check_rbt3_environment(base_model_dir: Path) -> tuple[bool, str]:
    """
    检查当前 Python 解释器是否具备 `torch` 与 `transformers`，并核验本地 `models/rbt3` 基模文件完整性。
    若当前轻量运行环境未安装 `transformers`，给出清晰完整的 GPU/PyTorch 环境运行指引。
    """
    missing_pkgs: list[str] = []
    for pkg in ("torch", "transformers"):
        try:
            __import__(pkg)
        except ImportError:
            missing_pkgs.append(pkg)

    required_files = ("config.json", "vocab.txt", "pytorch_model.bin")
    missing_files = [f for f in required_files if not (base_model_dir / f).exists()]
    if missing_files:
        return (
            False,
            f"本地 hfl/rbt3 基模目录缺少文件 {missing_files}: {base_model_dir}\n"
            f"请先运行: python ml_experiments/download_base_models.py",
        )

    if missing_pkgs:
        guide = (
            f"检测到本地基模 `hfl/rbt3` 已就绪 ({base_model_dir})，\n"
            f"但当前 Python 解释器 ({sys.executable}) 未安装深度学习依赖: {', '.join(missing_pkgs)}。\n\n"
            f"【在配备 PyTorch / GPU 的训练环境中运行 RBT3 微调的完整命令】\n"
            f"  1. 安装微调依赖:\n"
            f"     pip install torch transformers\n"
            f"  2. 启动 4-Epoch 本地微调（自动加载离线基模，无需联网）:\n"
            f'     python ml_experiments/train_memory_gate.py --arch rbt3 --base-model "{base_model_dir}" '
            f"--epochs 4 --batch-size 32 --lr 3e-5\n"
            f"  3. 当前环境可直接运行默认统计小模型（毫秒级推理，已用于线上后端）:\n"
            f"     python ml_experiments/train_memory_gate.py --arch lr"
        )
        return False, guide

    return True, "PyTorch + HuggingFace Transformers 环境及本地 hfl/rbt3 基模校验通过。"


def format_rbt3_input(sample: GateSample, use_context: bool = True) -> str:
    """
    构造输入给 `hfl/rbt3` 双向编码器的序列文本。
    与统计词袋模型不同，Transformer 的多头自注意力机制能利用上一句对话上下文消解省略主语
    （例如上文问“你周末一般干嘛？”，当前答“去舞蹈房练芭蕾”）。
    """
    if use_context and sample.context:
        return f"上文：{sample.context} [SEP] 用户：{sample.text}"
    return sample.text


def train_and_evaluate_rbt3(args: argparse.Namespace) -> dict[str, Any] | None:
    """
    基于本地 `hfl/rbt3`（3 层中文 RoBERTa-wwm-ext，38.48M 参数）的三分类端到端微调实现。

    【核心训练细节（答辩重点讲解）】
      1. 离线安全加载：`AutoTokenizer` 与 `AutoModelForSequenceClassification` 均开启
         `local_files_only=True`，直接加载 `models/rbt3` 经 SHA-256 校验过的本地权重；
      2. 类别不平衡补偿：按 `train.jsonl` 中各类别样本数的倒数计算归一化权重张量，传入
         `torch.nn.CrossEntropyLoss(weight=class_weights)`；
      3. 分层权重衰减（Decoupled Weight Decay）：对 `bias` 和 `LayerNorm.weight` 免除 L2 衰减，
         其余 Transformer 参数施加 `weight_decay=0.01`；
      4. 线性预热与余弦/线性衰减调度：前 10% 步数线性 Warmup 至 `3e-5`，随后平滑衰减至 0，
         配合梯度范数裁剪（`max_norm=1.0`）避免微调初期分类头随机梯度冲击预训练底层参数；
      5. 早停式最优检查点保存：每个 Epoch 结束后在 `dev.jsonl` 上评估 Macro-F1，仅保留开发集最优权重，
         最后在 `dev.jsonl` 上校准门控阈值 τ 并在 `test.jsonl` 上汇报最终泛化指标。
    """
    ok, message = check_rbt3_environment(args.base_model)
    if not ok:
        print("=" * 78)
        print("【MemoryGate-RBT3 预训练微调环境提示】")
        print("=" * 78)
        print(message)
        return None

    import torch
    from torch import nn
    from torch.utils.data import DataLoader, Dataset
    from transformers import (  # type: ignore[import-not-found]
        AutoModelForSequenceClassification,
        AutoTokenizer,
        get_linear_schedule_with_warmup,
    )

    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    splits = {
        "train": load_jsonl_split(args.data_dir / "train.jsonl"),
        "dev": load_jsonl_split(args.data_dir / "dev.jsonl"),
        "test": load_jsonl_split(args.data_dir / "test.jsonl"),
    }
    verify_split_isolation(splits)

    print("=" * 78)
    print(f"【MemoryGate-RBT3 微调流水线】设备={device} | 基模={args.base_model}")
    print("=" * 78)

    tokenizer = AutoTokenizer.from_pretrained(str(args.base_model), local_files_only=True)
    model = AutoModelForSequenceClassification.from_pretrained(
        str(args.base_model),
        num_labels=len(ORDERED_LABELS),
        id2label=ID_TO_LABEL,
        label2id=LABEL_TO_ID,
        local_files_only=True,
    ).to(device)

    class MemoryGateTorchDataset(Dataset):
        """将 GateSample 列表封装为标准 PyTorch Dataset，按需拼接对话上下文。"""

        def __init__(self, rows: list[GateSample], use_context: bool = True):
            self.rows = rows
            self.use_context = use_context

        def __len__(self) -> int:
            return len(self.rows)

        def __getitem__(self, index: int) -> dict[str, Any]:
            item = self.rows[index]
            return {
                "formatted_text": format_rbt3_input(item, use_context=self.use_context),
                "raw_text": item.text,
                "label_id": LABEL_TO_ID[item.label],
            }

    def collate_batch(batch: list[dict[str, Any]]) -> dict[str, Any]:
        """Mini-batch 动态 Padding：仅填充至当前 Batch 最长序列（上限 max_length=128），大幅减少无效算力。"""
        encoded = tokenizer(
            [b["formatted_text"] for b in batch],
            padding=True,
            truncation=True,
            max_length=args.max_length,
            return_tensors="pt",
        )
        encoded["labels"] = torch.tensor([b["label_id"] for b in batch], dtype=torch.long)
        encoded["raw_texts"] = [b["raw_text"] for b in batch]
        return encoded

    train_loader = DataLoader(
        MemoryGateTorchDataset(splits["train"], use_context=args.use_context),
        batch_size=args.batch_size,
        shuffle=True,
        collate_fn=collate_batch,
    )
    dev_loader = DataLoader(
        MemoryGateTorchDataset(splits["dev"], use_context=args.use_context),
        batch_size=args.batch_size * 2,
        shuffle=False,
        collate_fn=collate_batch,
    )
    test_loader = DataLoader(
        MemoryGateTorchDataset(splits["test"], use_context=args.use_context),
        batch_size=args.batch_size * 2,
        shuffle=False,
        collate_fn=collate_batch,
    )

    # 按训练集类别频次反比构造加权交叉熵损失
    label_counts = Counter(s.label for s in splits["train"])
    total_train = len(splits["train"])
    weights = [total_train / (len(ORDERED_LABELS) * label_counts[lbl]) for lbl in ORDERED_LABELS]
    criterion = nn.CrossEntropyLoss(weight=torch.tensor(weights, dtype=torch.float32, device=device))

    # 区分需要权重衰减的矩阵权重与免衰减的偏置/LayerNorm参数
    no_decay = ("bias", "LayerNorm.weight", "LayerNorm.bias")
    optimizer_grouped_parameters = [
        {
            "params": [p for n, p in model.named_parameters() if not any(nd in n for nd in no_decay)],
            "weight_decay": args.weight_decay,
        },
        {
            "params": [p for n, p in model.named_parameters() if any(nd in n for nd in no_decay)],
            "weight_decay": 0.0,
        },
    ]
    optimizer = torch.optim.AdamW(optimizer_grouped_parameters, lr=args.lr)
    total_steps = len(train_loader) * args.epochs
    warmup_steps = int(total_steps * args.warmup_ratio)
    scheduler = get_linear_schedule_with_warmup(
        optimizer, num_warmup_steps=warmup_steps, num_training_steps=total_steps
    )

    @torch.no_grad()
    def infer_probabilities(loader: DataLoader) -> tuple[list[str], np.ndarray]:
        """在验证集/测试集上前向推理，返回原始文本列表与 Softmax 概率矩阵 (N x 3)。"""
        model.eval()
        all_texts: list[str] = []
        prob_chunks: list[np.ndarray] = []
        for batch in loader:
            all_texts.extend(batch["raw_texts"])
            model_inputs = {
                k: v.to(device)
                for k, v in batch.items()
                if k in ("input_ids", "attention_mask", "token_type_ids")
            }
            logits = model(**model_inputs).logits
            probs = torch.softmax(logits, dim=-1).cpu().numpy()
            prob_chunks.append(probs)
        return all_texts, np.vstack(prob_chunks)

    best_dev_f1 = -1.0
    args.rbt3_out_dir.mkdir(parents=True, exist_ok=True)
    y_dev_true = [s.label for s in splits["dev"]]
    y_test_true = [s.label for s in splits["test"]]

    for epoch in range(1, args.epochs + 1):
        model.train()
        running_loss = 0.0
        t_ep = time.perf_counter()

        for batch in train_loader:
            optimizer.zero_grad()
            labels = batch["labels"].to(device)
            model_inputs = {
                k: v.to(device)
                for k, v in batch.items()
                if k in ("input_ids", "attention_mask", "token_type_ids")
            }
            logits = model(**model_inputs).logits
            loss = criterion(logits, labels)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()
            scheduler.step()
            running_loss += float(loss.item())

        dev_texts, dev_probs = infer_probabilities(dev_loader)
        dev_preds = predict_labels_with_threshold(
            dev_texts, dev_probs, list(ORDERED_LABELS), threshold=0.45
        )
        dev_metrics = compute_detailed_metrics(y_dev_true, dev_preds)
        ep_sec = time.perf_counter() - t_ep
        avg_loss = running_loss / max(1, len(train_loader))

        print(
            f"  [Epoch {epoch}/{args.epochs}] train_loss={avg_loss:.4f} | "
            f"dev_macro_f1={dev_metrics['macro_f1']:.4f} | elapsed={ep_sec:.1f}s"
        )
        if dev_metrics["macro_f1"] > best_dev_f1:
            best_dev_f1 = dev_metrics["macro_f1"]
            model.save_pretrained(str(args.rbt3_out_dir))
            tokenizer.save_pretrained(str(args.rbt3_out_dir))

    # 重新加载开发集最优 Checkpoint 完成阈值校准与独立测试集评测
    model = AutoModelForSequenceClassification.from_pretrained(
        str(args.rbt3_out_dir), local_files_only=True
    ).to(device)
    dev_texts, dev_probs = infer_probabilities(dev_loader)
    best_tau, _ = tune_threshold_on_dev(dev_texts, y_dev_true, dev_probs, list(ORDERED_LABELS))

    test_texts, test_probs = infer_probabilities(test_loader)
    test_preds = predict_labels_with_threshold(
        test_texts, test_probs, list(ORDERED_LABELS), threshold=best_tau
    )
    test_metrics = compute_detailed_metrics(y_test_true, test_preds)

    print(f"\n[MemoryGate-RBT3 独立测试集评测结果] (最优 τ*={best_tau:.2f}):")
    print(classification_report(y_test_true, test_preds, labels=list(ORDERED_LABELS), digits=4, zero_division=0))

    rbt3_report = {
        "architecture": "MemoryGate-RBT3 (Fine-tuned hfl/rbt3 3-layer Chinese RoBERTa)",
        "base_model": str(args.base_model),
        "checkpoint_dir": str(args.rbt3_out_dir),
        "epochs": args.epochs,
        "batch_size": args.batch_size,
        "learning_rate": args.lr,
        "calibrated_threshold_tau": best_tau,
        "test_metrics": test_metrics,
    }
    meta_path = args.rbt3_out_dir / "rbt3_eval_metrics.json"
    meta_path.write_text(json.dumps(rbt3_report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"  RBT3 最优权重与评测报告已保存至: {args.rbt3_out_dir}")
    return rbt3_report


# ==============================================================================
# 第六阶段：命令行参数解析与统一入口 (CLI Entrypoint)
# ==============================================================================


def resolve_default_joblib_out() -> Path:
    """优先将训练好的 `memory_gate.joblib` 保存至主仓库 `e:\\AgentProject\\MemoryChat\\backend\\data\\`。"""
    if CANONICAL_HOST_ROOT.exists():
        return CANONICAL_HOST_ROOT / "backend" / "data" / "memory_gate.joblib"
    return ROOT / "backend" / "data" / "memory_gate.joblib"


def resolve_default_rbt3_dir() -> Path:
    """优先定位主仓库已下载校验的 `e:\\AgentProject\\MemoryChat\\models\\rbt3` 本地基模目录。"""
    host_rbt3 = CANONICAL_HOST_ROOT / "models" / "rbt3"
    if host_rbt3.exists():
        return host_rbt3
    return ROOT / "models" / "rbt3"


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="训练并评测 MemoryChat 自训门控三分类小模型 (MemoryGate-LR / MemoryGate-RBT3)"
    )
    parser.add_argument(
        "--arch",
        choices=("lr", "rbt3"),
        default="lr",
        help="选择小模型架构：lr=多粒度TF-IDF+逻辑回归（默认极速训练），rbt3=本地hfl/rbt3预训练微调",
    )
    parser.add_argument(
        "--data-dir",
        type=Path,
        default=Path(__file__).resolve().parent / "data",
        help="包含 train.jsonl / dev.jsonl / test.jsonl 的数据集目录",
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=resolve_default_joblib_out(),
        help="MemoryGate-LR 导出的 .joblib 权重路径（供后端 MemoryGateClassifier 直接加载）",
    )
    parser.add_argument(
        "--summary-out",
        type=Path,
        default=Path(__file__).resolve().parent / "reports" / "lr_training_summary.json",
        help="LR 训练过程、阈值扫描曲线与 Top-15 特征摘要输出路径",
    )
    parser.add_argument(
        "--c-reg",
        type=float,
        default=2.5,
        help="LogisticRegression 正则化强度倒数 C（默认 2.5）",
    )

    # RBT3 深度学习微调专属参数
    parser.add_argument(
        "--base-model",
        type=Path,
        default=resolve_default_rbt3_dir(),
        help="本地 hfl/rbt3 预训练基模目录路径",
    )
    parser.add_argument(
        "--rbt3-out-dir",
        type=Path,
        default=Path(__file__).resolve().parent / "checkpoints" / "memory_gate_rbt3",
        help="RBT3 微调最优 Checkpoint 保存目录",
    )
    parser.add_argument("--epochs", type=int, default=4, help="RBT3 微调轮数（默认 4）")
    parser.add_argument("--batch-size", type=int, default=32, help="RBT3 训练批大小（默认 32）")
    parser.add_argument("--lr", type=float, default=3e-5, help="RBT3 AdamW 峰值学习率（默认 3e-5）")
    parser.add_argument("--max-length", type=int, default=128, help="RBT3 最大序列截断长度（默认 128）")
    parser.add_argument("--weight-decay", type=float, default=0.01, help="RBT3 权重衰减系数（默认 0.01）")
    parser.add_argument("--warmup-ratio", type=float, default=0.10, help="线性学习率预热比例（默认 0.10）")
    parser.add_argument(
        "--use-context",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="RBT3 微调时是否拼接上一轮对话上下文（默认开启）",
    )
    parser.add_argument("--seed", type=int, default=42, help="随机种子（默认 42）")
    return parser


def main() -> None:
    parser = build_arg_parser()
    args = parser.parse_args()
    if args.arch == "lr":
        train_and_evaluate_lr(args)
    else:
        train_and_evaluate_rbt3(args)


if __name__ == "__main__":
    main()
