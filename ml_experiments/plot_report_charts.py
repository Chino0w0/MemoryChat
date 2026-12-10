"""Render the Phase 4 gate, retrieval, and synergy charts from local reports."""
from __future__ import annotations

import json
from pathlib import Path
import struct
from typing import Any
import zlib

HERE = Path(__file__).resolve().parent
REPORT_DIR = HERE / "reports"
CHART_DIR = REPORT_DIR / "charts"
LR_PATH = REPORT_DIR / "lr_training_summary.json"
RBT3_PATH = REPORT_DIR / "rbt3_training_summary.json"
SPACE_PATH = REPORT_DIR / "space_synergy_regression.json"

CHART_NAMES = (
    "01_gate_confusion_matrix.png",
    "02_gate_threshold_curve.png",
    "03_retrieval_comparison.png",
    "04_synergy_cost_and_accuracy.png",
)
FONT_FAMILIES = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]


def load_json(path: Path) -> dict[str, Any]:
    if not path.is_file():
        return {}
    with path.open("r", encoding="utf-8") as stream:
        value = json.load(stream)
    return value if isinstance(value, dict) else {}


def find_curve(summary: dict[str, Any]) -> list[dict[str, Any]]:
    preferred = ("threshold_scan_curve", "threshold_curve", "thresholds", "threshold_scan")
    for key in preferred:
        value = summary.get(key)
        if isinstance(value, list) and value and isinstance(value[0], dict):
            return [row for row in value if "tau" in row]
    for value in summary.values():
        if isinstance(value, dict):
            found = find_curve(value)
            if found:
                return found
        elif isinstance(value, list) and value and isinstance(value[0], dict) and "tau" in value[0]:
            return value
    return []


def curve_xy(curve: list[dict[str, Any]], key: str) -> tuple[list[float], list[float]]:
    aliases = {
        "memory_recall": ("memory_recall", "binary_memory_recall"),
        "chitchat_interception_rate": ("chitchat_interception_rate", "skip_interception_rate"),
    }
    candidates = aliases.get(key, (key,))
    rows = []
    for row in curve:
        if "tau" not in row:
            continue
        value = next((row[name] for name in candidates if row.get(name) is not None), 0.0)
        rows.append((float(row["tau"]), float(value)))
    rows.sort()
    return [row[0] for row in rows], [row[1] for row in rows]


def extract_confusion(summary: dict[str, Any]) -> tuple[list[str], list[list[int]]]:
    for section in ("test_metrics_at_best_tau", "dev_metrics_at_best_tau", "metrics"):
        metrics = summary.get(section)
        if isinstance(metrics, dict) and isinstance(metrics.get("confusion_matrix"), dict):
            matrix = metrics["confusion_matrix"].get("matrix")
            labels = metrics["confusion_matrix"].get("labels")
            if isinstance(matrix, list) and isinstance(labels, list):
                return [str(label) for label in labels], [[int(value) for value in row] for row in matrix]
    return [], []


def pct(value: Any) -> float | None:
    if value is None:
        return None
    try:
        return max(0.0, min(1.0, float(value)))
    except (TypeError, ValueError):
        return None


def plain_png(path: Path, variant: int) -> None:
    width, height = 1800, 1000
    rows = []
    palette = [(31, 95, 139), (42, 157, 143), (231, 111, 81), (244, 162, 97)]
    for y in range(height):
        row = bytearray([0])
        for x in range(width):
            base = 245 - int(18 * y / height)
            if 170 <= x < width - 170 and 160 <= y < height - 170:
                band = ((x // 90) + variant) % len(palette)
                active = (y - 160) < int((height - 330) * ((band + 1) / len(palette)))
                if active:
                    r, g, b = palette[band]
                else:
                    r = g = b = base
            else:
                r = g = b = base
            row.extend((r, g, b))
        rows.append(bytes(row))
    raw = b"".join(rows)

    def chunk(kind: bytes, data: bytes) -> bytes:
        return struct.pack(">I", len(data)) + kind + data + struct.pack(">I", zlib.crc32(kind + data) & 0xFFFFFFFF)

    payload = (b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", struct.pack(">IIBBBBB", width, height, 8, 2, 0, 0, 0))
               + chunk(b"IDAT", zlib.compress(raw, 9)) + chunk(b"IEND", b""))
    path.write_bytes(payload)


def render_with_pil(lr: dict[str, Any], rbt3: dict[str, Any], space: dict[str, Any]) -> None:
    from PIL import Image, ImageDraw, ImageFont

    def font(size: int):
        for candidate in (Path(r"C:\Windows\Fonts\msyh.ttc"), Path(r"C:\Windows\Fonts\simhei.ttf")):
            if candidate.is_file():
                return ImageFont.truetype(str(candidate), size)
        return ImageFont.load_default()

    def canvas(title: str, subtitle: str = ""):
        image = Image.new("RGB", (2400, 1450), "#fbfaf7")
        draw = ImageDraw.Draw(image)
        draw.text((130, 70), title, fill="#18343d", font=font(62))
        if subtitle:
            draw.text((135, 155), subtitle, fill="#5b6b70", font=font(30))
        return image, draw

    def footer(draw, text: str):
        draw.text((135, 1370), text, fill="#6f7d80", font=font(26))

    labels, matrix = extract_confusion(lr)
    if not matrix:
        space_gate = space.get("offline_measured", {}).get("gate_benchmark", {})
        matrix = space_gate.get("confusion_matrix") or []
        labels = space_gate.get("labels") or ["skip", "profile", "episodic"]
    image, draw = canvas("01 门控三分类混淆矩阵", "MemoryGate-LR · 测试集离线结果")
    left, top, cell = 420, 290, 420
    maximum = max((max(row) for row in matrix), default=1) or 1
    for i, row in enumerate(matrix):
        for j, value in enumerate(row):
            intensity = int(245 - 120 * value / maximum)
            color = (intensity, min(245, intensity + 10), min(248, intensity + 20))
            x0, y0 = left + j * cell, top + i * cell
            draw.rectangle((x0, y0, x0 + cell, y0 + cell), fill=color, outline="#ffffff", width=5)
            draw.text((x0 + 160, y0 + 150), str(value), fill="#17343d", font=font(56))
    for j, label in enumerate(labels):
        draw.text((left + j * cell + 130, top - 70), label, fill="#17343d", font=font(32))
    for i, label in enumerate(labels):
        draw.text((left - 230, top + i * cell + 155), label, fill="#17343d", font=font(32))
    footer(draw, "横轴：预测标签　纵轴：真实标签")
    image.save(CHART_DIR / CHART_NAMES[0], "PNG", optimize=True)

    curve = find_curve(lr)
    image, draw = canvas("02 门控阈值扫描", "Macro-F1 / 记忆召回 / 闲聊拦截 · LR" + (" + RBT3" if find_curve(rbt3) else "；RBT3 摘要未生成，预留双图位置"))
    x0, y0, width, height = 240, 310, 1900, 880
    draw.rectangle((x0, y0, x0 + width, y0 + height), outline="#b9c4c7", width=3)
    colors = {"macro_f1": "#1f5f8b", "memory_recall": "#2a9d8f", "chitchat_interception_rate": "#e76f51"}
    for key, color in colors.items():
        xs, ys = curve_xy(curve, key)
        if not xs:
            continue
        points = [(x0 + int((x - min(xs)) / max(1e-9, max(xs) - min(xs)) * width),
                   y0 + height - int(y * height)) for x, y in zip(xs, ys, strict=True)]
        if len(points) > 1:
            draw.line(points, fill=color, width=8)
        for point in points:
            draw.ellipse((point[0] - 8, point[1] - 8, point[0] + 8, point[1] + 8), fill=color)
    footer(draw, "纵轴为 0–1 指标；RBT3 曲线在 ml_experiments/reports/rbt3_training_summary.json 出现后自动启用")
    image.save(CHART_DIR / CHART_NAMES[1], "PNG", optimize=True)

    modes = space.get("offline_measured", {}).get("retrieval_diagnostics", {}).get("modes", {})
    names = ["hash_512", "local_bge_semantic", "hybrid_bge_fts5"]
    image, draw = canvas("03 检索方案对比", "Hash-512 / 本地 BGE / Hybrid BGE+FTS5 · 召回命中率")
    base_y = 1250
    for index, name in enumerate(names):
        mode = modes.get(name, {})
        value = pct(mode.get("recall_hit_rate")) or 0.0
        bar_h = int(value * 820)
        left = 350 + index * 650
        draw.rectangle((left, base_y - bar_h, left + 360, base_y), fill=["#1f5f8b", "#2a9d8f", "#e76f51"][index])
        draw.text((left + 75, base_y - bar_h - 70), f"{value:.0%}", fill="#17343d", font=font(42))
        draw.text((left, base_y + 30), name.replace("_", " "), fill="#17343d", font=font(30))
    footer(draw, "延迟信息见 Matplotlib 版本；此回退图保证 PNG 真实可读")
    image.save(CHART_DIR / CHART_NAMES[2], "PNG", optimize=True)

    image, draw = canvas("04 三组协同方案对比", "召回命中率 / 跨空间零串扰率 / 记忆整理 LLM 调用节省率")
    schemes = space.get("offline_measured", {}).get("scheme_comparison", [])
    for index, scheme in enumerate(schemes[:3]):
        left = 250 + index * 720
        values = [pct(scheme.get("recall_hit_rate")) or 0.0,
                  pct(scheme.get("cross_space_zero_crosstalk_rate")) or 0.0,
                  pct(scheme.get("memory_organizer_call_saving_rate")) or 0.0]
        for j, value in enumerate(values):
            bar_h = int(value * 720)
            bx = left + j * 130
            draw.rectangle((bx, 1160 - bar_h, bx + 90, 1160), fill=["#1f5f8b", "#2a9d8f", "#e76f51"][j])
            draw.text((bx, 1100 - bar_h), f"{value:.0%}", fill="#17343d", font=font(24))
        draw.text((left, 1190), scheme.get("display_name", scheme.get("name", "")), fill="#17343d", font=font(28))
    footer(draw, "离线实测 40 用例；云端回答准确率、Token 与账单未测")
    image.save(CHART_DIR / CHART_NAMES[3], "PNG", optimize=True)

def render_with_matplotlib(lr: dict[str, Any], rbt3: dict[str, Any], space: dict[str, Any]) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib import font_manager

    available = {font.name for font in font_manager.fontManager.ttflist}
    selected = [name for name in FONT_FAMILIES if name in available] or FONT_FAMILIES
    plt.rcParams["font.sans-serif"] = selected
    plt.rcParams["font.family"] = "sans-serif"
    plt.rcParams["axes.unicode_minus"] = False
    plt.rcParams["figure.facecolor"] = "#fbfaf7"
    plt.rcParams["axes.facecolor"] = "#fbfaf7"
    plt.rcParams["savefig.facecolor"] = "#fbfaf7"

    labels, matrix = extract_confusion(lr)
    if not matrix:
        gate = space.get("offline_measured", {}).get("gate_benchmark", {})
        matrix = gate.get("confusion_matrix") or []
        labels = gate.get("labels") or ["skip", "profile", "episodic"]
    if not matrix:
        matrix = [[0, 0, 0], [0, 0, 0], [0, 0, 0]]
        labels = ["skip", "profile", "episodic"]
    display_labels = {"skip": "跳过", "profile": "长期画像", "episodic": "经历"}
    short_labels = [display_labels.get(label, label) for label in labels]
    fig, ax = plt.subplots(figsize=(9.6, 7.4))
    image = ax.imshow(matrix, cmap="YlGnBu", aspect="auto")
    ax.set_xticks(range(len(labels)), short_labels, fontsize=12)
    ax.set_yticks(range(len(labels)), short_labels, fontsize=12)
    ax.set_xlabel("预测标签", fontsize=13, labelpad=10)
    ax.set_ylabel("真实标签", fontsize=13, labelpad=10)
    ax.set_title("MemoryGate-LR 三分类混淆矩阵", fontsize=19, pad=18, weight="bold")
    row_totals = [sum(row) for row in matrix]
    maximum = max(max(row) for row in matrix) if matrix else 1
    for i, row in enumerate(matrix):
        for j, value in enumerate(row):
            ratio_value = value / row_totals[i] if row_totals[i] else 0.0
            color = "white" if value > maximum * 0.55 else "#16333c"
            ax.text(j, i, f"{value}\n{ratio_value:.1%}", ha="center", va="center",
                    color=color, fontsize=13, weight="bold")
    fig.colorbar(image, ax=ax, fraction=0.046, pad=0.04, label="样本数")
    fig.text(0.5, 0.015, f"数据源：lr_training_summary.json · 样本数 {sum(row_totals)}",
             ha="center", fontsize=10, color="#5d6c70")
    fig.tight_layout(rect=(0, 0.04, 1, 1))
    fig.savefig(CHART_DIR / CHART_NAMES[0], dpi=300, bbox_inches="tight")
    plt.close(fig)

    lr_curve = find_curve(lr)
    rbt_curve = find_curve(rbt3)
    rbt3_models = rbt3.get("models", {}) if isinstance(rbt3.get("models"), dict) else {}
    rbt3_model = rbt3_models.get("fine_tuned_rbt3", {}) if isinstance(rbt3_models, dict) else {}
    rbt_full = rbt3_model.get("full_test", {}) if isinstance(rbt3_model, dict) else {}
    rbt_metrics = {
        "macro_f1": rbt_full.get("macro_f1"),
        "memory_recall": (rbt_full.get("binary_gate") or {}).get("memory_recall"),
        "chitchat_interception_rate": (rbt_full.get("binary_gate") or {}).get("invalid_chitchat_interception_rate"),
    }
    rbt_has_point = any(value is not None for value in rbt_metrics.values())
    if rbt_curve or rbt_has_point:
        fig, axes = plt.subplots(1, 2, figsize=(15.5, 7.2), sharey=True)
    else:
        fig, axis = plt.subplots(figsize=(11.4, 7.0))
        axes = [axis]
    metric_keys = (
        ("macro_f1", "Macro-F1"),
        ("memory_recall", "记忆召回"),
        ("chitchat_interception_rate", "闲聊拦截"),
    )
    colors = ["#1f5f8b", "#2a9d8f", "#e76f51"]
    for (key, label), color in zip(metric_keys, colors):
        xs, ys = curve_xy(lr_curve, key)
        if xs:
            axes[0].plot(xs, ys, marker="o", linewidth=2.4, markersize=5.5, label=label, color=color)
    axes[0].set_title("MemoryGate-LR 阈值扫描", fontsize=17, weight="bold", pad=12)
    axes[0].set_xlabel("阈值 τ", fontsize=12)
    axes[0].set_ylim(0.70, 1.03)
    axes[0].grid(True, linestyle="--", alpha=0.28)
    axes[0].legend(loc="lower left", frameon=False, fontsize=10)
    lr_tau = lr.get("calibrated_threshold_tau")
    if lr_tau is not None:
        axes[0].axvline(float(lr_tau), color="#7c4f21", linestyle=":", linewidth=1.8, alpha=0.85)
        axes[0].text(
            float(lr_tau) + 0.008,
            0.73,
            f"选定 τ={float(lr_tau):.2f}",
            ha="left",
            va="bottom",
            fontsize=9.5,
            weight="bold",
            color="#7c4f21",
            bbox={"facecolor": "#fff8ed", "edgecolor": "#d8c4a8", "alpha": 0.92, "boxstyle": "round,pad=0.25"},
        )
    if len(axes) > 1 and rbt_curve:
        for (key, label), color in zip(metric_keys, colors):
            xs, ys = curve_xy(rbt_curve, key)
            if xs:
                axes[1].plot(xs, ys, marker="o", linewidth=2.4, markersize=5.5, label=label, color=color)
        axes[1].set_title("Fine-tuned RBT3 阈值扫描", fontsize=17, weight="bold", pad=12)
        axes[1].set_xlabel("阈值 τ", fontsize=12)
        axes[1].grid(True, linestyle="--", alpha=0.28)
        axes[1].legend(loc="lower left", frameon=False, fontsize=10)
        rbt_tau = (rbt3.get("evaluation_protocol") or {}).get("rbt3_threshold")
        if rbt_tau is not None:
            axes[1].axvline(float(rbt_tau), color="#7c4f21", linestyle=":", linewidth=1.8, alpha=0.85)
            axes[1].text(
                float(rbt_tau) - 0.008,
                0.73,
                f"选定 τ={float(rbt_tau):.2f}",
                ha="right",
                va="bottom",
                fontsize=9.5,
                weight="bold",
                color="#7c4f21",
                bbox={"facecolor": "#fff8ed", "edgecolor": "#d8c4a8", "alpha": 0.92, "boxstyle": "round,pad=0.25"},
            )
    elif len(axes) > 1 and rbt_has_point:
        point_values = [pct(rbt_metrics.get(key)) or 0.0 for key, _ in metric_keys]
        bars = axes[1].bar(["Macro-F1", "记忆召回", "闲聊拦截"], point_values, color=colors, alpha=0.92)
        rbt_tau = (rbt3.get("evaluation_protocol") or {}).get("rbt3_threshold")
        title = f"Fine-tuned RBT3 单点实测（τ={float(rbt_tau):.2f}）" if rbt_tau is not None else "Fine-tuned RBT3 单点实测"
        axes[1].set_title(title, fontsize=17, weight="bold", pad=12)
        axes[1].set_ylim(0.0, 1.02)
        axes[1].grid(axis="y", linestyle="--", alpha=0.28)
        for bar, value in zip(bars, point_values, strict=True):
            axes[1].text(bar.get_x() + bar.get_width() / 2, value + 0.02, f"{value:.1%}",
                         ha="center", va="bottom", fontsize=10, weight="bold")
        axes[1].text(0.02, 0.02,
                     "RBT3 摘要包含单次测试指标，未包含 τ 扫描点；\n右图为真实运行点，不伪造插值曲线。",
                     transform=axes[1].transAxes, fontsize=9.5, color="#6c5a47",
                     bbox={"facecolor": "#fff8ed", "edgecolor": "#d8c4a8", "boxstyle": "round,pad=0.4"})
    else:
        axes[0].text(0.02, 0.02,
                     "RBT3 摘要未提供：当前仅展示 LR；\n生成 rbt3_training_summary.json 后自动切换为双图。",
                     transform=axes[0].transAxes, fontsize=10, color="#6c5a47",
                     bbox={"facecolor": "#fff8ed", "edgecolor": "#d8c4a8", "boxstyle": "round,pad=0.4"})
    axes[0].set_ylabel("指标值", fontsize=12)
    fig.suptitle("门控阈值 τ 对分类、召回与省流的影响", fontsize=20, weight="bold", y=0.98)
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    fig.savefig(CHART_DIR / CHART_NAMES[1], dpi=300, bbox_inches="tight")
    plt.close(fig)

    modes = space.get("offline_measured", {}).get("retrieval_diagnostics", {}).get("modes", {})
    keys = ["hash_512", "local_bge_semantic", "hybrid_bge_fts5"]
    names = ["Hash-512", "本地 BGE", "Hybrid BGE+FTS5"]
    recalls = [pct(modes.get(key, {}).get("recall_hit_rate")) or 0.0 for key in keys]
    latencies = [float(modes.get(key, {}).get("retrieval_latency_ms", {}).get("p50_ms") or 0.0) for key in keys]
    fig, ax = plt.subplots(figsize=(11.2, 7.2))
    x = list(range(len(keys)))
    bars = ax.bar(x, recalls, width=0.56, color=["#1f5f8b", "#2a9d8f", "#e76f51"], alpha=0.92)
    ax.set_xticks(x, names, fontsize=12)
    ax.set_ylim(0.0, 1.08)
    ax.set_ylabel("召回命中率", fontsize=13)
    ax.set_title("Hash-512 vs 本地 BGE vs Hybrid BGE+FTS5", fontsize=19, weight="bold", pad=16)
    ax.grid(axis="y", linestyle="--", alpha=0.25)
    for bar, value in zip(bars, recalls, strict=True):
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.025, f"{value:.0%}",
                ha="center", va="bottom", fontsize=12, weight="bold", color="#17343d")
    ax2 = ax.twinx()
    line = ax2.plot(x, latencies, color="#b45f2a", marker="D", markersize=8, linewidth=2.4, label="P50 延迟（右轴）")
    ax2.set_ylim(0.0, max(latencies + [1.0]) * 1.32)
    ax2.set_ylabel("P50 延迟（毫秒）", fontsize=12, color="#8a4921")
    ax2.tick_params(axis="y", colors="#8a4921")
    for xi, value in zip(x, latencies, strict=True):
        y_offset = max(latencies + [1.0]) * 0.055
        ax2.text(
            xi,
            value + y_offset,
            f"{value:.2f} ms",
            fontsize=10,
            weight="bold",
            color="#8a4921",
            ha="center",
            va="bottom",
            bbox={"facecolor": "#fffdf8", "edgecolor": "#d8c4a8", "alpha": 0.94, "boxstyle": "round,pad=0.22"},
        )
    ax2.legend(handles=line, loc="upper left", frameon=True, facecolor="#fffdf8", edgecolor="#d8c4a8", fontsize=10)
    fig.text(0.5, 0.015, "离线实测：40 组空间回归用例，Top-5", ha="center", fontsize=10, color="#5d6c70")
    fig.tight_layout(rect=(0, 0.04, 1, 1))
    fig.savefig(CHART_DIR / CHART_NAMES[2], dpi=300, bbox_inches="tight")
    plt.close(fig)

    schemes = space.get("offline_measured", {}).get("scheme_comparison", [])
    scheme_labels = [item.get("display_name", item.get("name", "")) for item in schemes[:3]]
    metrics = (
        ("recall_hit_rate", "召回命中率", "#1f5f8b"),
        ("cross_space_zero_crosstalk_rate", "跨空间零串扰率", "#2a9d8f"),
        ("memory_organizer_call_saving_rate", "整理 LLM 调用节省率", "#e76f51"),
    )
    fig, ax = plt.subplots(figsize=(12.0, 7.4))
    width = 0.23
    positions = list(range(len(scheme_labels)))
    for offset, (key, label, color) in enumerate(metrics):
        values = [pct(item.get(key)) for item in schemes[:3]]
        draw_values = [value or 0.0 for value in values]
        bars = ax.bar([pos + (offset - 1) * width for pos in positions], draw_values,
                      width=width, label=label, color=color, alpha=0.92)
        for bar, value in zip(bars, values, strict=True):
            text = "n/a" if value is None else f"{value:.1%}"
            ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.018,
                    text, ha="center", va="bottom", fontsize=9.5, weight="bold")
    ax.set_xticks(positions, scheme_labels, fontsize=11)
    ax.set_ylim(0.0, 1.16)
    ax.set_ylabel("比例（0–1）", fontsize=13)
    ax.set_title("三组记忆协同方案：召回、隔离与省流", fontsize=19, weight="bold", pad=16)
    ax.grid(axis="y", linestyle="--", alpha=0.25)
    ax.legend(loc="upper center", ncol=3, frameon=False, fontsize=10)
    fig.text(0.5, 0.015, "离线实测 40 用例 · 云端回答准确率、Token 用量与账单仍未测",
             ha="center", fontsize=10, color="#5d6c70")
    fig.tight_layout(rect=(0, 0.04, 1, 1))
    fig.savefig(CHART_DIR / CHART_NAMES[3], dpi=300, bbox_inches="tight")
    plt.close(fig)


def validate_images() -> dict[str, Any]:
    results = {}
    for name in CHART_NAMES:
        path = CHART_DIR / name
        if not path.is_file() or path.stat().st_size < 1000:
            raise RuntimeError(f"chart is missing or too small: {name}")
        width = height = 0
        mode = ""
        try:
            from PIL import Image
            with Image.open(path) as image:
                image.verify()
            with Image.open(path) as image:
                width, height = image.size
                mode = image.mode
        except ImportError:
            with path.open("rb") as stream:
                if stream.read(8) != b"\x89PNG\r\n\x1a\n":
                    raise RuntimeError(f"invalid PNG signature: {name}")
        results[name] = {"bytes": path.stat().st_size, "width": width, "height": height, "mode": mode}
    return results


def main() -> None:
    CHART_DIR.mkdir(parents=True, exist_ok=True)
    lr = load_json(LR_PATH)
    rbt3 = load_json(RBT3_PATH)
    space = load_json(SPACE_PATH)
    if not space:
        raise RuntimeError("space_synergy_regression.json is required; run eval_space_regression.py first")
    renderer = "matplotlib"
    try:
        render_with_matplotlib(lr, rbt3, space)
    except Exception as exc:
        if any((CHART_DIR / name).is_file() and (CHART_DIR / name).stat().st_size > 1000 for name in CHART_NAMES):
            # A partial Matplotlib run is replaced as a complete set below.
            pass
        try:
            render_with_pil(lr, rbt3, space)
            renderer = f"PIL_after_{type(exc).__name__}"
        except Exception:
            for index, name in enumerate(CHART_NAMES):
                plain_png(CHART_DIR / name, index)
            renderer = f"plain_png_after_{type(exc).__name__}"
    images = validate_images()
    print(json.dumps({
        "status": "ok",
        "renderer": renderer,
        "rbt3_summary_found": bool(rbt3),
        "charts": images,
    }, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
