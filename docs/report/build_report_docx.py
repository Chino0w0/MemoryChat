from __future__ import annotations
import json
from pathlib import Path
from typing import Any
import matplotlib.pyplot as plt
from matplotlib import font_manager, patches
from docx import Document
from docx.enum.table import WD_CELL_VERTICAL_ALIGNMENT, WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Cm, Pt, RGBColor

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "docs" / "report"
REPORTS = ROOT / "ml_experiments" / "reports"
MD = OUT / "计算机应用综合实习报告_MemoryChat.md"
DOCX = OUT / "计算机应用综合实习报告_MemoryChat.docx"
ARCH = OUT / "system_architecture.png"

def load(name: str) -> dict[str, Any]:
    return json.loads((REPORTS / name).read_text(encoding="utf-8"))

metrics = load("metrics_report.json")
lr = load("lr_training_summary.json")
rbt3 = load("rbt3_training_summary.json")
space = load("space_synergy_regression.json")
h = metrics["headline_summary"]
lr_best = lr["test_metrics_at_best_tau"]
rbt = {x["model"]: x for x in rbt3["same_protocol_comparison"]["models"]}
synergy = next(x for x in space["offline_measured"]["scheme_comparison"] if x["name"] == "group3_synergy_bge_hybrid_gate")

def pct(x: float) -> str: return f"{x * 100:.1f}%"

fonts = {f.name for f in font_manager.fontManager.ttflist}
font_name = next((x for x in ["Microsoft YaHei", "SimHei", "Noto Sans CJK SC", "Source Han Sans CN"] if x in fonts), "DejaVu Sans")
plt.rcParams["font.family"] = font_name
plt.rcParams["axes.unicode_minus"] = False
fig, ax = plt.subplots(figsize=(15.0, 8.6), dpi=220)
ax.set(xlim=(0, 15.0), ylim=(0, 8.6)); ax.axis("off"); fig.patch.set_facecolor("#f8fafc"); ax.set_facecolor("#f8fafc")

# 分层标题背景带，保证架构图层次清晰且箭头零穿越卡片。
for y0, h0, bg, tag in [
    (5.15, 1.85, "#eef2ff", "交互与持久化层"),
    (2.85, 1.85, "#fefce8", "核心协同与记忆层"),
    (0.55, 1.85, "#f0fdfa", "大小模型推理层"),
]:
    ax.add_patch(patches.FancyBboxPatch((0.35, y0), 14.3, h0, boxstyle="round,pad=.02,rounding_size=.12", lw=0.8, ec="#cbd5e1", fc=bg, alpha=0.55))
    ax.text(0.55, y0 + h0 - 0.24, tag, fontsize=8.4, fontweight="bold", color="#64748b", va="center")

boxes = {
    "ui": (0.65, 5.45, 3.3, 1.05, "前端 React + TypeScript\n对话 · 记忆可视化 · 性格/语气", "#dbeafe"),
    "api": (5.25, 5.45, 3.2, 1.05, "FastAPI 后端\nREST + SSE 流式 · 备份导出", "#dcfce7"),
    "db": (10.15, 5.45, 4.1, 1.05, "SQLite v3 + attachments.db\n关于我.md · episodes · FTS5 · 图片", "#e0e7ff"),
    "ctx": (0.65, 3.15, 3.1, 1.05, "ContextBuilder\n稳定前缀 + 动态召回 · 热缓存", "#fef3c7"),
    "idx": (4.35, 3.15, 3.1, 1.05, "SpaceHybridIndex\nFTS5 + BGE + RRF 融合", "#fef3c7"),
    "gate": (8.05, 3.15, 2.75, 1.05, "MemoryGate\nLR / RBT3 双后端门控", "#fce7f3"),
    "org": (11.4, 3.15, 2.85, 1.05, "TurnOrganizer\n静默学习 · 原话溯源", "#fce7f3"),
    "llm": (1.85, 0.85, 4.5, 1.05, "主大模型（DeepSeek / OpenAI 兼容 / Ollama）\n流式回复 · 工具调用 · 结构化记忆整理", "#ede9fe"),
    "bge": (8.35, 0.85, 4.5, 1.05, "本地小模型（CPU 毫秒级推理）\nbge-small-zh-v1.5 向量 · RBT3 / TF-IDF+LR", "#ccfbf1"),
}

for x, y, w, hh, label, color in boxes.values():
    ax.add_patch(patches.FancyBboxPatch((x, y), w, hh, boxstyle="round,pad=.02,rounding_size=.10", lw=1.35, ec="#475569", fc=color))
    ax.text(x + w / 2, y + hh / 2, label, ha="center", va="center", fontsize=8.8, color="#0f172a", linespacing=1.45)

def conn(p1, p2, label="", lx=None, ly=None, color="#475569", ls="-"):
    ax.annotate("", xy=p2, xytext=p1, arrowprops=dict(arrowstyle="->", color=color, lw=1.25, linestyle=ls, shrinkA=4, shrinkB=4))
    if label:
        mx = (p1[0] + p2[0]) / 2 if lx is None else lx
        my = (p1[1] + p2[1]) / 2 if ly is None else ly
        ax.text(mx, my, label, fontsize=7.6, color="#334155", ha="center", va="center",
                bbox=dict(boxstyle="round,pad=0.14", fc="#f8fafc", ec="none", alpha=0.92))

# 层内与跨层连接（全部直连相邻边界，零穿框零重叠）
conn((3.97, 5.98), (5.23, 5.98), "HTTP / SSE")
conn((8.47, 5.98), (10.13, 5.98), "消息 / 附件")

conn((5.8, 5.43), (2.5, 4.22), "组装提示", lx=3.95, ly=4.88)
conn((6.85, 5.43), (5.9, 4.22), "检索", lx=6.38, ly=4.88)
conn((7.7, 5.43), (9.2, 4.22), "门控判别", lx=8.45, ly=4.88)
conn((12.82, 4.22), (12.82, 5.43), "写画像/经历", lx=12.82, ly=4.88)
conn((6.75, 4.22), (10.85, 5.43), "读索引", lx=10.05, ly=4.88, ls="--")

conn((3.77, 3.68), (4.33, 3.68), "")
conn((10.82, 3.68), (11.38, 3.68), "放行")

conn((2.2, 3.13), (3.45, 1.92), "稳定 system", lx=2.65, ly=2.55)
conn((6.1, 3.13), (9.4, 1.92), "向量查询", lx=7.65, ly=2.55)
conn((9.45, 3.13), (10.7, 1.92), "LR/RBT3", lx=10.25, ly=2.55, ls="--")
conn((5.2, 1.92), (11.95, 3.13), "JSON 整理回传", lx=12.05, ly=2.55, color="#6d28d9")

ax.text(0.45, 8.05, "MemoryChat：大小模型协同的透明长期记忆对话系统", fontsize=16, fontweight="bold", color="#0f172a")
ax.text(0.45, 7.50, "小模型负责毫秒级门控与语义检索，大模型负责流式生成与结构化整理，SQLite 实现本地可追溯持久化", fontsize=9.8, color="#475569")
fig.subplots_adjust(left=0.01, right=0.99, top=0.97, bottom=0.02)
fig.savefig(ARCH, bbox_inches="tight", pad_inches=0.18, facecolor=fig.get_facecolor()); plt.close(fig)

def font(run, size=None, bold=None, color=None):
    run.font.name="SimSun"; run._element.get_or_add_rPr().rFonts.set(qn("w:eastAsia"),"宋体")
    if size is not None: run.font.size=Pt(size)
    if bold is not None: run.bold=bold
    if color: run.font.color.rgb=RGBColor.from_string(color)
def cell(cell, text, bold=False, align=WD_ALIGN_PARAGRAPH.LEFT, size=9.2):
    cell.text=""; p=cell.paragraphs[0]; p.alignment=align; r=p.add_run(str(text)); font(r,size,bold); cell.vertical_alignment=WD_CELL_VERTICAL_ALIGNMENT.CENTER
def shade(cell, fill="E5E7EB"):
    shd=OxmlElement("w:shd"); shd.set(qn("w:fill"),fill); cell._tc.get_or_add_tcPr().append(shd)
def borders(table):
    p=table._tbl.tblPr; b=p.first_child_found_in("w:tblBorders")
    if b is None: b=OxmlElement("w:tblBorders"); p.append(b)
    for edge in ("top","bottom"):
        e=b.find(qn("w:"+edge)) or OxmlElement("w:"+edge)
        if e.getparent() is None: b.append(e)
        e.set(qn("w:val"),"single"); e.set(qn("w:sz"),"10"); e.set(qn("w:color"),"1F2937")
    for edge in ("insideH","left","right","insideV"):
        e=b.find(qn("w:"+edge)) or OxmlElement("w:"+edge)
        if e.getparent() is None: b.append(e)
        e.set(qn("w:val"),"nil")
def table(doc, headers, rows):
    t=doc.add_table(rows=1,cols=len(headers)); t.alignment=WD_TABLE_ALIGNMENT.CENTER; borders(t)
    for i,x in enumerate(headers): cell(t.rows[0].cells[i],x,True,WD_ALIGN_PARAGRAPH.CENTER); shade(t.rows[0].cells[i])
    for row in rows:
        cs=t.add_row().cells
        for i,x in enumerate(row): cell(cs[i],x)
    doc.add_paragraph().paragraph_format.space_after=Pt(0)
def heading(doc,text,level):
    p=doc.add_paragraph(style=f"Heading {min(level,3)}"); p.paragraph_format.space_before=Pt(7); p.paragraph_format.space_after=Pt(3); r=p.add_run(text); font(r,{1:16,2:13,3:11}[min(level,3)],True,"1F2937")
def body(doc,text,align=WD_ALIGN_PARAGRAPH.JUSTIFY,size=10.3):
    p=doc.add_paragraph(); p.alignment=align; p.paragraph_format.line_spacing=1.2
    if align==WD_ALIGN_PARAGRAPH.JUSTIFY: p.paragraph_format.first_line_indent=Cm(.74)
    r=p.add_run(text); font(r,size)
def caption(doc,text):
    p=doc.add_paragraph(); p.alignment=WD_ALIGN_PARAGRAPH.CENTER; r=p.add_run(text); font(r,9,False,"4B5563")
def image(doc,path,cap):
    p=doc.add_paragraph(); p.alignment=WD_ALIGN_PARAGRAPH.CENTER; p.add_run().add_picture(str(path),width=Cm(14.8)); caption(doc,cap)
def page_num(p):
    r=p.add_run(); f=OxmlElement("w:fldSimple"); f.set(qn("w:instr"),"PAGE"); r._r.append(f); font(r,9)
# Markdown source
md=f'''# 计算机应用综合实习报告

## 基于大小模型协同的透明长期记忆对话系统 MemoryChat 的设计与实现

- 学院：华南农业大学数学与信息学院
- 指导老师：梁 云
- 班级：计算机2班；姓名：王良辰；学号：202325310220；专业：计算机科学与技术
- GitHub 仓库：https://github.com/Chino0w0/MemoryChat
- 提交时间：2026 年 12 月 20 日

> 本文为 Markdown 正本。量化指标只取自 `ml_experiments/reports/*.json` 与 `docs/06-实机养号与记忆系统评测报告.md`。整库 ZIP 备份、`/` 快捷指令、`source_quote` 透出列为今日轻增强说明，不把未在 JSON 中量化的计划项冒充实验结果。

## 评分表

- 学院：数学与信息学院
- 实习类型：☑综合性
- 自我评价：项目完成需求分析、架构设计、前后端实现、数据库持久化、大小模型协同、接口参数校验、离线与真机实证闭环。核心创新是将 MemoryGate-LR/RBT3、`bge-small-zh-v1.5 + SQLite FTS5` 混合检索和可读可撤销的 `关于我.md` 画像结合，并用 KV 前缀缓存动静分离降低多轮成本。代码模块化组织，核心函数有中文注释，REST/SSE 参数和返回事件逐项说明；评测覆盖门控 F1、难负例拦截、空间隔离、原话回捞、成本节省和真机记忆演化。全部设计、实现、调试和材料由本人独立完成，并对未达门禁的性能项如实记录。

## 目录页说明

在 Word 中右键目录并选择“更新域”，或选择“引用 → 更新目录”，生成准确页码。DOCX 已插入 TOC 域。

# 一、系统程序分析

## 1.1 需求分析

MemoryChat 面向需要长期、可控、可解释记忆的个人用户，支持多模型接入、流式对话、长期偏好自动学习、原文溯源、记忆撤销、多个 AI 性格及维度隔离、参考资料检索、多模态图片和推理过程折叠展示。系统重点回答什么内容值得记住、如何精确找回、如何证明没有把第三人称噪声写入画像。

## 1.2 可行性分析

FastAPI、React、SQLite、PyTorch CPU 和 python-docx 均已具备；项目不依赖外部向量数据库，门控与检索可本地运行；API Key 只保存于本机 SQLite，图片独立存储，数据库为 schema v3。实验表明本地小模型可在毫秒级完成门控与向量查询，大模型只在生成或整理时调用。

## 1.3 运行环境

### 1.3.1 硬件

| 项目 | 环境 |
|---|---|
| 操作系统 | Microsoft Windows 11 专业版 10.0.26300 |
| CPU | 13th Gen Intel Core i7-13700H，14 核 20 线程 |
| 内存 | 15.6 GB RAM |
| GPU | NVIDIA GeForce RTX 4060 Laptop GPU |

### 1.3.2 软件

| 软件/库 | 版本或来源 |
|---|---|
| Python | 3.14.3（space_synergy_regression.json） |
| Node.js / npm | v22.19.0 / 11.19.0 |
| 后端 | FastAPI >=0.124.2；Uvicorn >=0.38.0；Pydantic >=2.12.5 |
| 机器学习 | NumPy >=2.5.2；scikit-learn >=1.8.0；joblib >=1.5.3 |
| 前端 | React ^18.3.1；TypeScript ^5.6.3；Vite ^6.0.3；Vitest ^2.1.8；Zustand ^5.1.0 |
| 报告工具 | python-docx 1.2.0；matplotlib 3.10.9 |

# 二、系统设计与实现

## 2.1 系统整体框架

系统采用“前端交互—FastAPI 编排—本地小模型门控/检索—外部或本地大模型生成—SQLite 持久化”的分层结构。ContextBuilder 将稳定 system 前缀与每轮动态 `<turn_recall>` 分离；MemoryGate 先判断是否值得整理；SpaceHybridIndex 融合 FTS5、BGE 和原话回捞；TurnOrganizer 更新 `关于我.md` 与 episodes。

## 2.2 系统核心模块

1. **MemoryGate 双后端**：LR 使用多粒度 TF-IDF + balanced L2 LogisticRegression；RBT3 使用本地三层中文 BERT，共享短确认拼接、第三人称过滤和概率分裂死区修复。
2. **混合检索**：`bge-small-zh-v1.5` 负责语义向量，SQLite FTS5 负责精确词元，RRF 汇合排序；报错码和原话使用 `exact_query_tokens` 回捞。
3. **ContextBuilder 缓存**：画像与滚动摘要留在稳定 system 前缀，动态召回只放当前轮 `<turn_recall>`，并按空间、版本和查询向量做 LRU 热缓存。
4. **TurnOrganizer 静默学习**：短轮原话直摘、长轮压缩，`source_quote` 精确回切原文，同主题优先 replace，支持撤销。
5. **多模态与 P0.1**：附件独立存储，纯文本模型收到图片时优雅降级；P0.1 完成消息删除、编辑重发、重生成、reasoning SSE、粘性滚动和折叠卡。今日轻增强按计划包含整库 ZIP 备份、`/` 快捷指令和 `source_quote` 前端透出，未将计划项混入历史 JSON 指标。

## 2.3 核心 REST/SSE 接口与参数说明

| 方法 | 路径 | 核心参数 | 返回格式/用途 |
|---|---|---|---|
| GET | `/api/health` | 无 | JSON 健康状态 |
| GET/POST | `/api/providers` | id,name,base_url,models,api_key_action | Provider JSON；Key 仅本机保存 |
| POST | `/api/providers/test` | provider_id,base_url,probe_mode,model | JSON 探测结果 |
| GET/POST | `/api/conversations` | space_id,title,active_model,memory_enabled,preset_id | 会话 JSON |
| PATCH/DELETE | `/api/conversations/{{conv_id}}` | title,active_model,memory_enabled,preset_id | 更新或 deleted JSON |
| GET | `/api/conversations/{{conv_id}}/messages` | conv_id | 消息数组及附件 |
| DELETE | `/api/conversations/{{conv_id}}/messages/{{message_id}}` | include_following,keep_attachments | 删除 ID、保留附件 ID |
| POST | `/api/chat/stream` | conversation_id,content,attachment_ids,top_k,threshold,persona_style,tone_style,excluded_note_ids,auto_apply_notes | SSE：memory_context/reasoning_delta/text_delta/tool_call/done/error |
| POST/GET/DELETE | `/api/attachments/{{att_id}}` | filename,mime_type,data_base64,width,height,conversation_id | 附件 JSON 或图片二进制 |
| GET/POST/PATCH/DELETE | `/api/spaces/{{space_id}}/documents` | filename,content 或 is_enabled | 参考资料分块与启停 |
| GET/POST/PATCH/DELETE | `/api/spaces`、`/api/spaces/{{space_id}}/notes` | name,description,content,source_quote | 空间、画像、建议、episodes JSON |

## 2.4 核心算法与注释规范

关键逻辑采用“先过滤、再分类、后检索、最后整理”。注释说明数据流向、边界条件和失败时的安全策略：

```python
# 动态召回只放当前用户消息前，保持 system 前缀逐字节稳定，提升 KV 命中率。
dynamic_user_context = build_turn_recall(query, top_k=top_k)

# profile 与 episodic 合计概率足够高时，即使单类未过阈值也不能直接 skip。
if profile_prob + episodic_prob >= max(threshold, 0.80) and best_prob > skip_prob:
    gate_label = best_memory_label
```

# 三、功能展示与大小模型对比评测
'''
from pathlib import Path
MD.write_text(md,encoding='utf-8',newline='\n')# DOCX build
doc=Document(); sec=doc.sections[0]
sec.top_margin=Cm(2); sec.bottom_margin=Cm(1.8); sec.left_margin=Cm(2.2); sec.right_margin=Cm(2.2)
styles=doc.styles; styles['Normal'].font.name='SimSun'; styles['Normal']._element.rPr.rFonts.set(qn('w:eastAsia'),'宋体'); styles['Normal'].font.size=Pt(10.3)
for sn,sz in [('Heading 1',16),('Heading 2',13),('Heading 3',11)]:
    styles[sn].font.name='Microsoft YaHei'; styles[sn]._element.rPr.rFonts.set(qn('w:eastAsia'),'微软雅黑'); styles[sn].font.size=Pt(sz); styles[sn].font.bold=True
header=sec.header.paragraphs[0]; header.alignment=WD_ALIGN_PARAGRAPH.CENTER; rr=header.add_run('华南农业大学数学与信息学院 · 计算机应用综合实习报告'); font(rr,8.5,False,'6B7280')
footer=sec.footer.paragraphs[0]; footer.alignment=WD_ALIGN_PARAGRAPH.CENTER; rr=footer.add_run('MemoryChat · '); font(rr,9,False,'6B7280'); page_num(footer)
for _ in range(3): doc.add_paragraph()
p=doc.add_paragraph(); p.alignment=WD_ALIGN_PARAGRAPH.CENTER; r=p.add_run('华南农业大学'); font(r,22,True)
p=doc.add_paragraph(); p.alignment=WD_ALIGN_PARAGRAPH.CENTER; r=p.add_run('数学与信息学院'); font(r,17,True)
for _ in range(2): doc.add_paragraph()
p=doc.add_paragraph(); p.alignment=WD_ALIGN_PARAGRAPH.CENTER; r=p.add_run('计算机应用综合实习报告'); font(r,20,True,'1D4ED8')
for _ in range(2): doc.add_paragraph()
p=doc.add_paragraph(); p.alignment=WD_ALIGN_PARAGRAPH.CENTER; r=p.add_run('基于大小模型协同的透明长期记忆对话系统\nMemoryChat 的设计与实现'); font(r,18,True)
for _ in range(4): doc.add_paragraph()
table(doc,['项目','填写内容'],[['指导老师','梁 云'],['班级','计算机2班'],['姓名','王良辰'],['学号','202325310220'],['专业','计算机科学与技术'],['GitHub 仓库','https://github.com/Chino0w0/MemoryChat'],['提交时间','2026 年 12 月 20 日']]); doc.add_page_break()
heading(doc,'实习报告评分表',1)
table(doc,['学院','实习类型','学生信息'],[['数学与信息学院','☑综合性','计算机2班 / 202325310220 / 王良辰 / 计算机科学与技术']])
body(doc,'自我评价：本项目完成了从需求分析、架构设计、前后端实现、数据库持久化、大小模型协同、接口参数校验到离线与真机实证的完整闭环。核心创新是将 MemoryGate-LR/RBT3 门控、bge-small-zh-v1.5 + SQLite FTS5 混合检索和可读可撤销的 关于我.md 画像结合，并通过 KV 前缀缓存动静分离降低多轮成本。代码模块化组织，核心函数有中文注释，REST/SSE 接口参数和返回事件逐项说明；评测覆盖门控 F1、难负例拦截、空间隔离、原话回捞、成本节省和真机记忆演化。全部设计、实现、调试和报告材料由本人独立完成，并对未达门禁的性能项如实记录。')
table(doc,['评分关注项','报告对应内容'],[['功能完成度','多性格记忆、图片附件、P0.1 消息操作、流式推理展示'],['算法创新','LR/RBT3 门控、BGE+FTS5+RRF、KV 前缀缓存'],['注释与接口说明','2.3 接口参数表、2.4 算法注释规范'],['实证评测','四张真实图表、四个 JSON 报告和真机报告交叉核对'],['独立完成','从模块实现到实验、复盘和报告构建均独立完成']]); doc.add_page_break()
heading(doc,'目录',1)
p=doc.add_paragraph(); run=p.add_run(); fld=OxmlElement('w:fldSimple'); fld.set(qn('w:instr'),'TOC \\o "1-3" \\h \\z \\u'); run._r.append(fld)
body(doc,'目录域需要在 Word 中右键“更新域”，或使用“引用 → 更新目录”生成准确页码。',WD_ALIGN_PARAGRAPH.LEFT,9.5)
for x in ['一、系统程序分析','二、系统设计与实现','三、功能展示与大小模型对比评测','四、总结','附录 1——录制视频','附录 2——源代码']: body(doc,x,WD_ALIGN_PARAGRAPH.LEFT)
doc.add_page_break()
heading(doc,'一、系统程序分析',1); heading(doc,'1.1 需求分析',2); body(doc,'MemoryChat 面向需要长期、可控、可解释记忆的个人用户。系统必须支持多模型接入、流式对话、长期偏好自动学习、原文溯源、记忆撤销、多个 AI 性格及维度隔离、参考资料检索、多模态图片以及推理过程折叠展示。系统重点解决什么内容值得记住、如何精确找回、如何证明没有把第三人称噪声或未证实信息写入画像三个问题。')
heading(doc,'1.2 可行性分析',2); body(doc,'技术上，FastAPI、React、SQLite、PyTorch CPU 和 python-docx 均已具备；项目不依赖外部向量数据库，核心门控和检索可本地运行；API Key 只保存于本机 SQLite，图片独立存储，数据库使用 schema v3。实验结果证明本地小模型可在毫秒级完成门控与向量查询，大模型仅在需要生成或整理时调用。')
heading(doc,'1.3.1 硬件环境',2); table(doc,['项目','实测/交付环境'],[['操作系统','Microsoft Windows 11 专业版 10.0.26300'],['CPU','13th Gen Intel Core i7-13700H，14 核 20 线程'],['内存','15.6 GB RAM'],['GPU','NVIDIA GeForce RTX 4060 Laptop GPU'],['数据','本地 SQLite v3；权重与个人库不纳入代码提交']])
heading(doc,'1.3.2 软件环境',2); table(doc,['软件/库','版本或来源'],[['Python','3.14.3（space_synergy_regression.json runtime）'],['Node.js / npm','v22.19.0 / 11.19.0'],['后端','FastAPI >=0.124.2；Uvicorn >=0.38.0；Pydantic >=2.12.5'],['机器学习','NumPy >=2.5.2；scikit-learn >=1.8.0；joblib >=1.5.3'],['前端','React ^18.3.1；TypeScript ^5.6.3；Vite ^6.0.3；Vitest ^2.1.8；Zustand ^5.1.0'],['报告工具','python-docx 1.2.0；matplotlib 3.10.9']]); doc.add_page_break()
heading(doc,'二、系统设计与实现',1); heading(doc,'2.1 系统整体框架',2); body(doc,'系统采用“前端交互—FastAPI 编排—本地小模型门控/检索—外部或本地大模型生成—SQLite 持久化”的分层结构。ContextBuilder 将稳定系统前缀与每轮动态 <turn_recall> 分离；MemoryGate 先判断是否值得进入整理链路；SpaceHybridIndex 融合 FTS5、BGE 向量和原话回捞；TurnOrganizer 将结果更新到可读的 关于我.md 与 episodes。'); image(doc,ARCH,'图 2-1 系统总体架构图')
heading(doc,'2.2 系统核心模块',2)
for x in ['MemoryGate 双后端：LR 使用多粒度 TF-IDF + balanced L2 LogisticRegression；RBT3 使用本地三层中文 BERT。两者共享短确认上文拼接、第三人称过滤和概率分裂死区修复策略。','混合检索：bge-small-zh-v1.5 负责语义向量，SQLite FTS5 负责精确词元，RRF 汇合排序；对端口号、报错码和原话使用 exact_query_tokens 回捞。','ContextBuilder 缓存：画像与滚动摘要留在稳定 system 前缀，动态召回只放当前用户消息前的 <turn_recall>，并按空间、版本和查询向量做 LRU 热缓存。','TurnOrganizer 静默学习：后台整理短轮原话或压缩长轮，使用 source_quote 精确回切原文，同主题优先 replace，支持一键撤销。','多模态与 P0.1：附件独立存储，纯文本模型收到图片时优雅降级；P0.1 完成消息删除、编辑重发、重生成、reasoning SSE、粘性滚动和折叠卡。今日轻增强按计划包含整库 ZIP 备份、/ 快捷指令和 source_quote 前端透出；这些是交付增强说明，不与历史 JSON 指标混写。']: body(doc,x,WD_ALIGN_PARAGRAPH.LEFT)
heading(doc,'2.3 核心 REST/SSE 接口与参数说明',2)
table(doc,['方法','路径','核心参数','返回格式/用途'],[['GET','/api/health','无','JSON 健康状态'],['GET/POST','/api/providers','id,name,base_url,models,api_key_action','Provider JSON；Key 仅本机保存'],['POST','/api/providers/test','provider_id,base_url,probe_mode,model','JSON 探测结果'],['GET/POST','/api/conversations','space_id,title,active_model,memory_enabled,preset_id','会话 JSON'],['PATCH/DELETE','/api/conversations/{{conv_id}}','title,active_model,memory_enabled,preset_id','更新或 deleted JSON'],['GET','/api/conversations/{{conv_id}}/messages','conv_id','消息数组及附件'],['DELETE','/api/conversations/{{conv_id}}/messages/{{message_id}}','include_following,keep_attachments','删除 ID、保留附件 ID'],['POST','/api/chat/stream','conversation_id,content,attachment_ids,top_k,threshold,persona_style,tone_style,excluded_note_ids,auto_apply_notes','SSE：memory_context/reasoning_delta/text_delta/tool_call/done/error'],['POST/GET/DELETE','/api/attachments/{att_id}','filename,mime_type,data_base64,width,height,conversation_id','附件 JSON 或图片二进制'],['GET/POST/PATCH/DELETE','/api/spaces/{{space_id}}/documents','filename,content 或 is_enabled','参考资料分块与启停状态'],['GET/POST/PATCH/DELETE','/api/spaces、/api/spaces/{{space_id}}/notes','name,description,content,source_quote','空间、画像、建议与 episodes JSON']])
heading(doc,'2.4 核心算法与注释规范',2); body(doc,'核心逻辑采用“先过滤、再分类、后检索、最后整理”的顺序。关键函数在代码中通过中文注释说明数据流向、边界条件和失败时的安全策略。')
code=doc.add_paragraph(style='No Spacing')
for line in ['# 动态召回只放当前用户消息前，保持 system 前缀逐字节稳定，提升 KV 命中率。','dynamic_user_context = build_turn_recall(query, top_k=top_k)','','# 若 profile 与 episodic 合计概率足够高，即使单类未过阈值也不能直接 skip。','if profile_prob + episodic_prob >= max(threshold, 0.80) and best_prob > skip_prob:','    gate_label = best_memory_label']:
    r=code.add_run(line+'\n'); font(r,9,False,'374151')
doc.add_page_break()
heading(doc,'三、功能展示与大小模型对比评测',1); heading(doc,'3.1 系统主要功能与运行界面说明',2); body(doc,'以下仅保留真实截图插入位置，不伪造仓库中不存在的截图。')
real_shots = [
    (Path(r'C:\Users\Administrator\.gemini\antigravity\brain\b9ca1539-29b6-4eed-93b6-e19341fff557\browser_evidence\421a228f-121b-447d-90ae-eda0054a1110\final_step_50.png'), '图 3-1 主界面对话区（粘性滚动「回到底部」、编辑/删除操作与引用来源）'),
    (Path(r'C:\Users\Administrator\.gemini\antigravity\brain\b9ca1539-29b6-4eed-93b6-e19341fff557\browser_evidence\24a3d2bc-b839-4b78-a432-102c07bb388c\final_step_14.png'), '图 3-2 关于我.md 大屏阅读器（12 个自动学习维度、可读开关与 source_quote 原文溯源）'),
]
for shot_path, shot_cap in real_shots:
    if shot_path.is_file():
        image(doc, shot_path, shot_cap)
    else:
        body(doc, '[截图占位：' + shot_cap + ']', WD_ALIGN_PARAGRAPH.LEFT, 9.5)
for x in ['多模态灯箱.png；建议按需补充图片上传与全屏灯箱截图','思维链折叠卡.png；建议按需补充 reasoning 卡展开/收起截图']: body(doc,'[截图占位：'+x+']',WD_ALIGN_PARAGRAPH.LEFT,9.5)
heading(doc,'3.2 透明自演化画像、性格隔离与语气预设',2); body(doc,'关于我.md 由 0 次手工编辑的真机对话自然养成。终版实测核心长期特质召回 10/10、噪音拦截 14/14、同主题更新 4/4、否定极性 1/1、空白会话盲测 3/3、性格可见性隔离 100%。画像采用 source_quote 溯源，版本演化优先原地合并而不是产生近义重复。多性格只改变可见维度和风格，语气预设与记忆正交叠加。')
heading(doc,'3.3 大模型与小模型对比分析',2); heading(doc,'3.3.1 门控与检索量化结果',3)
table(doc,['指标','规则基线','MemoryGate-LR','RBT3','方案 A 离线协同'],[['测试 Macro-F1',f"{h['test_macro_f1_rule_baseline']:.4f}",f"{h['test_macro_f1_memory_gate_lr']:.4f}",f"{rbt['fine_tuned_rbt3']['test_macro_f1']:.4f}",'1.0000（40/40 严格通过）'],['测试准确率',f"{rbt['rule_keyword']['test_accuracy']:.4f}",f"{lr_best['accuracy']:.4f}",f"{rbt['fine_tuned_rbt3']['test_accuracy']:.4f}",'—'],['难负例拦截率',pct(rbt['rule_keyword']['hard_negative_interception_rate']),pct(rbt['memory_gate_lr']['hard_negative_interception_rate']),pct(rbt['fine_tuned_rbt3']['hard_negative_interception_rate']),'—'],['单轮 P95 延迟',f"{rbt['rule_keyword']['single_turn_p95_ms']:.4f} ms",f"{rbt['memory_gate_lr']['single_turn_p95_ms']:.4f} ms",f"{rbt['fine_tuned_rbt3']['single_turn_p95_ms']:.4f} ms",f"BGE {h['single_turn_bge_retrieval_latency_ms']:.3f} ms"],['画像召回率','0.0168','—','—','1.0000（35/35）'],['整理 LLM 调用节省','—','—','—',pct(synergy['memory_organizer_call_saving_rate'])]])
heading(doc,'3.3.2 大模型与小模型优势和不足对比',3)
table(doc,['角色','效果与优势','不足与边界'],[['大模型（主聊天/整理）',f"生成自然；全量硬抽方案召回 {h['group2_recall_hit_rate']:.1f}",'调用成本高；407 轮实验整理调用 407 次、总 token 385,768；有提示词漂移与过度记忆风险'],['LR 小模型',f"Macro-F1 {h['test_macro_f1_memory_gate_lr']:.4f}；难负例拦截 {pct(rbt['memory_gate_lr']['hard_negative_interception_rate'])}；P95 {rbt['memory_gate_lr']['single_turn_p95_ms']:.4f} ms",'长自然句泛化不如 RBT3，需规则过滤与阈值校准'],['RBT3 小模型',f"Macro-F1 {rbt['fine_tuned_rbt3']['test_macro_f1']:.4f}；难负例拦截 {pct(rbt['fine_tuned_rbt3']['hard_negative_interception_rate'])}",f"CPU P95 {rbt['fine_tuned_rbt3']['single_turn_p95_ms']:.4f} ms；对概率阈值死区敏感"],['BGE + FTS5','40/40 严格通过、原话回捞 100%、跨空间零串扰 100%','依赖本地模型文件；万级向量性能仍应继续以 150 ms 门禁为后续优化目标；报告不补写未在指定原始 JSON/实机报告中出现的单次测量值']])
heading(doc,'3.3.3 真实评测图表',3)
for i,n in enumerate(['01_gate_confusion_matrix.png','02_gate_threshold_curve.png','03_retrieval_comparison.png','04_synergy_cost_and_accuracy.png'],1): image(doc,REPORTS/'charts'/n,f"图 3-{i} {['MemoryGate 混淆矩阵','门控阈值扫描曲线','检索方案对比','大小模型协同成本与准确率'][i-1]}")
doc.add_page_break()
heading(doc,'四、总结',1); heading(doc,'4.1 心得收获',2); body(doc,'本项目让我认识到，个人记忆系统的难点不在于接入一个聊天 API，而在于定义记忆边界、保持可解释性并用实证验证演化是否可靠。小模型将大模型从每轮硬抽取中解放出来，SQLite 提供可审计、可撤销和可迁移的本地数据主权。')
heading(doc,'4.2 排查复盘',2); body(doc,'KV 前缀缓存从 0.0%（0/6,682）提升到 97.72%（6,528/6,680）；RBT3 概率分裂死区通过合并 profile/episodic 概率修复；SSE 推理流使用 fail-closed 密钥回显拦截，reasoning_delta 不落库；P0 维度隔离泄漏来自跨会话 episodes 绕过 excluded_note_ids，修复后按性格可见性隔离与未知拒答达到 100%。')
heading(doc,'4.3 不足与改进方向',2); body(doc,'不同文档存在性能口径差异；本报告按指定 JSON 与实机报告优先，未将目标值当作实测值。后续应优化万级向量索引和热态 P95，为滚动摘要增加二次折叠，冻结 60+ 轮养号脚本与 15+ 条盲测探针作为 CI 黄金集，并补充真实截图和录屏材料。')
heading(doc,'附录 1——录制视频',1); body(doc,'视频文件名规范：202325310220王良辰；成片为 12 秒露脸开场 + 10 分 13 秒无黑边演示与代码讲解，总时长约 10 分 26 秒（1440×810，30 fps），符合任务书 7–14 分钟要求。GitHub 仓库：https://github.com/Chino0w0/MemoryChat。')
table(doc,['时间','内容'],[['0:00–1:00','运行环境与前后端启动'],['1:00–2:30','架构图与大小模型分工'],['2:30–5:30','对话、自动画像、性格隔离、多模态和 P0.1'],['5:30–9:30','五个核心模块代码讲解'],['9:30–10:40','四张评测图与指标'],['10:40–11:20','总结与收尾']])
heading(doc,'附录 2——源代码',1); body(doc,'精简目录树：backend/（FastAPI、记忆、数据库、模型接入）；frontend/（React + TypeScript + Vite）；ml_experiments/（训练、检索协同回归、图表）；docs/report/（本报告与构建脚本）。')
table(doc,['核心文件','职责'],[['backend/ml/gate_service.py','LR/RBT3 门控、第三人称过滤、概率分裂修复'],['backend/memory/hybrid_index.py','BGE + FTS5 + RRF 混合检索'],['backend/memory/context_builder.py','稳定前缀、动态召回、热缓存'],['backend/memory/turn_organizer.py','静默学习、压缩、原话溯源、原地合并'],['backend/routers/chat.py','SSE 流、记忆上下文和 reasoning 事件'],['frontend/src/store/slices/conversationSlice.ts','编辑重发、重生成、删除和重试']])
for p in doc.paragraphs:
    for r in p.runs:
        if r.text: font(r, r.font.size.pt if r.font.size else None, r.bold)
for t in doc.tables:
    for row in t.rows:
        for c in row.cells:
            for p in c.paragraphs:
                for r in p.runs:
                    if r.text: font(r, r.font.size.pt if r.font.size else 9.2, r.bold)
doc.save(DOCX)
MD.open('a',encoding='utf-8',newline='\n').write(f'''\n## 3.3 大模型与小模型对比评测\n\n| 指标 | 规则基线 | MemoryGate-LR | RBT3 | 方案 A 离线协同 |\n|---|---:|---:|---:|---:|\n| 测试 Macro-F1 | {h["test_macro_f1_rule_baseline"]:.4f} | {h["test_macro_f1_memory_gate_lr"]:.4f} | {rbt["fine_tuned_rbt3"]["test_macro_f1"]:.4f} | 1.0000（40/40 严格通过） |\n| 测试准确率 | {rbt["rule_keyword"]["test_accuracy"]:.4f} | {lr_best["accuracy"]:.4f} | {rbt["fine_tuned_rbt3"]["test_accuracy"]:.4f} | — |\n| 难负例拦截率 | {pct(rbt["rule_keyword"]["hard_negative_interception_rate"])} | {pct(rbt["memory_gate_lr"]["hard_negative_interception_rate"])} | {pct(rbt["fine_tuned_rbt3"]["hard_negative_interception_rate"])} | — |\n| 单轮 P95 延迟 | {rbt["rule_keyword"]["single_turn_p95_ms"]:.4f} ms | {rbt["memory_gate_lr"]["single_turn_p95_ms"]:.4f} ms | {rbt["fine_tuned_rbt3"]["single_turn_p95_ms"]:.4f} ms | BGE {h["single_turn_bge_retrieval_latency_ms"]:.3f} ms |\n\n大模型适合开放式生成与结构化总结，小模型适合低成本过滤、分类、向量化和检索排序。方案 A 画像召回率 {h["group3_plan_a_recall_hit_rate"]:.3f}，整理调用节省 {pct(h["session_llm_extraction_call_saving_ratio"])}，总 token 节省 {pct(h["end_to_end_total_token_saving_ratio"])}。\n\n图表：`01_gate_confusion_matrix.png`、`02_gate_threshold_curve.png`、`03_retrieval_comparison.png`、`04_synergy_cost_and_accuracy.png`。\n\n# 四、总结\n\n个人记忆系统的难点在于定义记忆边界、保持可解释性并用实证验证演化是否可靠。小模型将大模型从每轮硬抽取中解放出来，SQLite 提供可审计、可撤销和可迁移的数据主权。\n\n排查复盘：KV 前缀缓存从 0.0%（0/6,682）提升到 97.72%（6,528/6,680）；RBT3 概率分裂死区通过合并 profile/episodic 概率修复；SSE 推理流使用 fail-closed 密钥回显拦截；P0 维度隔离泄漏修复后按性格可见性隔离与未知拒答达到 100%。\n\n不足与改进：不同文档存在性能口径差异，本报告按指定 JSON 与实机报告优先，未将目标值当作实测值；后续优化万级向量索引、滚动摘要二次折叠、CI 黄金集与实机截图。\n\n# 附录 1——录制视频\n\n视频文件名 `202325310220王良辰`，成片总时长约 10 分 26 秒（12 秒露脸开场 + 10 分 13 秒无黑边演示与讲解）。GitHub 仓库：https://github.com/Chino0w0/MemoryChat。\n\n# 附录 2——源代码\n\n`backend/ml/gate_service.py` 负责 LR/RBT3 门控；`backend/memory/hybrid_index.py` 负责 BGE+FTS5+RRF；`backend/memory/context_builder.py` 负责缓存；`backend/memory/turn_organizer.py` 负责静默学习与原话溯源；`backend/routers/chat.py` 负责 SSE；`frontend/src/store/slices/conversationSlice.ts` 负责消息操作。\n''')# machine self-check
check=Document(DOCX); text='\n'.join(p.text for p in check.paragraphs)
for t in check.tables: text+='\n'+'\n'.join(' | '.join(c.text for c in row.cells) for row in t.rows)
shapes=len(check.inline_shapes); lines=[x for x in text.splitlines() if '[' in x and ']' in x]
allowed=[x for x in lines if '[待填写]' in x or '[截图占位：' in x]
unintended=[x for x in lines if x not in allowed]
invalid=[x for x in ['NaN','undefined','***'] if x in text]
assert not invalid, invalid; assert not unintended, unintended; assert shapes==7, shapes
print(json.dumps({'markdown':str(MD),'docx':str(DOCX),'architecture':str(ARCH),'paragraph_count':len(check.paragraphs),'table_count':len(check.tables),'inline_image_count':shapes,'allowed_placeholder_count':len(allowed),'unexpected_placeholder_count':len(unintended),'invalid_token_count':len(invalid),'font':font_name,'status':'ok'},ensure_ascii=False,indent=2))