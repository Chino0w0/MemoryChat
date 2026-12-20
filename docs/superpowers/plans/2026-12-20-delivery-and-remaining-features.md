# MemoryChat 2026-12-20 结课交付与轻增强执行计划

> **For agentic workers:** 本计划按「**GPT（Codex）执行 + Gemini 只做规划/审查/验收**」原则编写，严格围绕 **2026-12-20 截止红线** 组织。每项改动保持独立可回退，严禁在截止日引入高风险重构。

**Goal:** 在今日（2026-12-20）截止前，以最低回归风险完成 3 项确定可做的高性价比功能增强，并产出一套可直接提交的《计算机应用综合实习报告》（`.docx` + `.md`）、录屏演示方案、11 分钟口播逐字稿与核心代码讲解/答辩手册。

**Architecture:** 代码增强全部复用现有 FastAPI 路由、SQLite `schema v3` 与 React/Zustand store，零新增依赖、零数据库迁移；报告与演示材料基于仓库真实源码、`ml_experiments/reports/` 真实 JSON/图表与本机实测软硬件环境生成，确保数据零编造。

**Architecture Diagram:**

```mermaid
flowchart LR
  subgraph S1["阶段 1：高 ROI 轻增强（可选/可裁剪）"]
    T1["Task 1: 整库一键 ZIP 备份导出<br/>GET /api/backup/export + 设置按钮"]
    T2["Task 2: 轻量化 / 快捷指令弹层<br/>纯前端常用 Prompt 模板"]
    T3["Task 3: source_quote 原文溯源展示<br/>自动更新轻回执 + 关于我.md"]
  end
  subgraph S2["阶段 2：验收门禁"]
    V1["定向单测 + tsc/build + 浏览器只读验收"]
  end
  subgraph S3["阶段 3：结课交付材料（今日必交）"]
    D1["Task 4: 实习报告 .docx + .md<br/>严格对齐 6 页学院模板与评分表"]
    D2["Task 5: 录屏演示方案 + 11 分钟口播稿<br/>5 个核心模块讲解 + 抽检 Q&A"]
    D3["Task 6: 提交包自检清单<br/>命名: 学号姓名（无符号）"]
  end
  T1 & T2 & T3 --> V1 --> D1 & D2 --> D3
```

**Tech Stack:** FastAPI、SQLite（`user_version = 3`）、React 18 + TypeScript + Vite + Tailwind v4、PyTorch CPU (`bge-small-zh-v1.5`)、`scikit-learn` / `RBT3`、`python-docx`（本机已安装）。

**Spec:**
- 《计算机应用综合实习任务书》（截止时间 `2026.12.20`；要求大小模型结合、测试对比各自优势不足、录屏 7–14 分钟含运行环境展示/核心代码讲解/运行结果/小窗个人头像、命名 `学号姓名` 无符号）
- 《计算机应用综合实习报告》模板（华南农业大学数学与信息学院，指导老师 `梁 云`，提交时间 `2026 年 12 月 20 日`）
- [astra-6.3-max-project-audit.md](file:///C:/Users/Administrator/.gemini/antigravity/brain/b9ca1539-29b6-4eed-93b6-e19341fff557/astra-6.3-max-project-audit.md) 与基线提交 `db20b07`

## Global Constraints

- `backend/data/memorychat.db` 必须保持 `PRAGMA user_version = 3`，不改表结构、不碰真实用户记忆数据、不触碰 `memorychat.v0.bak.db` 与 `ml_experiments/reports/` 历史产物。
- **零新增 Python / npm 依赖**（`python-docx` 已预装）。
- 文本文件统一 **UTF-8 无 BOM + LF**；核心逻辑保持简洁简体中文注释。
- 备份导出严禁漏出 `api_key` 明文到日志或错误响应；导出文件本身必须明确提示“含 API Key 与个人记忆，请勿上传公开仓库”。
- **工具通道现状（如实告知）**：当前重启后的会话未挂载 `agy-codex` / `fastctx` MCP 工具（无 `call_mcp_tool`），且按规则禁止裸跑 `codex exec`。派给 GPT 执行有两种方式：① **重连 `agy-codex` MCP 或新建已挂载会话**由我直接调用 `start_codex_task` 派发；② **直接在你的 Codex 界面粘贴下方各 Task 的自包含 Prompt 包执行**，完成后回到本会话由我做 `git diff` 审查、跑验证与验收。

## 范围裁决：今天做什么 vs 暂缓什么

| 功能项 | 决策 | 理由 |
|---|---|---|
| **整库一键备份导出（ZIP）** | **今天做（Task 1）** | 仅 1 个只读 GET 接口 + 1 个按钮，保护长期养号库，答辩讲“数据主权”加分。 |
| **轻量化 `/` 快捷指令** | **今天做（Task 2）** | 纯前端弹层，零后端风险，录屏演示交互顺畅直观。 |
| **`关于我.md` 自动更新展示 `source_quote` 原文** | **今天做（Task 3）** | 后端字段已有，前端直接透出，录屏里一眼证明“可溯源、不瞎编”。 |
| **Web Search / 网页抓取** | **暂缓（结课后做）** | 需外部搜索 Key 与 SSRF 校验，录屏现场若网络抖动会翻车。 |
| **`localStorage` 偏好全迁后端 / 同会话切性格 ACL 大改** | **暂缓（结课后做）** | 涉及跨前后端状态迁移，截止日易引入回归。 |
| **跨轮历史图片重附 / MCP / 多分支树 / 高亮依赖替换** | **暂缓（结课后做）** | 改库或引新依赖，不符合今日稳定封板原则。 |
| **视频 / 生图 / HTML 预览 / 语音** | **不做** | 偏离核心定位，增加安全与调试负担。 |

## Review Focus

- **备份导出安全性与一致性**：使用 SQLite `backup()` API 生成热一致性快照（绝不直接拷贝正在写的 WAL `.db` 文件造成损坏），跳过 `*.tmp`/锁文件，导出流响应头设 `Cache-Control: no-store` 且路径校验防止穿越。
- **备份文件泄露警示**：UI 按钮旁明确提示备份 ZIP 含明文 API Key 与个人记忆，妥善私密保存，不上传网盘/GitHub。
- **`/` 快捷指令误触发**：仅在输入框开头为 `/`（如 `/` 或 `/总结`）且非中文输入法组合态（`!isComposing`）时弹出，按 `Esc` 关闭，不影响正常粘贴路径（如 `/api/health`）与正文发送。
- **`source_quote` 为空或超长**：旧记录或手动笔记可能无 `source_quote`，必须优雅隐藏不显示空引号；超长原话支持 `line-clamp` 或折叠避免撑破消息流。
- **报告数据与截图真实性**：报告中硬件（i7-13700H / 15.6 GB RAM / RTX 4060 Laptop / Windows 11 26300）、软件（Python 3.14.3 / Node v22.19.0 / npm 11.19.0）与实验指标全部读取本机与 `ml_experiments/reports/*.json` 原文，个人姓名/学号/班级/专业留明显填空位，绝不捏造。

---

### Task 1: 整库一键备份导出（ZIP 快照）

**Files:**
- Create: `backend/routers/backup.py`
- Modify: `backend/routers/api.py`（注册路由）
- Modify: `frontend/src/api.ts`（增加 `downloadBackup()`）
- Modify: `frontend/src/components/settings/ModelSettingsModal.tsx`（或现有设置弹窗底部放置“导出本地备份 ZIP”按钮及含密钥提示，派发前先确认具体组件名）
- Test: `backend/tests/test_backup_export.py`

**Interfaces:**
- Produces: `GET /api/backup/export` → `application/zip`，文件名 `memorychat-backup-YYYYMMDD-HHMMSS.zip`，内含：
  - `memorychat.db`（通过 `sqlite3.Connection.backup()` 生成的一致性快照）
  - `attachments/`（若存在 `attachments.db` 与图片文件，同样以 `backup()` 快照 `attachments.db` 并打包有效图片文件）
  - `manifest.json`（含 `exported_at`、`db_user_version`、`attachment_count`、不含任何 API Key）
- Headers: `Content-Disposition: attachment; filename="..."`, `Cache-Control: no-store`, `X-Content-Type-Options: nosniff`。

- [ ] **Step 1:** 写单测 `backend/tests/test_backup_export.py`，断言返回 200、`application/zip`、解压后可打开 `memorychat.db` 且 `PRAGMA user_version == 3`、包含 `attachments.db` 与图片字节一致、`manifest.json` 不含明文 `api_key`、无附件目录时仍正常导出。
- [ ] **Step 2:** 实现 `backend/routers/backup.py`（临时目录用完即清理 `TemporaryDirectory`，严禁写入仓库目录；使用 `sqlite3.connect(...).backup(...)` 保证 WAL 一致性）并在 `backend/routers/api.py` 挂载。
- [ ] **Step 3:** 在前端设置弹窗增加「导出本地备份（ZIP）」按钮与一句私密提示（“含个人记忆与 API Key，请妥善保存”），调用触发浏览器下载并显示成功/失败轻提示。
- [ ] **Step 4:** 验证：`python -B -m pytest backend/tests/test_backup_export.py -q` 与 `cd frontend && npx tsc --noEmit && npx vitest run src/__tests__/ModelSettings.test.tsx`。

---

### Task 2: 轻量化 `/` 快捷指令弹层

**Files:**
- Create: `frontend/src/slashCommands.ts`（定义 6 条高实用默认模板：`/复盘`、`/审查`、`/拆解`、`/对比`、`/树洞`、`/总结`）
- Modify: `frontend/src/components/chat/ChatComposer.tsx`
- Test: `frontend/src/__tests__/SlashCommands.test.tsx`

**Interfaces:**
- Produces: `SlashCommand = { id: string; trigger: string; label: string; description: string; template: string }` 与纯前端过滤逻辑。
- Behavior: 仅当 `draft` 以 `/` 开头且不含空白字符（如 `/`, `/复`）、且 `!composing` 时显示简洁键盘可选列表（`ArrowUp`/`ArrowDown`/`Enter`/`Tab` 选中填入模板，`Esc` 关闭）；选中后仅填入输入框，**不自动发送**，让用户补充上下文。

- [ ] **Step 1:** 写单测覆盖：开头 `/` 弹出、关键词过滤、方向键+Enter 插入模板不自动发送、Esc 关闭、非开头 `/api/health` 不误弹、输入法组合态不劫持 Enter。
- [ ] **Step 2:** 实现 `slashCommands.ts` 与 `ChatComposer.tsx` 弹层集成（复用现有 Tailwind token，无渐变花哨样式）。
- [ ] **Step 3:** 验证：`cd frontend && npx tsc --noEmit && npx vitest run src/__tests__/SlashCommands.test.tsx`。

---

### Task 3: `关于我.md` 自动更新透出 `source_quote` 原文溯源

**Files:**
- Modify: `frontend/src/components/chat/MessageRow.tsx`（自动更新轻回执条内新增可选原话展示）
- Modify: `frontend/src/components/memory/SpaceNotebookTab.tsx`（核对卡片是否已显示 `source_quote`，缺则补充折叠/小字原文引用，先检查实际文件名再改）
- Test: `frontend/src/__tests__/MessageActionsAndReasoning.test.tsx`（或补充 2 条断言）

**Interfaces:**
- Consumes: 现有 `NoteSection.source_quote` 字段（后端已返回，无需改后端接口或 DB）。
- Behavior: 当 `note.source_quote?.trim()` 非空时，在自动更新轻回执与 `关于我.md` 维度卡片中以浅色引号小字展示（如 `原话：“……”`），超过 2 行时可点击展开或 `title` 查看全文；为空时完全不渲染。

- [ ] **Step 1:** 先检查 `frontend/src/types.ts` 与 `SpaceNotebookTab.tsx` 中 `source_quote` 现有字段名与渲染情况，避免重复显示。
- [ ] **Step 2:** 最小改动补齐展示，补充单测验证“有原话时可见、无原话时不渲染空引号”。
- [ ] **Step 3:** 验证：`cd frontend && npx tsc --noEmit && npx vitest run src/__tests__/MessageActionsAndReasoning.test.tsx src/__tests__/SpaceNotebook.test.tsx`。

---

### Task 4: 生成《计算机应用综合实习报告》（`.docx` + `.md` 同源）

**Files:**
- Create: `docs/report/计算机应用综合实习报告_MemoryChat.md`（Markdown 正本，方便查阅与版本留档）
- Create: `docs/report/计算机应用综合实习报告_MemoryChat.docx`（按学院 6 页模板排版的 Word 成稿，可直接填写封面个人信息并导出 PDF）
- Create: `docs/report/build_report_docx.py`（可复现构建脚本，读取 `ml_experiments/reports/*.json` 与真实图表 PNG，确保报告中每一组数字可溯源）

**Content Mapping（严格对应 PDF 模板目录 + 教师评分表 8 项勾选项）：**
- **封面**：题目建议《基于大小模型协同的透明长期记忆对话系统 MemoryChat 的设计与实现》，指导老师 `梁 云`，提交时间 `2026 年 12 月 20 日`，班级/姓名/学号留 `[待填写]`。
- **评分表页**：学院 `数学与信息学院`，勾选 `☑综合性`，填写实在、具体的「自我评价」。
- **一、系统程序分析**：1.1 需求分析、1.2 可行性分析、1.3.1 硬件（真实 i7-13700H / 15.6GB / RTX 4060 / Win11）、1.3.2 软件（精确版本号）。
- **二、系统设计与实现**：2.1 系统整体框架（Mermaid/Matplotlib 导出高清架构图嵌入 docx）、2.2 核心模块（`MemoryGate LR/RBT3`、`bge-small-zh-v1.5 + FTS5 RRF`、`ContextBuilder` KV 缓存动静分离、`TurnOrganizer` 静默学习与 `关于我.md`、多模态附件隔离、**算法注释规范与完整 REST/SSE 核心接口参数表**）。
- **三、功能展示与大小模型对比评测**（直击任务书核心要求！）：
  - 3.1 系统主要功能与界面展示（嵌入已有实机验收截图 + 说明）
  - 3.2 透明自演化 `关于我.md`、多性格维度隔离与去 AI 味语气预设
  - 3.3 大模型与小模型对比分析（嵌入 `ml_experiments/reports/charts/*.png` 四张真图 + **大模型 vs 小模型优势与不足对比表**，引用 `metrics_report.json`、`lr_training_summary.json`、`rbt3_training_summary.json`、`space_synergy_regression.json` 精确数值）
- **四、总结**：工程收获、踩坑复盘（如概率分裂死区、KV 缓存 0%→97.72%、SSE 密钥回显拦截）、局限与后续演进。
- **附录 1——录制视频**：填写视频文件名规范、时长（10–12 分钟）、分段索引表。
- **附录 2——源代码**：仓库目录树 + 核心文件清单与关键代码摘录。

- [ ] **Step 1:** 读取 4 个 JSON 报告与 `docs/06-实机养号与记忆系统评测报告.md` 提取精确数值，绝不手动估写。
- [ ] **Step 2:** 编写 Markdown 正本与 `build_report_docx.py`（中文字体宋体/微软雅黑，标题层级、三线表、图题表题、页眉页脚、无错位），生成 `.docx`。
- [ ] **Step 3:** 用 LibreOffice / `pypdf` 或渲染预览检查 `.docx` 页数、图片清晰度、表格不越界、无乱码/无占位遗漏（仅保留个人姓名/学号/班级/专业填空）。

---

### Task 5: 录屏演示方案 + 11 分钟逐段口播稿 + 核心代码讲解手册

**Files:**
- Create: `docs/report/录屏演示方案与核心代码讲解稿.md`

**Contents（严格卡死任务书红线）：**
1. **硬性规范核对表**：时长 **7–14 分钟**（目标 **11 分钟**，绝不擦边）；**录屏方式**（OBS Studio 推荐设置：1080p 30fps、桌面画面 + 麦克风 + 右下角摄像头小窗个人头像）；**运行环境展示**（展示已安装好的环境与版本，不录安装过程）；**打包命名**（`学号姓名`，中间无任何符号，今日 `2026.12.20` 截止）。
2. **11 分钟黄金分镜与口播逐字稿**：
   - `0:00–1:00` 开场 + 已装运行环境与启动演示（`python --version`、`node --version`、`requirements.txt`、前后端已运行状态）
   - `1:00–2:30` 系统架构总览（1 张图讲清「大模型主聊 + 本地双小模型门控/检索 + `关于我.md`」分工）
   - `2:30–5:30` 实机功能演示（多模型接入 → 聊一句自动更新 `关于我.md` 并看 `source_quote` 原话 → 切性格/隐藏维度/去 AI 味语气 → 图片对话 + 编辑重发/思考折叠卡/`/` 快捷指令 → 一键备份导出）
   - `5:30–9:30` **核心代码讲解（只讲 5 个核心模块，不逐行念！）**：
     1. `backend/memory/gate_service.py`（双后端 `LR`/`RBT3`、第三人称防污染、短确认拼接与概率分裂修复）
     2. `backend/memory/hybrid_index.py`（`FTS5` + `bge-small-zh-v1.5` + RRF 混合检索）
     3. `backend/memory/context_builder.py`（KV 缓存动静分离：`0% → 97.72%`）
     4. `backend/memory/turn_organizer.py` + `backend/db/repos/conversations_repo.py`（静默学习、原地合并与删消息事务级联撤回）
     5. `backend/routers/chat.py` + `frontend/src/store/slices/conversationSlice.ts`（SSE 流式 `reasoning_delta`、编辑重发附件复用与粘性滚动）
   - `9:30–10:40` 大小模型评测对比图表解读（4 张图总结优势与不足）
   - `10:40–11:20` 总结与收尾
3. **老师抽检当面答辩高频 Q&A（10 题速记）**：为什么不直接用 Chroma/向量库？为什么同时做 LR 和 RBT3？怎么证明不是调个 API 套壳？如何防 API Key 泄露？等等。
4. **录后必查 6 项清单**：音量、画质、小窗头像清晰、无杂音、总时长落在 `07:30–13:30`、文件命名 `学号姓名` 无符号。

---

### Task 6: 最终验收与打包检查

- [ ] 主代理审查全部代码 `git diff`（若做 Task 1–3）与报告生成脚本输出，确认 `PRAGMA user_version = 3` 未变。
- [ ] 运行全量回归（排除受负载影响的非本次改动压测项并如实记录）：`backend/tests`、`frontend` `tsc --noEmit` / `vitest` / `npm run build`。
- [ ] 启服务做一次快速浏览器验收（备份导出按钮、`source_quote` 展示、`/` 快捷指令），确认 0 console error。
- [ ] 提交代码并推送至 `origin/main`（使用代理 `-c http.proxy=http://127.0.0.1:7897 -c https.proxy=http://127.0.0.1:7897`），输出最终提交包核对表。

## 推荐执行顺序（最稳省时）

1. **先确认执行范围与 GPT 通道**（下方提问）：建议 **Task 1–3 全做 + Task 4–5 必做**（Task 1–3 总量很小，做完演示效果更好）。
2. 若走 **GPT（Codex）执行**：我立即输出（或通过重连后的 `agy-codex` 并发派发）Task 1–3 与 Task 4–5 的精确 Prompt 包；你/GPT 完成后，Gemini **只做审查、跑测、截图验收和微调修正**，最大化节省 Gemini 额度。
