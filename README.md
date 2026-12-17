# MemoryChat

**本地优先、透明可控、带本地双小模型门控与混合检索的个人 AI 记忆聊天客户端。**

MemoryChat 将云端/本地大模型的对话能力与本机私有长期记忆系统结合：你可以在日常对话中让 AI 自动提炼并演化一份可读、可改、可一键撤销的 **`关于我.md`** 个人画像，自由创建多个 **AI 性格与看法**（并按性格控制允许读取哪些记忆维度），同时依托本地 **`bge-small-zh-v1.5`** 语义向量与 **`MemoryGate (LR / RBT3)`** 记忆门控，实现低延迟离线混合召回、长轮经历压缩、参考资料分块挂载，以及高达 **97.72%** 的多轮 KV 前缀缓存命中率。

---

## 核心特性

- **自动学习且完全透明的 `关于我.md`**：
  - 对话结束后由本地门控 + 后台 `TurnOrganizer` 自动提炼长期偏好、技术栈、沟通习惯、情绪边界与决策原则，附带逐字原文溯源（`source_quote`）。
  - 同主题变化自动原地合并演化（`v1 → v2/v3`），支持大屏阅读器、全文 Markdown 增量编辑、一键撤销与导出 `.md`。
  - 双层防污染（本地门控第三人称/自述边界过滤 + 整理器抗污染提示词），100% 拦断室友/同事/朋友干扰、一次性流水账与假设脑洞。
- **多性格视角、全性格可编辑与可勾选「去 AI 味」语气预设**：
  - 内置与自定义性格（理性编程搭档、温柔树洞朋友、毒舌参谋、理工男、树洞、ENTJ 巨蟹座等）**全部支持编辑名称、描述与按性格开关可见记忆维度**（`excluded_note_ids`），内置性格支持一键「恢复默认」。
  - 输入区内置独立正交的「语气」胶囊（**原味 + 活人口语 / 极简直给 / 松弛损友 / 温和贴心 / 犀利短评**，支持勾选切换、编辑任意语气提示词、一键恢复默认与新建自定义语气），直入稳定系统前缀，不破坏 KV 缓存，实测将 DeepSeek 默认长篇模板味从 `778 字 / 16 次 AI 腔命中` 压降至 `99 字 / 0 命中`。
  - 支持单会话「本次不学习」无痕模式（不读取、不提炼个人记忆，聊天记录仍本地留存，且仍支持语气预设）。
- **本地双小模型协同 + 无外部向量库**：
  - **语义嵌入（`bge-small-zh-v1.5`）**：纯 PyTorch CPU 推理 + NumPy 内存矩阵，与 SQLite `FTS5` 融合做 RRF 混合检索，10,000 条 512 维向量热态端到端检索 P95 `< 80 ms`，并支持对报错码/端口号自动回捞原话。
  - **记忆门控（`MemoryGate`）**：内置 TF-IDF 逻辑回归（`lr`）与微调 3 层中文 BERT（`rbt3`）双后端（含短确认上文拼接、第三人称子句过滤与概率分裂死区修复），过滤闲聊省去无效大模型整理开销。
  - **长轮经历压缩与参考资料挂载**：≤700 字短轮零成本原话摘录，>700 字自动压缩归档；支持上传 Markdown/文本参考资料分块检索，停用/删除后立刻撤回引用且防止复述污染。
- **KV 前缀缓存与后端热缓存优化**：
  - 稳定系统前缀（基础指令 + 技能清单 + 人设 + `关于我.md` + 滚动摘要）与每轮动态召回（`<turn_recall>` 后置）彻底分离，在 DeepSeek 实机多轮对话中将 KV Prefix Cache 命中率从 **0.0% 提升至 97.72%**。
  - `关于我.md` 按 `note_revision` 进程内热缓存 + BGE 查询向量 LRU 缓存，`build_context` 热态提速 **3.34×**。
- **Gemini 网页端风格多模态图片对话**：
  - 输入区配备圆润 `+` 菜单（整合「上传图片」与「添加参考资料」直达入口），支持点击多选（最多 4 张）、**Ctrl+V 粘贴截图**、**拖拽上传**、前端 Canvas 大图压缩与 64×64 圆角缩略图条，支持纯发图或图文混发。
  - 用户图片以 Gemini 风格独立右对齐展示在文字气泡上方（单图大圆角卡片 / 2–4 图紧凑双列网格），点击任意用户图或 AI 回复中的安全 Markdown 图片均弹出原生 `<dialog>` 暗色毛玻璃全屏灯箱（支持左右切换、下载原图、点击背景或 Esc 关闭）。
  - 图片二进制与元数据隔离存于 `backend/data/attachments/`（独立 `attachments.db`，**主库 `memorychat.db` 保持 `schema v3` 不变**），魔数字节头强校验 `PNG/JPEG/WebP/GIF` 与 8 MB 上限，删会话自动级联清理磁盘文件；纯文本模型收到图片时优雅降级为中文提示，无痕模式绝不写入记忆。
- **流畅的日常对话体验与思考过程展示**：
  - 流式输出采用**粘性底部滚动**（用户上滑阅读历史时不被拽回，底部居中浮现「回到底部」按钮；发送新一轮或切会话自动贴底），并对 `MessageRow` 与 `MarkdownRenderer` 做 `React.memo` 记忆化，避免历史消息随流式增量重复渲染。
  - 支持**编辑用户消息并重发**（截断后续轮次并解绑复用原图附件，无需重新上传）、**重新生成助手回复**、**失败/中止消息一键重试**（含空正文失败回复）、以及**单条消息二次确认删除**（后端事务同步撤回关联经历、派生自动笔记与过期滚动摘要）。
  - 实时透传推理模型的 `reasoning_delta`（保留密钥回显 fail-closed 拦截且不落库、不混入正文与下一轮上下文），前端以原生 `<details>` 折叠卡展示「思考中…」/「已思考（N 字）」（思考时自动展开、正文到达后自动收起并尊重手动切换）。
- **极速多模型接入与本地隐私红线**：
  - 内置 DeepSeek、OpenAI、智谱、Ollama 与兼容中转站快捷模板，支持裸域名自动回退 `/v1`、实时请求路径预览、一键获取模型与不落盘实测回复。
  - 固定本地整理模型绝不静默转投云端；API Key 仅存于本地 SQLite（绝不写入浏览器 `localStorage`、不进入 422 报错与日志、不在流中回显）。

---

## 系统架构

```mermaid
flowchart TB
  UI["React + TypeScript + Vite 前端<br/>多性格侧栏 · 流式对话 · 关于我.md / 过往片段 / 参考资料抽屉"]
  API["FastAPI 后端 (/api/chat/stream SSE)"]
  CB["ContextBuilder<br/>稳定前缀(关于我.md 热缓存) + 动态 turn_recall 后置"]
  HYB["SpaceHybridIndex<br/>SQLite FTS5 + 本地 bge-small-zh-v1.5 混合 RRF"]
  LLM["主聊天模型 (DeepSeek / OpenAI 兼容 / Ollama)<br/>KV 前缀缓存命中 97.72% · 工具循环(max_steps=5)"]
  GATE["本地 MemoryGate (LR / RBT3)<br/>第三人称/自述边界过滤 · 概率分裂死区保护"]
  ORG["TurnOrganizer 后台有界队列<br/>短轮直摘 / 长轮压缩 / 关于我.md 原地增改 / 滚动摘要"]
  DB[("SQLite v3 (WAL)<br/>conversations · messages · note_sections · episodes · documents · recall_fts")]

  UI <-->|SSE / REST| API
  API --> CB
  CB <--> HYB
  CB --> LLM
  API --> LLM
  LLM -->|done 后异步提交| GATE
  GATE -->|non-skip| ORG
  GATE -->|skip 省去 LLM 调用| DB
  ORG <--> HYB
  ORG --> DB
  CB <--> DB
```

---

## 快速启动（Windows 一键部署 & 手动启动）

### 方式一：一键启动脚本（推荐）

双击仓库根目录的 `start-local.bat`，或在 PowerShell 执行：

```powershell
.\start-local.ps1
```

脚本会自动启动后端（`http://127.0.0.1:8000`）、等待 `/api/health` 健康检查通过、启动前端（`http://127.0.0.1:5173`）并打开浏览器。

### 方式二：分终端手动启动

环境要求：**Python 3.11+**、**Node.js 18+**。建议在虚拟环境中安装依赖。

```powershell
# 终端 1：启动后端（可选设置 MEMORYCHAT_GATE_BACKEND=rbt3 启用 3 层 BERT 门控）
cd backend
python -m pip install -r requirements.txt
# 如需本地 BGE 语义向量与 RBT3 门控，另装 PyTorch CPU：
# python -m pip install -r requirements-bge.txt
$env:MEMORYCHAT_GATE_BACKEND = "rbt3"   # 默认 lr；可按需切换为 rbt3
python -B -m uvicorn main:app --host 127.0.0.1 --port 8000
```

```powershell
# 终端 2：启动前端
cd frontend
npm ci
npm run dev -- --host 127.0.0.1 --port 5173
```

打开 `http://127.0.0.1:5173`，点击侧栏「模型与密钥」或首页引导填入服务商地址与 Key，点「获取模型」选定模型并保存即可开始对话。

### 隐私与隔离试用提示

- 默认数据目录为 `backend/data/`（已被 `.gitignore` 忽略，**切勿提交含真实密钥的 `.db` 文件**）。
- 若想使用全新空白库试用，可在启动后端前指定 `MEMORYCHAT_DB_PATH`：
  ```powershell
  $env:MEMORYCHAT_DB_PATH = Join-Path (Get-Location) ("data/try-" + [guid]::NewGuid() + ".db")
  ```
- 若需从旧版库升级到 `schema v3`，请使用离线工具 `backend/db/upgrade.py` 指定原库与备份路径。本应用面向个人本机使用，不建议将开发端口直接暴露公网。

---

## 实验评测与自动化验证

### 1. 自动化测试与验证

```powershell
# 后端全量测试（含消息删除/截断/推理流、多模态附件、KV 缓存稳定性、门控与安全隔离）
python -B -m pytest backend/tests ml_experiments/tests -q   # 331/332 passed（1 项未改动万级向量 P95 门禁受宿主机负载影响为 270.12 ms > 150 ms）

# 前端类型检查、单测与生产构建
cd frontend
npx tsc --noEmit                                          # 0 errors
npx vitest run --minWorkers=1 --maxWorkers=3              # 10 files, 86 passed
npm run build                                             # Vite production build 0 errors
```

### 2. 课设双路实证结果

- **离线同协议消融与回归（`ml_experiments/`）**：
  - 500 测试集 / 115 难负例零泄漏对比：规则基线 Macro-F1 `0.8668`（难负例 `70.4%`）vs `MemoryGate-LR` `0.9576`（难负例 `98.3%`，CPU P50 `2.85 ms`）vs 微调 `RBT3` `0.9315`（难负例 `91.3%`，CPU P50 `8.56 ms`）。
  - 40 组空间协同回归：`100%` 召回命中、`100%` 跨空间零串扰、`100%` 无依据零误召回、`57.5%` 整理 LLM 省流（`40/40` 严格通过）。
  - 4 张 300 DPI 高清论文/答辩图表位于 `ml_experiments/reports/charts/`。
- **65+ 轮真机多模态养号、性格编辑与维度隔离盲测（[详细报告](docs/06-实机养号与记忆系统评测报告.md)）**：
  - 0 手改 `.md` 纯图文与多轮对话自然养出 `关于我.md` `v19`（12 个核心维度 + 多处原地合并演化，含图文对话自发提炼的 UI 审美与运动作息维度），对抗噪音（混合/纯第三人称、流水账、假设题、纯发图闲聊）**100% 零污染**；
  - 3 个自定义性格在全新空白会话盲测中精准命中全部约束且风格分化鲜明；修复跨会话过往片段绕过 `excluded_note_ids` 的深层隔离漏洞后，技术/生活双半维度盲测实现 **0/26 禁词泄漏（100% 隔离）+ 单维度动态解锁瞬时生效**；
  - 实测 DeepSeek 多轮 KV 前缀缓存命中率 **0.0% → 97.72%**。

---

## 目录结构与文档索引

```text
MemoryChat/
├── backend/              # FastAPI 后端（agent / db / jobs / llm / memory / ml / routers / tests）
├── frontend/             # React + TypeScript + Vite + Tailwind v4 前端（store / components / __tests__）
├── skills/               # 渐进式披露技能文件（onboarding / project-review / study-plan）
├── ml_experiments/       # 门控训练脚本、DuLeMon / 空间协同离线评测与 300 DPI 图表
├── docs/                 # 架构设计、交接状态与实机养号评测报告
├── archive/              # 已归档的早期实验室单测
├── start-local.ps1       # Windows PowerShell 一键启动脚本
└── start-local.bat       # Windows 双击一键启动入口
```

- [产品总体设计与分期方案](docs/MemoryChat产品设计与分期开发方案.md)
- [01 · Chat 交互端与多模型接入设计](docs/01-Chat交互端与多模型接入设计.md)
- [02 · 分层个人记忆与存储检索设计](docs/02-分层个人记忆与存储检索设计.md)
- [03 · 记忆小模型联动与评测设计](docs/03-记忆小模型联动与评测设计.md)
- [04 · Agent 循环与 Skill 插件设计](docs/04-Agent循环与Skill插件设计.md)
- [05 · UI/UX 视觉与图形引导设计](docs/05-UIUX视觉与图形引导设计.md)
- [06 · 实机养号、Bug 排查、KV 缓存与记忆系统评测报告](docs/06-实机养号与记忆系统评测报告.md)
- [项目最新交付状态（HANDOFF）](docs/HANDOFF.md)
- [离线评测与复现指南](ml_experiments/README.md)
