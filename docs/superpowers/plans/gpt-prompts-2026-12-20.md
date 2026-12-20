# 2026-12-20 结课冲刺：GPT / Codex 直贴 Prompt 包

> 用途：当前重启后的 Antigravity 会话未挂载 `agy-codex` MCP（无 `call_mcp_tool`），且按规则禁止裸跑 `codex exec`。以下 5 个 Prompt 包可直接并行或按需粘贴给 GPT / Codex 执行；全部完成后回到本会话，由 Gemini 统一做 `git diff` 审查、跑验收与浏览器检查。
>
> 建议隔离方式：Task 1/2/3 可分别开独立 git worktree（或串行执行）；Task 4/5 只新增 `docs/report/` 文件，可与代码任务并行。

---

## Prompt 1：整库一键备份导出（ZIP 快照）

```text
仓库：E:\Projects\02_AI_Apps\MemoryChat（基线 db20b07）
目标：实现「整库一键备份导出（ZIP）」——仅 1 个后端只读 GET 端点 + 前端设置弹窗 1 个导出按钮。

必读锚点：
- backend/routers/api.py
- backend/db/attachments_store.py
- frontend/src/api.ts
- frontend/src/components/ModelSettings.tsx

精确规格：
1. 新增 backend/routers/backup.py，并在 backend/routers/api.py 注册：
   - GET /api/backup/export -> application/zip
   - 文件名：memorychat-backup-YYYYMMDD-HHMMSS.zip
   - 响应头：Content-Disposition: attachment; filename="..."、Cache-Control: no-store、X-Content-Type-Options: nosniff
   - ZIP 内容（使用 tempfile.TemporaryDirectory 临时构建，严禁写入仓库目录；绝不直接复制正在写的 WAL .db 文件，必须用 sqlite3.Connection.backup() 生成热一致性快照）：
     a) memorychat.db（主库一致性快照，保持 PRAGMA user_version = 3）
     b) attachments/attachments.db（若存在）+ attachments/ 下被 attachments.db 引用的有效图片文件（跳过 *.tmp/锁文件并校验 resolve() 边界防路径穿越）
     c) manifest.json（包含 exported_at、db_user_version、attachment_count；严禁写入任何 api_key）
   - 若附件目录或 attachments.db 不存在，仍正常导出主库与 manifest.json。
2. frontend/src/api.ts 新增 downloadBackup()，使用 fetch 获取 Blob 并触发浏览器下载（从 Content-Disposition 解析文件名，失败抛可读中文错误）。
3. frontend/src/components/ModelSettings.tsx 底部合适位置增加「导出本地备份（ZIP）」按钮与一句私密提示：“备份含个人记忆与 API Key，请妥善保存，勿上传公开仓库。”，支持导出中禁用防重复点击及错误/成功反馈。
4. 新增 backend/tests/test_backup_export.py，覆盖：
   - 返回 200 与 application/zip 及安全响应头；
   - 解压后 memorychat.db 可打开且 PRAGMA user_version == 3；
   - 含附件时 attachments.db 与图片字节一致；
   - manifest.json 不含明文 api_key；
   - 无附件目录时仍正常导出。

红线与非目标：
- 不得修改数据库 schema（PRAGMA user_version 保持 3）；不得触碰 backend/data/memorychat.db 与 memorychat.v0.bak.db。
- 零新增 Python / npm 依赖。
- UTF-8 无 BOM + LF；核心逻辑补简洁简体中文注释。
- 不要启动无头浏览器截图。

验收命令：
- PYTHONUTF8=1 python -B -m pytest backend/tests/test_backup_export.py -q
- cd frontend && npx tsc --noEmit && npx vitest run src/__tests__/ModelSettings.test.tsx
完成后汇报：改动文件清单、核心实现点、测试输出与 git diff --stat。
```

---

## Prompt 2：轻量化 `/` 快捷指令弹层

```text
仓库：E:\Projects\02_AI_Apps\MemoryChat（基线 db20b07）
目标：为聊天输入框增加纯前端轻量化 `/` 快捷指令弹层（零后端改动、零新依赖）。

必读锚点：
- frontend/src/components/chat/ChatComposer.tsx
- frontend/src/styles/theme.css

精确规格：
1. 新增 frontend/src/slashCommands.ts：
   - 类型 SlashCommand = { id: string; trigger: string; label: string; description: string; template: string }
   - 内置 6 条高实用模板：
     - /复盘（三段式复盘：按「结论—证据—下一步」帮我复盘下面这件事：\n）
     - /审查（代码审查：请从正确性、边界条件、性能与安全性四个角度审查这段代码：\n）
     - /拆解（任务拆解：请把下面的目标拆解成可执行的小步骤，并标出依赖和风险：\n）
     - /对比（方案对比：请用表格对比下面几个方案的优缺点、适用场景与建议选择：\n）
     - /树洞（情绪树洞：我想先吐个槽，你先听我说、帮我接住情绪，暂时别急着给建议：\n）
     - /总结（要点提炼：请把下面内容浓缩成 3–5 条核心要点和待办项：\n）
   - 导出纯函数 filterSlashCommands(query: string): SlashCommand[]（匹配 trigger/label/description，不区分大小写）。
2. 修改 frontend/src/components/chat/ChatComposer.tsx：
   - 仅当输入框草稿以 `/` 开头、不含空白字符（匹配 /^\/\S*$/）、且非中文输入法组合态（!isComposing）时显示简洁列表弹层（复用现有 --mc-* 颜色变量，无花哨渐变）。
   - 支持 ArrowUp / ArrowDown 切换高亮、Enter / Tab 选中填入模板并聚焦输入框、Esc 关闭弹层。
   - 选中后**仅填入模板，绝不自动发送**。
   - 若用户粘贴或输入正文中间带 `/` 或 `/api/health` 后接空格，不误弹；按 Esc 关闭后同一串字符不反复强制重开（草稿变化时复位）。
3. 新增 frontend/src/__tests__/SlashCommands.test.tsx，覆盖：
   - 开头输入 `/` 弹出全部 6 条；
   - 输入 `/审` 精准过滤；
   - 方向键 + Enter 插入模板且不触发发送请求；
   - Esc 关闭弹层；
   - 非开头路径（如 "帮我查 /api/health"）不弹出；
   - isComposing=true 时 Enter 不劫持选中。

红线与非目标：
- 不改后端、不改数据库、零新增 npm 依赖。
- UTF-8 无 BOM + LF；核心逻辑补简洁简体中文注释。
- 不要启动无头浏览器截图。

验收命令：
- cd frontend && npx tsc --noEmit && npx vitest run src/__tests__/SlashCommands.test.tsx
完成后汇报：改动文件清单、交互逻辑说明、测试输出与 git diff --stat。
```

---

## Prompt 3：`关于我.md` 自动更新透出 `source_quote` 原文溯源

```text
仓库：E:\Projects\02_AI_Apps\MemoryChat（基线 db20b07）
目标：把后端已返回的 `source_quote` 原文溯源字段透出到自动更新轻回执与 `关于我.md` 维度卡片中，直观证明记忆“有据可查、不瞎编”。

必读锚点：
- frontend/src/types.ts（检查 NoteSection.source_quote 字段）
- frontend/src/components/chat/MessageRow.tsx（自动更新 note_updates 轻回执区）
- frontend/src/components/memory/SpaceNotebookTab.tsx
- frontend/src/components/memory/AboutMeReaderModal.tsx
- frontend/src/components/memory/SuggestionsList.tsx（参考现有 `原话：...` 视觉样式）

精确规格：
1. 在 MessageRow.tsx 的 `note_updates` 轻回执条内：
   - 当 `note.source_quote?.trim()` 非空时，在下方或行内新增浅色小字展示 `原话：“${quote}”`（复用 var(--mc-fg-muted)，长句截断/line-clamp-2 并附 `title={quote}`）。
   - 为空或缺失时**完全不渲染**（禁止出现空引号）。
2. 在 SpaceNotebookTab.tsx 与 AboutMeReaderModal.tsx 展示维度卡片处：
   - 先核查是否已渲染 `source_quote`，未渲染则按同样克制样式补充（手动笔记/无原话条目不渲染）；保留现有编辑/撤销/开关/导出交互不变。
3. 在 frontend/src/__tests__/MessageActionsAndReasoning.test.tsx（或 SpaceNotebook.test.tsx）补充断言：
   - 有 `source_quote` 时可见 `原话：` 及原文内容；
   - `source_quote` 为空或未提供时不渲染 `原话：`。

红线与非目标：
- 不改后端、不改数据库、零新增依赖。
- UTF-8 无 BOM + LF。
- 不要启动无头浏览器截图。

验收命令：
- cd frontend && npx tsc --noEmit && npx vitest run src/__tests__/MessageActionsAndReasoning.test.tsx src/__tests__/SpaceNotebook.test.tsx
完成后汇报：改动文件清单、实际补充的组件位置、测试输出与 git diff --stat。
```

---

## Prompt 4：生成《计算机应用综合实习报告》（`.docx` + `.md` 同源）

```text
仓库：E:\Projects\02_AI_Apps\MemoryChat（基线 db20b07）
目标：严格对齐华南农业大学数学与信息学院《计算机应用综合实习报告》模板与《计算机应用综合实习任务书》（今日 2026-12-20 截止），产出可直接提交的 Word 报告与同源 Markdown。

必读锚点（必须读取真实数字，严禁捏造或估写）：
- docs/superpowers/plans/2026-12-20-delivery-and-remaining-features.md
- docs/06-实机养号与记忆系统评测报告.md
- docs/HANDOFF.md
- README.md
- ml_experiments/reports/metrics_report.json
- ml_experiments/reports/lr_training_summary.json
- ml_experiments/reports/rbt3_training_summary.json
- ml_experiments/reports/space_synergy_regression.json
- ml_experiments/reports/charts/*.png（4 张真实评测图）
- backend/routers/*.py（用于生成真实 REST/SSE 核心接口参数表）

交付文件：
1. docs/report/计算机应用综合实习报告_MemoryChat.md
2. docs/report/build_report_docx.py（使用已安装的 python-docx 与 matplotlib 生成高清系统架构图并构建 Word）
3. docs/report/计算机应用综合实习报告_MemoryChat.docx

模板结构与评分点（必须逐项对齐）：
- 封面：题目《基于大小模型协同的透明长期记忆对话系统 MemoryChat 的设计与实现》，指导老师 `梁 云`，提交时间 `2026 年 12 月 20 日`，班级/姓名/学号留 `[待填写]`；华南农业大学 数学与信息学院。
- 评分表页：学院 `数学与信息学院`，勾选 `☑综合性`，填写实在具体的「自我评价」（覆盖功能完成度、算法创新、注释与接口说明、实证评测与独立完成）。
- 目录占位说明（提示用户在 Word 中点击“引用 -> 更新目录”生成准确页码）。
- 一、系统程序分析：1.1 需求分析、1.2 可行性分析、1.3.1 硬件（Microsoft Windows 11 专业版 10.0.26300、13th Gen Intel Core i7-13700H 14核20线程、15.6 GB RAM、NVIDIA GeForce RTX 4060 Laptop GPU）、1.3.2 软件（Python 3.14.3、Node v22.19.0、npm 11.19.0 及实际读取的 FastAPI/React/SQLite/PyTorch 等版本号）。
- 二、系统设计与实现：
  - 2.1 系统整体框架（用 matplotlib/PIL 生成清晰简体中文系统架构图 PNG 并嵌入 Word）
  - 2.2 系统核心模块（MemoryGate 双后端 LR/RBT3 + 短确认拼接/第三人称过滤/概率分裂修复；bge-small-zh-v1.5 + SQLite FTS5 RRF 混合检索；ContextBuilder KV 前缀缓存动静分离与热缓存；TurnOrganizer 静默学习与 `关于我.md` 原话溯源；多模态图片隔离与 P0.1/新增轻增强）
  - 核心 REST/SSE 接口与参数说明表（对应教师评分表“接口参数说明”勾选项）
  - 核心算法与注释规范示例（对应“算法注释说明”勾选项）
- 三、功能展示与大小模型对比评测：
  - 3.1 系统主要功能与界面说明（预留清晰实机截图框，或仅引用仓库内已存在且核实过的截图，绝不编造图片）
  - 3.2 透明自演化 `关于我.md`、多性格维度隔离与去 AI 味正交语气预设
  - 3.3 大模型与小模型对比分析（必须嵌入 4 张真实评测图 `01_gate_confusion_matrix.png` ~ `04_synergy_cost_and_accuracy.png`，并给出**大模型 vs 小模型各自效果、优势和不足对比表**，全部数值从 4 个 JSON 原文读取并核对）
- 四、总结：实习收获、关键问题排查复盘（KV 缓存 0%→97.72%、RBT3 概率分裂死区、SSE 密钥回显 fail-closed 拦截、P0 维度隔离泄漏等）、不足与后续演进。
- 附录 1——录制视频（文件名规范、目标时长 10–12 分钟、分段索引表）
- 附录 2——源代码（精简目录树 + 核心模块职责与关键代码摘录）

排版要求：
- 统一中文字体（如 Microsoft YaHei / SimSun 兼顾 Windows Word 显示），设置 w:eastAsia 字体属性避免回退乱码；三线表风格清晰；图题/表题编号一致；图片宽度不超过版心；UTF-8 无 BOM + LF 保存 `.md` 与 `.py`。
- 完成后运行 `python -B docs/report/build_report_docx.py` 并用 `python-docx` 自检段落数、表格数、嵌入图片数与零残留占位错误（除个人信息 `[待填写]` 外）。
```

---

## Prompt 5：录屏演示方案 + 11 分钟逐段口播稿 + 核心代码讲解手册

```text
仓库：E:\Projects\02_AI_Apps\MemoryChat（基线 db20b07）
目标：基于真实仓库代码与评测数据，撰写可直接照着录屏、答辩的演示与讲解手册。

必读锚点：
- docs/superpowers/plans/2026-12-20-delivery-and-remaining-features.md
- backend/memory/gate_service.py
- backend/memory/hybrid_index.py
- backend/memory/context_builder.py
- backend/memory/turn_organizer.py
- backend/db/repos/conversations_repo.py
- backend/routers/chat.py
- frontend/src/store/slices/conversationSlice.ts
- frontend/src/components/chat/MessageRow.tsx
- docs/06-实机养号与记忆系统评测报告.md
- ml_experiments/reports/metrics_report.json

交付文件：
- docs/report/录屏演示方案与核心代码讲解稿.md

必须包含 4 大板块：
1. 任务书硬性合规检查表：
   - 录屏方式（OBS Studio 推荐分辨率 1080p 30fps、桌面采集 + 麦克风 + 右下角摄像头小窗个人头像设置步骤）
   - 运行环境展示要点（**展示已安装好的环境与版本，不是录安装过程！**附可复制终端命令）
   - 时长红线：**最短 7 分钟，最长 14 分钟**（本文按 **11 分钟** 黄金节奏设计）
   - 打包命名红线：**`学号姓名`**（中间不加任何符号，如 `202325310102李白`），截止时间 **2026.12.20**
   - 录后回放必查 6 项（声音大小、画质清晰、画面大小、小窗头像、无杂音、时长安全区）
2. 11 分钟黄金分镜与口播逐字稿（标注时间戳、屏幕操作动作、口播词）：
   - 0:00–1:00 开场 + 已装环境与启动状态展示
   - 1:00–2:30 系统整体架构与大小模型分工（讲清楚为什么不是调 API 套壳）
   - 2:30–5:30 实机功能演示（多模型接入 → 对话自动更新 `关于我.md` 并看 `source_quote` 原话 → 切性格/隐藏维度/去 AI 味语气 → 图片对话 + 编辑重发/思考折叠卡/`/` 快捷指令 → 一键备份导出）
   - 5:30–9:30 **核心代码讲解（老师允许只讲核心，不逐行全讲！）**：
     逐一指明具体**文件名 + 函数名 + 大致行号 + 1 分钟以内白话口播词**（读真实代码确认准确行号！）：
     a) `backend/memory/gate_service.py`（双后端 LR/RBT3、短确认拼接、第三人称过滤、概率分裂死区修复）
     b) `backend/memory/hybrid_index.py`（FTS5 + 本地 bge-small-zh-v1.5 + RRF 融合）
     c) `backend/memory/context_builder.py`（KV 缓存动静分离：`0% → 97.72%` 与热缓存）
     d) `backend/memory/turn_organizer.py` + `backend/db/repos/conversations_repo.py`（静默学习、`source_quote` 回切、删除消息级联撤回）
     e) `backend/routers/chat.py` + `frontend/src/store/slices/conversationSlice.ts`（SSE 流式 `reasoning_delta`、编辑重发附件复用）
   - 9:30–10:40 大小模型评测对比与优势不足（结合 4 张图表）
   - 10:40–11:20 总结与收尾
3. 老师抽检实验室当面答辩高频 Q&A（10 题精简速记，覆盖原理、指标、创新点、安全性、边界与失败案例）
4. 录屏前预置演示脚本与防翻车清单（提前准备好的测试对话、关闭消息弹窗通知、确认 API 余额与代理状态）。

红线：行号与函数名必须基于仓库真实代码读取核实，不得凭印象瞎写；UTF-8 无 BOM + LF。
```
