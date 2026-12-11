# MemoryChat P1 审计收口与 Gemini 风格多模态图片对话设计规格

> **日期**：2026-12-11  
> **状态**：已确认核心方案（方案 1 + 全部 6 项 P1 + Gemini 风格多模态图片 + 滚动摘要并发保护），待按执行计划落地  
> **适用范围**：单机本地个人 AI 对话与《计算机应用综合实习》课设演示（零新增第三方 Python/npm 依赖，不改动主库 `memorychat.db` v3 Schema）

---

## 1. 背景与目标

基于主审与 Astra (`axon/gpt-6.2-astra`) 的全仓双模型对抗式交叉审查，本项目核心记忆闭环与 UI 已跑通，但存在 **6 项已核实的 P1 收口缺陷**与 **1 项滚动摘要并发/长度隐患**；同时用户希望在前端与后端补齐**多模态图片对话能力**（适配支持视觉的 OpenAI 兼容模型/中转站，并优雅兜底纯文本模型），图片交互与展示体验全面对标 **Gemini 网页端 Chat**。

### 核心目标
1. **完成全部 6 项 P1 审计收口 + 滚动摘要保护**：消除重试模式丢失、跨空间旧工具泄漏、显式记住被第三人称提前截断、SQLite 偶发锁表、失效遗留脚本与前端计数滞后，并加固滚动摘要并发游标与长度预算。
2. **打通端到端多模态图片对话**：
   - 前端支持点击 `+` 菜单选图、**Ctrl+V 粘贴截图**、**拖拽图片到输入框**、纯发图/图文混发、缩略图预览与删除、前端智能压缩。
   - 消息流采用 **Gemini 网页端视觉语言**：用户图片独立右对齐展示在文字气泡上方（单图大圆角卡片，2–4 图紧凑双列网格），点击任意图片（含 AI 回复 Markdown 图片）弹出原生 `<dialog>` 深色毛玻璃全屏灯箱。
   - `+` 菜单同时整合「上传图片」与「添加参考资料（直达右侧抽屉『参考资料』Tab）」，替代原有的灰色禁用附件按钮。
3. **零破坏持久化与隐私边界**：
   - 图片落盘本地 `backend/data/attachments/`，元数据存入同目录独立轻量库 `attachments.db`，**主库 `memorychat.db` 保持 `v3` 一行不动**，已养好的 `关于我.md v15` 与全部历史记录零风险保留。
   - 无痕模式不学习、不入记忆；正常模式纯发图不拿空文本污染 `关于我.md`；删除会话级联清理磁盘图片文件。

### 非目标与反目标（Non-Goals / Anti-Goals）
- **不升级主库 SQLite Schema（v3 → v4）**，不触发离线迁移流程，避免破坏现有 `memorychat.db` 与既有 v3 迁移契约测试。
- **不引入新第三方依赖**（后端不装 `python-multipart` / `Pillow`，前端不装第三方灯箱或压缩库；后端用 JSON Base64 + 魔数字节头校验，前端用浏览器原生 Canvas / `<dialog>`）。
- **不回退方案 B 的单主空间前端交互**（继续保持左侧「AI 性格与看法」+ 单一 `关于我.md` 主空间）。
- **不做客户端 DNS Pinning**（防止误杀本地代理 Fake-IP 与中转站域名）。
- **不发送未授权图片到第三方或跨会话越权读取**：严格校验 `attachment_id` 格式、会话归属与图片魔数字节。

---

## 2. 架构选型与权衡（Approaches）

### 图片持久化方案对比
1. **方案 1（已采纳）：本地附件目录 + 独立轻量索引 `attachments.db`**
   - 图片二进制写入 `<db_dir>/attachments/<conv_id>/<att_id>.<ext>`，元数据存在 `<db_dir>/attachments/attachments.db`（WAL + `busy_timeout=15000`）。
   - **优势**：主库 `memorychat.db` 保持 `v3` 零改动，开机即用、刷新重启历史图片完整保留；测试自动隔离到 `tmp_path/attachments`；删除会话联动清理目录。
   - **权衡**：附件元数据与主库分为两个本地 SQLite 文件（单机个人场景下完全可控，通过会话删除钩子和孤儿清理保障一致性）。
2. **方案 2（未采纳）：主库离线升级 `v3 → v4`**
   - 需在 `messages` 加列并走 `python -m db.upgrade` 离线升级，牵动既有 `memorychat.db` 与迁移测试，收益不足以抵消答辩前改动主库契约的风险。
3. **方案 3（未采纳）：纯内存不落盘**
   - 刷新后历史图片消失，不符合完整产品与课设演示体验。

---

## 3. 详细设计规格

### 3.1 P1 审计收口与滚动摘要保护（Workstream 1）

| 编号 | 模块 | 精确改动点 | 验收行为 |
| :--- | :--- | :--- | :--- |
| **P1-1** | `episodes_repo.py`、`chat.py`、`organizer_queue.py` | 在 `model_binding_json` 白名单新增 `auto_apply_notes`（`"true"`/`"false"`）；`chat.py` 建 episode 时写入；`OrganizerQueue._Job.group` 按该标记分组并在 `_run_batch` 透传给 `organize_batch(..., auto_apply_notes=...)` | 方案 B 轮次失败后点击「重试/整理一下」，仍自动更新「关于我.md」而非落入旧建议列表 |
| **P1-2** | `tools.py`、`chat.py` | `_memory_search` 按 `ctx.conversation_id` 解析所属 `space_id` 与 `allow_cross_session_recall`，过滤 `injectable_memories` 与 `trusted_summaries`；`chat.py` 在 `auto_mode or (space is not None and not space.allow_cross_session_recall)` 时禁用旧记忆工具 | 非跨会话空间及跨空间调用旧工具均零泄漏，同时 `coding` 空间既有旧工具单测继续 100% 通过 |
| **P1-3** | `gate_service.py` | 第三人称过滤分支提取自述子句 `clauses` 后，若整句含显式记住（`explicit_remember` 或 `_EXPLICIT_RE`）且剥离前缀后存在有效自述子句（长度 ≥ 2），直接返回 `explicit-rule`（`label="profile"`, `bypassed=True`）；纯他人语句（如「请记住我室友喜欢 Java」）`clauses` 为空，仍返回 `skip` | 混合句「请记住我有个室友叫小王，我平时用 Python」稳定放行；纯他人句 100% 拦截 |
| **P1-4** | `connection.py` | `sqlite3.connect(uri, uri=True, timeout=15.0)` + `conn.execute("PRAGMA busy_timeout = 15000")` | 高并发读写下自动等待 15 秒而非快速抛 `database is locked` |
| **P1-5** | `scripts/`、`docs/HANDOFF.md` | 将失效的 `scripts/start_lab.py`、`lab_model.py`、`lab_real_smoke.py` 归档至 `archive/lab_scripts/`；在 `docs/HANDOFF.md` 补充前端方案 B 单主空间与后端多空间隔离架构说明 | 根目录无失效入口脚本，文档与代码完全一致 |
| **P1-6** | `spaceSlice.ts`、`MemoryDrawer.tsx`、`DocumentsTab.tsx` | `archiveNoteSection` 同步递减 `spaces[*].note_count`；`spaceSlice` 提升 `drawerTab` 状态并暴露 `openDrawerTab(tab)`；`DocumentsTab` 上传前校验单文件 `<= 2MB` | 删除维度即时更新计数；大文档上传前置拦截不卡死浏览器 |
| **P2-S** | `memories_repo.py`、`turn_organizer.py` | `upsert_summary` 支持可选参数 `expected_covered_until` 在写事务内做原子比较，失配返回 `None`；`turn_organizer._MAX_CHARS` 从 `8000` 调整为 `3200` 并传入 `expected_covered_until=cursor` | 并发回写不会倒退游标；长对话滚动摘要贴合 `ContextBuilder` 预算 |

### 3.2 多模态图片对话全链路（Workstream 2）

#### 后端存储与 API 契约
- **存储路径**：`<db_path.parent>/attachments/`，内含：
  - `attachments.db`（独立 SQLite，WAL + `busy_timeout=15000`），单表 `attachments(id, conversation_id, message_id, filename, mime_type, size_bytes, width, height, rel_path, created_at)`。
  - `<conversation_id or _staging>/<att_id>.<ext>`（二进制原图）。
- **安全与限额**：
  - 魔数字节头强校验（仅放行 `PNG` / `JPEG` / `WebP` / `GIF`），忽略并覆盖不可信的扩展名/声明 MIME。
  - 单图上限 **8 MB**（解码后二进制），单条消息上限 **4 张**。
  - `att_id` 严格匹配 `^att_[0-9a-f]{16}$`，读取文件时校验 `resolve()` 严格位于 `attachments_dir` 内，杜绝路径穿越。
  - `GET /api/attachments/{att_id}` 返回原图字节 + `Content-Type` + `X-Content-Type-Options: nosniff` + `Cache-Control: private, max-age=86400`。
- **接口定义**：
  1. `POST /api/attachments`：JSON `{ filename, mime_type, data_base64, width?, height?, conversation_id? }` → 返回 `AttachmentPublic`（`{ id, conversation_id, message_id, filename, mime_type, size_bytes, width, height, url, created_at }`）。
  2. `GET /api/attachments/{att_id}`：返回图片二进制流；不存在返回 404。
  3. `POST /api/chat/stream`：扩展 `ChatStreamRequest`：`content: str = ""`（允许为空，但与 `attachment_ids` 不能同时为空），新增 `attachment_ids: list[str] = []`（`max_length=4`）。
  4. `GET /api/conversations/{conv_id}/messages`：每条消息附加 `attachments: AttachmentPublic[]`。
  5. `DELETE /api/conversations/{conv_id}`：删除会话时联动清理 `AttachmentStore` 中该会话的所有元数据与磁盘文件。
  6. 启动时 `AttachmentStore.cleanup_orphans(max_age_seconds=3600)` 清理超 1 小时未绑定消息的孤儿上传。

#### 模型协议与记忆协同
- **OpenAI 多模态编码（`AgentRunner.run_turn`）**：
  - 当前轮无图片：保持纯字符串 `{"role": "user", "content": live_user_content}`（100% 兼容既有单测与 KV 前缀缓存）。
  - 当前轮带图片：`{"role": "user", "content": [{"type": "text", "text": live_user_content or "请结合图片回答。"}, *[{"type": "image_url", "image_url": {"url": data_url}} for data_url in user_image_data_urls]]}`。
  - 历史窗口中曾带图片的旧轮次：对最近 **1 条** 历史含图用户消息可按需带图（或仅文本标注 `[附 N 张图片: filename1, ...]` —— **本设计决策：历史消息默认以 `[用户附带了 N 张图片]` 文本占位进入 `history`，仅当前轮发送图片 base64，控制多轮 Token 费用并保持系统前缀缓存高命中率；后续需要跨轮重复看图可作为可选开关扩展**）。
- **纯文本模型优雅降级（`MultiProviderClient._stream_once`）**：
  - 当请求体包含 `image_url` 且上游返回 HTTP 400/422、错误信息命中视觉不支持关键字（`image_url`、`does not support image`、`vision`、`multimodal`、`unknown variant`、`expected a string`）时，抛出脱敏后的 `LLMProviderError("当前所选模型不支持图片输入，请切换到支持视觉/多模态的模型。")`。
- **记忆与标题联动（`chat.py` / `turn_organizer.py`）**：
  - 纯发图无文字时，自动会话标题回退为 `"图片对话"`。
  - 正常模式下，Episode 内容自动附加 `[附 N 张图片]` 标记；若 `req.content.strip() == ""`（纯发图无文字），Episode 正常记为 `verbatim` 过往片段，但跳过 `GateService` 自动写入「关于我.md」，避免空文本触发误学。
  - 无痕模式（`memory_enabled=False`）：照旧不产生 Episode、不触发任何记忆学习。

#### 前端 Gemini 网页端风格 UI/UX 规格
1. **输入区（`ChatComposer.tsx`）**：
   - 左下角替换原禁用回形针为圆润 **`+` 按钮**（`aria-label="添加图片或参考资料"`，`aria-haspopup="menu"`），弹出双项菜单：
     - **上传图片**（触发隐藏 `<input type="file" accept="image/png,image/jpeg,image/webp,image/gif" multiple>`）
     - **添加参考资料**（调用 `openDrawerTab('documents')` 打开右侧「参考资料」Tab）
   - 支持 **Ctrl+V 粘贴截图**与**拖拽图片到输入框**（拖拽悬停显示主色虚线提示遮罩「松开添加图片（最多 4 张）」）。
   - 输入框文字上方展示横向 **64×64 圆角缩略图条**，每张右上角悬停/聚焦显示 `×` 移除按钮；超过 1920px 或 2MB 的 PNG/JPEG/WebP 由 `utils/imageAttachment.ts` 在浏览器端 Canvas 压缩为高质量 JPEG（保留 GIF 动图与小截图原样）。
   - 支持纯发图发送（`input.trim() || pendingImages.length > 0` 即可激活发送按钮）。
2. **消息展示（`MessageList.tsx` & `MarkdownRenderer.tsx`）**：
   - 用户消息的图片**独立右对齐展示在文字气泡上方**：
     - 1 张：`max-w-[280px] max-h-[280px] rounded-2xl` 大圆角卡片；
     - 2–4 张：`grid-cols-2 gap-1.5 max-w-[300px]` 紧凑圆角网格（每格 `h-32 rounded-xl object-cover`）；
     - 仅发图不打字时，不渲染下方空白文字胶囊。
   - `MarkdownRenderer.tsx` 支持安全图片语法 `![alt](url)`（仅允许 `https?://` 与同源 `/api/attachments/`），渲染为圆角自适应图片卡片，支持 `loading="lazy"`、`decoding="async"` 与点击打开灯箱。
3. **原生 `<dialog>` 全屏灯箱（`ImageLightbox.tsx`）**：
   - 采用原生 `<dialog closedby="any" aria-label="图片预览">` + `dialog.showModal()`（遵循现代 Web 标准：不加冗余 `role="dialog"` / `aria-modal` / 手写 `Esc` 拦截 / `body overflow: hidden`）。
   - CSS 必须同时配置 `dialog.mc-lightbox:modal { overscroll-behavior: contain; }` 与 `dialog.mc-lightbox::backdrop { overflow: hidden; overscroll-behavior: contain; background: rgba(0, 0, 0, 0.82); backdrop-filter: blur(8px); }`，且 `display: flex` 严格限定在 `dialog.mc-lightbox[open]`。
   - 必须提供 Safari 降级：`!('closedBy' in HTMLDialogElement.prototype)` 时通过 `pointerdown` + `pointerup` 矩形边界检测实现点击背景关闭。
   - 顶部工具栏展示文件名、序号（`1 / N`）、下载原图按钮与关闭按钮；多图时支持左右按钮与 `ArrowLeft`/`ArrowRight` 切换。

---

## 4. 全局约束（Global Constraints）

1. **零新增依赖**：不向 `backend/requirements.txt` 或 `frontend/package.json` 添加新包。
2. **主库契约不动**：`backend/db/schema.sql` 与 `backend/data/memorychat.db` 维持 `PRAGMA user_version = 3` 不变，严禁触碰 `backend/data/memorychat.v0.bak.db` 或 `ml_experiments/reports/`。
3. **凭据与隐私零泄露**：所有错误提示走 `redact_secrets()`，不得在日志/响应中暴露 `api_key`、完整 base64 或原始提示词。
4. **全量测试回归**：所有新增逻辑遵循 TDD，完成后后端 `pytest`、前端 `vitest` + `npm run build` 必须全绿，并通过内置浏览器真机验证 UI/UX。
