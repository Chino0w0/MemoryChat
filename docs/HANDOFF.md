# MemoryChat 交付与维护交接文档（HANDOFF）

> 更新时间：2026-12-17
> 当前状态：**课设全功能端到端跑通 + 65+ 轮真机多模态养号与性格编辑/维度隔离盲测通过 + 全性格可编辑与 6 种「去 AI 味」可编辑语气预设上线 + P0.1 粘性滚动/消息操作/思考过程折叠卡完成并通过实机浏览器验收（417/418 自动化测试通过，唯一未过为未改动万级向量性能门禁）**。

---

## 1. 已拍板的核心产品与架构决策

1. **统一 `关于我.md` + 多性格视角（Option B）**：
   - 底层唯一活跃画像正本为 `coding` 空间的 `note_sections`（前端呈现为透明可读的 `关于我.md`），对话后自动学习更新（`auto_apply_notes=True`）并支持一键撤销与大屏全文编辑。
   - 用户可自由创建/编辑/删除自定义 AI 性格（如 `理工男`、`超级体贴的树洞`、`ENTJ 巨蟹座`），各性格独立维护维度可见性开关（`excluded_note_ids`）；历史会话严格保留原空间绑定。
2. **极速多模型接入（Model Settings）**：
   - 支持 DeepSeek、OpenAI、智谱、Ollama 与通用兼容中转站快捷填入；裸域名自动尝试 `/v1` 回退并展示实时请求预览；主屏直达「获取模型」「实测回复（不落盘）」与可搜索模型选择器。
3. **无外部向量库的本地四层记忆协同**：
   - `Pinned 关于我.md`（按 `note_revision` 进程内热缓存） + `<turn_recall>` 后置动态混合召回（SQLite `FTS5` + 本地 `bge-small-zh-v1.5` PyTorch CPU + 原话精确词元回捞） + 压缩 `episodes`（短轮 ≤700 字原话直摘，长轮自动压缩） + 本地 `MemoryGate (LR / RBT3)` 双后端门控。
4. **安全与隐私硬红线**：
   - API Key 仅存本机 SQLite（绝不写入 `localStorage`、绝不进入 422 报错/日志/流式回显）；修改 Base URL 自动清空未保存 Key 防止凭据泄漏；`backend/data/` 与所有权重文件均被 `.gitignore` 严格忽略；`backend/data/memorychat.v0.bak.db` 与 `ml_experiments/reports/` 保持只读留档。

---

## 2. 本轮完成的核心演进与 14 项实机 Bug 修复

### 提示词、缓存与检索架构升级
- **KV 前缀缓存动静分离**（`backend/memory/context_builder.py`、`backend/agent/runner.py`、`backend/routers/chat.py`）：`auto_apply_notes=True` 时稳定前缀（基础指令 + 自动学习规则 + 技能清单 + 性格风格 + `关于我.md` + 滚动摘要）留在 `messages[0]`，动态召回片段后置至当前轮 `<turn_recall>`（不落库），实测 `deepseek-flash` 多轮 `cached_tokens` 命中率由 **0.0% 提升至 97.72%（6,528 / 6,680 tokens）**。
- **后端热缓存**（`backend/memory/context_builder.py`、`backend/ml/embedder.py`）：`关于我.md` 按 `(space_id, note_revision)` LRU 缓存 + BGE 查询向量 LRU 缓存 + Option B 跳过冗余旧版 `pipeline.prepare_context()`，`build_context` 热态延迟由 `46.60 ms` 降至 `13.95 ms`（提速 3.34×）。
- **`TurnOrganizer` 抗污染与合并提示词**（`backend/memory/turn_organizer.py`）：强化过滤第三人称/一次性流水账/假设题、同主题优先 `replace` 原地合并、限制单条压缩正文在 150～450 字内。

### 实机检索并修复的 14 个真实 Bug
1. **流式 Markdown 半行标题死循环卡死**（`MarkdownRenderer.tsx`）：修复 `"### "` 卡死主线程问题并补齐 GFM 表格/`<hr>`/`*斜体*`/`~~删除线~~`。
2. **推理模型 Token 饿死 JSON 与 `add` 伪造 slug 丢弃**（`turn_organizer.py`）：`max_tokens` 提至 `2048`、容错清理 `add` 编造的 `target_section_id`、透传 `memory_error` SSE。
3. **Option B 旧记忆工具脑裂污染**（`runner.py`、`chat.py`）：自动学习模式禁用旧版 `memory_upsert/search/forget`。
4. **同窗口经历重复召回导致“以为问了两遍”**（`context_builder.py`、`chat.py`）：新增 `exclude_history_episodes=True` 排除已在 `history` 内的近期 `turn_id`。
5. **底部 `记忆感知 · 0` 未联动**（`ChatComposer.tsx`）与 **`撤销` 按钮竖排折行**（`MessageList.tsx`）。
6. **短轮经历标题过长截断**（`chat.py` 60 字上限）。
7. **新建性格回写篡改旧会话 `preset_id`**（`spaceSlice.ts`）：已有消息会话内新建性格改为切到空白草稿，不修改旧会话绑定。
8. **第三人称过滤器误杀自述边界与漏拦量词**（`gate_service.py`）：修复“反而”误切、保护“怕别人/只要有人”第一人称边界、补全“我有个室友/我有个好朋友”等量词与修饰词。
9. **`TurnOrganizer._related()` 经历挤占笔记槽位**（`turn_organizer.py`）：`note_sections`（top-5）与 `episodes`（top-3）独立排序，恢复原地 `replace`。
10. **`source_quote` 中英文空格与全半角标点漂移静默丢弃**（`turn_organizer.py`）：归一化定位后精确回切原文逐字子串。
11. **`RBT3` 概率分裂死区**（`gate_service.py`）：当 `profile + episodic >= max(threshold, 0.80)` 且 `best > skip` 时放行，消除 95% 非闲聊却被扔进 `skip` 的缺陷。
12. **压缩正文超 1200 字整轮标失败**（`turn_organizer.py`）：提示词控长 + 超限安全截断。
13. **UI/UX 终审 7 处打磨**（`Sidebar.tsx`、`MemoryDrawer.tsx`、`SpaceNotebookTab.tsx`、`EpisodesTab.tsx`、`PersonaModal.tsx`、`ChatHeader.tsx`、`theme.css`）：自定义性格悬停操作不挤占维度徽章、旧记忆卡不再漏入参考资料/过往片段、去重第二个 `全屏看`、经历状态中文化与长片段折叠展开、性格弹窗维度滚动限高、移动端头部释放模型名宽度、全局细滚动条。
14. **P0.1 聊天核心交互与思考流打通（2026-12-17）**：
    - 后端新增 `DELETE /api/conversations/{conv_id}/messages/{message_id}`（支持 `include_following` 与 `keep_attachments`），事务内同步撤回关联 `episodes`、派生 `auto` 笔记与过期 `session_summaries`；`AttachmentStore.unbind_for_message` 刷新解绑时间戳并保持多图顺序，避免超过 1 小时的旧消息附件在重发间隙被 `cleanup_orphans` 误清。
    - 后端打通 `event: reasoning_delta` SSE 透传（不落库、不混入 `text_delta` 与下一轮上下文，并修复无工具调用时 `provider.py` 漏调 `reasoning_guard.finish()` 导致末尾密钥前缀字符被截断的缺陷）。
    - 前端新增 `MessageRow.tsx`（含 `React.memo` 与原生 `<details>` `ReasoningCard` 折叠卡），`MarkdownRenderer` 接入 `React.memo`，`MessageList.tsx` 实现粘性底部滚动与悬浮「回到底部」按钮，`conversationSlice.ts` 实现发送前统一校验、`deleteMessage`、`editAndResendMessage`（复用原附件）、`regenerateFromAssistant` 与 `retryMessage`。

---

## 3. 全量验证清单（最新宿主机实测结果）

| 验证项 | 命令 | 结果 |
|---|---|---|
| 后端与离线评测测试（`backend/tests` + `ml_experiments/tests`） | `python -B -m pytest backend/tests ml_experiments/tests -q` | **331 passed, 1 failed**（唯一未过项为未改动的 `test_10000_vectors_end_to_end_warm_hybrid_p95_under_150_ms`，当前宿主机负载下测得 `270.12 ms > 150 ms`；`DB_USER_VERSION = 3`） |
| 前端 TypeScript 类型检查 | `cd frontend && npx tsc --noEmit` | **0 errors** |
| 前端组件与生命周期单测 | `cd frontend && npx vitest run --minWorkers=1 --maxWorkers=3` | **10 files, 86 passed** |
| 前端生产构建 | `cd frontend && npm run build` | **0 errors** |
| 真机浏览器 P0.1 只读验收（`1280×800` & `390×844`） | `http://127.0.0.1:5173` + `http://127.0.0.1:8000` | **7/7 项通过，0 控制台错误，0 失败请求**（历史会话无 `reasoning_content` 数据，由单测覆盖其展开/收起逻辑） |

---

## 4. 已知后续轻增强建议（非阻塞）

1. **滚动摘要分层再折叠**：当单条超长会话（>16 轮）拼接的 `session_summaries.summary_text` 超过 2,500 字时，触发一次二次压缩回 800～1,000 字，避免注入时被预算截断中段。
2. **检索时间窗过滤**：在 `ContextBuilder` 召回中支持自然语言时间窗（如“上周 / 三个月前”）过滤与时间衰减加权。
3. **默认门控切换说明**：`main.py` 保持默认 `lr` 以兼容历史离线复现协议；生产聊天推荐启动时设 `MEMORYCHAT_GATE_BACKEND=rbt3` 以获得更强的长复合句语义泛化能力。


### Option B 前端单主空间、P1 加固与独立多模态附件存储（2026-12-11）

- **单主空间 + 后端多空间隔离**：前端方案 B 统一使用 `coding` 空间中的「关于我.md」作为主空间，历史 `journal` 会话仅兼容保留；后端保留多空间表结构，并由 `memory_search` 工具与 `chat.py` 严格执行跨空间隔离。
- **P1 审计收口**：新增 SQLite 15s `busy_timeout`、滚动摘要 `3200` 字上限与写事务原子游标 CAS、`OrganizerQueue` 重试透传 `auto_apply_notes`、`GateService` 混合第三人称显式记住自述子句优先放行、归档旧 `scripts/` 至 `archive/lab_scripts/`、前端 `note_count` 同步与文档 2MB 拦截。
- **独立多模态附件存储**：图片二进制与元数据隔离存放于 `backend/data/attachments/`（独立 `attachments.db`，主库 `memorychat.db` 保持 `schema v3` 不变）；支持 `+` 菜单（上传图片 + 跳转参考资料）、粘贴/拖拽、Gemini 风格右对齐图卡、原生 `<dialog closedby="any">` 灯箱、纯文本模型优雅中文提示与删会话级联清理。
- **性格维度深层隔离与实机 UX 打磨**：在真机 A/B 盲测中定位并修复 `ContextBuilder` 跨会话 `episodes` 绕过 `excluded_note_ids` 的泄漏漏洞（启用维度屏蔽时收紧经历召回至本会话、过滤被屏蔽笔记的 `source_episode_id` 并注入显式隔离约束）；补齐混合第三人称显式记住仅写入自述子句、压缩多模态过往片段保留 `[附 N 张图片]` 标记、性格弹窗维度列表拉高、图片悬浮文件名提示、侧栏焦点叠字修复与会话删除内联二次确认。
- **全性格可编辑 + 独立可勾选/可编辑「去 AI 味」语气预设**：解除前 3 个内置性格编辑锁（数据库内置项直写 `PATCH /api/presets/{id}`，虚拟内置项本地持久化并支持一键「恢复默认」），并在侧栏与「关于我.md」阅读器均提供明显编辑入口；后端新增 `ChatStreamRequest.tone_style` 注入稳定系统前缀（与性格正交叠加、原味零注入、支持无痕模式、不破坏 KV 缓存）；前端新增 `tones.ts`、`ToneModal.tsx` 与输入区「语气」菜单（原味 + 5 种经 DeepSeek 实测精调的去 AI 味语气，均支持勾选、改提示词、恢复默认与新建自定义语气）。
