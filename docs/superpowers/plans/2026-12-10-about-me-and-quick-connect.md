# MemoryChat 统一「关于我.md」自主学习 + 多 AI 性格视角 + 极速模型设置实施方案

> **Goal:** 落地两项核心体验升级：(1) 方案 B 记忆系统——统一自主学习的「关于我.md」（去掉繁琐事前待审阻塞，改由 AI 后台自动更新并支持事后一键撤销、按维度控制各性格读取、大屏阅读/全文 Markdown 编辑与导出）+ 多 AI 性格与看法视角管理；(2) 方案 A 极速双栏模型设置弹窗（默认仅填 URL + Key 一步自动拉取模型保存、自动清理 `/chat/completions`、独立「记忆整理模型」标签页与单行对齐下拉框）。

**Architecture:** 严格复用现有 SQLite v3 表结构（`memory_spaces`、`presets`、`note_sections`、`episodes`、`documents`）与本地 BGE + MemoryGate 基座，不改动 `schema.sql` 种子行以保持 262 条现有后端单测全绿。后端新增向后兼容的可选参数（`auto_apply_notes`、`persona_style`、`excluded_note_ids`、`preset_id`）及 `PATCH/DELETE /api/presets/{preset_id}`；前端在主空间 `coding` 上呈现统一的「关于我.md」与多性格视角管理，并将模型设置重构为极速双栏连接器。

```mermaid
graph TD
    subgraph Frontend
        SB[Sidebar: AI 性格管理 + 历史会话] --> STORE[Zustand Store]
        CHAT[ChatArea: 多性格对话 + 自动学习轻回执] --> STORE
        DRAWER[MemoryDrawer: 关于我.md 阅读/全文编辑/维度开关] --> STORE
        MS[ModelSettings: 极速双栏连接器 + 独立整理模型 Tab] --> STORE
    end
    subgraph Backend
        STORE --> API_PRESET["/api/presets (GET/POST/PATCH/DELETE)"]
        STORE --> API_NOTES["/api/spaces/coding/notes (CRUD/Undo/Export)"]
        STORE --> API_CHAT["/api/chat/stream (+auto_apply_notes, persona_style, excluded_note_ids)"]
        API_CHAT --> CB[ContextBuilder: 性格注入 + 维度过滤]
        API_CHAT --> TO[TurnOrganizer: Gate 放行自动更新 note_sections]
    end
```

**Tech Stack:** FastAPI + SQLite v3 + PyTorch BGE + MemoryGate (`lr`/`rbt3`) | React 19 + TypeScript + Zustand + Tailwind CSS v4 + Vitest

**Spec References:**
- 模型设置规格：`docs/superpowers/specs/2026-12-10-model-settings-quick-connect-design.md`
- 成品交互原型：本会话已确认的方案 B 原型（统一 `关于我.md` + 多 AI 性格 + 极速模型设置）

## Global Constraints
- 绝不回显或前端持久化明文 `api_key`；不改动 `backend/data/memorychat.v0.bak.db` 与 `ml_experiments/reports/` 历史数据。
- 不修改 `schema.sql` 中内置 `memory_spaces`（`coding`/`journal`）与 3 条内置 `presets` 种子，确保现有 262 条后端单测全部兼容通过。
- 前端仍严格遵守 `health.features.spaces` 能力门禁：旧后端未声明 `features.spaces: true` 时不请求 `/api/spaces` 与 `/api/presets`。
- Windows 下 `vitest` 与 `vite build` 统一由主 Agent 在宿主机终端执行。

---

## Task 1: 后端自主学习、维度过滤与性格 Preset 管理

**Files:**
- Modify: `backend/db/repos/spaces_repo.py`
- Modify: `backend/db/repos/conversations_repo.py`
- Modify: `backend/routers/schemas.py`
- Modify: `backend/routers/spaces.py`
- Modify: `backend/routers/conversations.py`
- Modify: `backend/memory/context_builder.py`
- Modify: `backend/memory/turn_organizer.py`
- Modify: `backend/routers/chat.py`
- Create: `backend/tests/test_about_me_and_personas.py`

**Exact Contracts:**
1. `SpacesRepo.update_preset(preset_id, *, name=None, system_style=None, default_memory_enabled=None) -> PresetRecord | None` 与 `SpacesRepo.delete_preset(preset_id) -> bool`（内置 `is_builtin=1` 禁止删除并抛 `ValueError`）。
2. `build_spaces_router` 新增 `PATCH /presets/{preset_id}`（404 不存在，400 空名）与 `DELETE /presets/{preset_id}`（404 不存在，400 内置不可删）。
3. `ConversationPatchRequest` 增加 `preset_id: str | None = None`；`ConversationsRepo.update_conversation` 允许更新 `preset_id`；`patch_conversation` 在非空 `preset_id` 时校验该 preset 存在且属于该会话的 `space_id`（不存在返回 404，跨空间返回 400）。
4. `ChatStreamRequest` 增加向后兼容可选字段：
   - `preset_id: str | None = Field(default=None, max_length=64)`
   - `persona_style: str | None = Field(default=None, max_length=1500)`
   - `excluded_note_ids: list[str] | None = Field(default=None, max_length=200)`
   - `auto_apply_notes: bool = False`
5. `ContextBuilder.build_context(..., style_override: str = '', excluded_note_ids: set[str] | frozenset[str] = frozenset())`:
   - 当 `space_id` 非空且会话属于该空间时：若匹配的同空间 `preset` 拥有非空 `system_style` 则使用它；否则若 `style_override.strip()` 非空则使用 `_safe_text(style_override.strip())`。
   - 从 `notes` 中排除 `note.id in excluded_note_ids`（对置顶注入与 `_recall` 均生效）。
6. `TurnOrganizer.organize_turn` / `organize_batch` / `_organize_note` 增加 `auto_apply_notes: bool = False`：
   - 默认 `False` 行为与现有完全一致。
   - 当 `auto_apply_notes=True` 时：扩展归纳系统提示以自然沉淀性格底色、沟通习惯、工作偏好、情绪减压与近期关注（仍强制要求 `source_quote` 为用户原文子串防幻觉/注入）；`action == 'add'` 直接调用 `repo.add_note_section(..., is_pinned=True, origin='auto', ...)` 返回 `note`；`action == 'replace'` 且目标存在时直接调用 `repo.update_note_section(target.id, expected_version=target.version, heading=heading or target.heading, content=content)`（自动保留 `previous_content` 单步撤销，冲突时返回 `stale_discarded=True`）返回 `note`；`action == 'remove'` 保守跳过不静默删节。
7. `routers/chat.py` 透传 `preset_id`、`style_override`、`excluded_note_ids` 给 `context_builder.build_context`，透传 `auto_apply_notes=req.auto_apply_notes` 给 `turn_organizer.organize_turn`（已有 `note_updated` SSE 帧会自动下发）。

---

## Task 2: 前端新版模型设置「极速双栏连接器」与统一单行下拉框

**Files:**
- Modify: `frontend/src/providerUrls.ts`
- Modify: `frontend/src/styles/theme.css`
- Modify: `frontend/src/components/ModelSettings.tsx`
- Modify: `frontend/src/components/settings/ProviderListRail.tsx`
- Modify: `frontend/src/components/settings/ProviderForm.tsx`
- Modify: `frontend/src/components/WorkerSettings.tsx`
- Modify: `frontend/src/__tests__/ModelSettings.test.tsx`
- Modify: `frontend/src/__tests__/ModelSettingsFlow.test.tsx`
- Modify: `frontend/src/__tests__/App.test.tsx`（仅调整模型设置交互测试段）

**Exact Contracts:** 完整遵循已评审定稿的 `docs/superpowers/specs/2026-12-10-model-settings-quick-connect-design.md`：
- 顶栏双标签（`模型接入` | `记忆整理模型`），固定底栏（桌面/移动端永不滚出视口），`.mc-select` 消除 Chromium 下拉箭头换行；
- 新建草稿态显示 5 平台快捷胶囊，编辑已有服务商隐藏胶囊避免身份冲突；
- 自动清理末尾 `/chat/completions`，自动推断名称与协议，无模型时提交自动探测 `/models` 并选取前 3 个保存；探测报错或返回空列表绝不静默保存，就地展开并聚焦手填模型兜底框（命中预设带一键建议胶囊）；
- 完整守住明文密钥不回显/不入存储、改址不复用旧密钥、竞态中止、部分成功 `ProviderSavedRouteError` 保留弹窗等全部红线。

---

## Task 3: 前端方案 B 统一「关于我.md」自主学习与多 AI 性格视角

**Files:**
- Modify: `frontend/src/types.ts`
- Modify: `frontend/src/api.ts`
- Modify: `frontend/src/store/slices/spaceSlice.ts`
- Modify: `frontend/src/store/slices/conversationSlice.ts`
- Modify: `frontend/src/store/useChatStore.ts`
- Create: `frontend/src/components/memory/PersonaModal.tsx`
- Create: `frontend/src/components/memory/AboutMeReaderModal.tsx`
- Modify: `frontend/src/components/memory/SpaceNotebookTab.tsx`
- Modify: `frontend/src/components/MemoryDrawer.tsx`
- Modify: `frontend/src/components/Sidebar.tsx`
- Modify: `frontend/src/components/chat/ChatHeader.tsx`
- Modify: `frontend/src/components/chat/MessageList.tsx`
- Modify: `frontend/src/__tests__/SpaceNotebook.test.tsx`

**Exact Contracts:**
1. **统一 `关于我.md` + 多性格 Store**：
   - 主画像固定读写 `coding` 空间的 `note_sections` / `episodes` / `documents`；
   - 提供内置默认性格列表（`理性编程搭档` 映射 `coding-assistant`、`温柔树洞朋友` 虚拟可自定义、`毒舌参谋` 映射 `code-review`）并合并用户通过 `POST/PATCH/DELETE /api/presets` 持久化的自定义性格；
   - 按 `personaId` 在 `localStorage` 持久化 `excludedNoteIdsByPersona`，在 `sendMessage` 时随 `auto_apply_notes: true`、`emit_synergy_events: true`、`preset_id`、`persona_style`、`excluded_note_ids` 一同发往 `/api/chat/stream`；
   - 监听 `note_updated` SSE 事件，实时更新 `noteSections` 并在对应助手消息记录 `note_updates` 轻回执（支持一键高亮跳转与一键撤销）。
   - 提供 `saveAboutMeMarkdown(markdown)`：解析 `## 维度名` 段落，增量调用 `createNoteSection` / `updateNoteSection` / `archiveNoteSection` 写回 SQLite 正本。
2. **UI 界面**：
   - `Sidebar.tsx`：左侧展示「AI 性格与看法」切换卡片（显示当前读取维度数）+ `+ 新建性格` 弹窗按钮、统一对话搜索与历史列表、底部「关于我.md」大屏入口与「模型与密钥」入口；
   - `SpaceNotebookTab.tsx` + `AboutMeReaderModal.tsx`：默认高可读 Markdown 阅读态、当前性格看法卡片、每个维度右侧 `role="switch"` 维度可见性开关、`✦ 自动学习` 标识与单步 `撤销`、一键切「编辑全文」/「全屏看」/「导出 .md」；若后端仍有遗留 `noteSuggestions` 则静默折叠在底部供清理而不打扰主界面；
   - `MemoryDrawer.tsx`：3 标签「关于我.md / 过往片段 / 参考资料」、紧凑折叠式底部 BGE + MemoryGate 状态栏、旧记忆卡区域补齐空输入禁用态；
   - `ChatHeader.tsx` + `MessageList.tsx`：顶栏清晰显示当前性格与「自动学习中 / 本次不学习」开关，助手回复下方展示 `✦ 已自动更新 关于我.md · 看看改了什么 / 撤销` 轻回执。

---

## Task 4: 全量验收与真机浏览器巡检
- 宿主机运行 `pytest backend/tests`（预期全绿，含新增测试）
- 宿主机运行 `frontend/`: `npx tsc --noEmit`、`npx vitest run`、`npm run build`（预期 0 错误全绿）
- 重启本地前后端服务，调用内置 `browser` 子代理打开 `http://127.0.0.1:5173` 实测并截图验收：统一「关于我.md」阅读/编辑/维度开关、多 AI 性格切换与新建、新版极速模型设置弹窗与独立整理模型 Tab、底部 BGE+MemoryGate 实时状态与移动端响应式布局。
