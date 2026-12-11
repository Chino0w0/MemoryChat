# 全部性格可编辑与可勾选「去 AI 味」语气预设设计规格

> 日期：2026-12-11
> 状态：已确认（方案 A：独立正交语气胶囊 + 全部性格开放编辑）

## 1. 目标与背景

解决用户在真机使用中反馈的两项核心痛点：
1. **前 3 个内置性格无法编辑**：`理性编程搭档`、`温柔树洞朋友`、`毒舌参谋` 此前被前端 `!persona.isBuiltin` 锁死，无法修改描述或勾选可读记忆维度；且编辑按钮默认隐藏导致用户以为性格记忆不能编辑。
2. **模型回复仍有明显 DeepSeek「肥鱼味 / AI 模板味」**：现有性格只有一句泛泛的角色设定，缺少独立的语言质感与反模板腔约束层，容易输出“不是A而是B”排比、无必要分点列表、“本质上/总而言之/顺带一提”与结尾客套反问。

## 2. 硬约束（Non-Negotiable）

- 主库 `backend/data/memorychat.db` 严格保持 `PRAGMA user_version = 3`（不做 Schema 迁移）。
- 零新增 Python / npm 依赖（`backend/requirements.txt` 与 `frontend/package.json` 不变）。
- 不破坏 KV 前缀缓存：`tone_style` 注入稳定系统前缀（紧随 `回答风格` 之后），绝不进入 `<turn_recall>` 动态区；选择「原味」（空提示词）时注入 **0 字节**，与原系统提示词完全一致。
- 所有已有自动化测试契约保持 100% 兼容（含 `gentle-friend` 虚拟性格在默认原味下发送 `preset_id: ''` 且不发多余 `tone_style`）。

## 3. 后端接口与注入契约

### 3.1 `backend/routers/schemas.py`
- `ChatStreamRequest` 新增可选字段：`tone_style: str | None = Field(default=None, max_length=1500)`。

### 3.2 `backend/memory/context_builder.py`
- `_PromptBudget` 新增 `add_tone(self, tone: str) -> None`：
  - 前缀：`'\n\n说话语气与表达约束（最高优先级，仅控制语言质感与句式，不影响事实准确度）：\n'`
  - 受 `char_budget` 裁剪保护，截断时记录 notice `'表达语气因上下文预算受限而缩减。'`。
- `ContextBuilder.build_context(...)` 新增参数 `tone_style: str = ''`：
  - 紧随 `budget.add_style(...)` 后执行；当 `tone_style.strip()` 非空时调用 `budget.add_tone(_safe_text(tone_style.strip()))`；为空（原味）时不写入任何内容。
  - **关键点**：`tone_style` 与 `preset_id` 正交叠加，不被 `preset.system_style` 覆盖，也不写入 `dynamic_context`。

### 3.3 `backend/routers/chat.py`
- 在 `auto_mode` 与 `use_space_context` 两处 `context_builder.build_context(...)` 调用中传入 `tone_style=req.tone_style or ""`。
- 当未启用空间上下文（例如无痕模式 `memory_enabled=False`）但 `req.tone_style` 非空时，经边界转义（`escape_prompt_boundaries` + `<`/`>` 转义）后同样追加到 `system_prompt`，保证无痕模式语气一致生效。

## 4. 前端交互与状态契约

### 4.1 全部性格（含 3 个内置性格）开放编辑与恢复默认
- **`frontend/src/personas.ts`**：
  - 导出 `DEFAULT_PERSONAS`、`BuiltinPersonaOverrides` 类型及 `getDefaultPersona(id)`。
  - `mergePersonas(presets, spaceId, builtinOverrides)` 与 `resolveActivePersona(presets, activePersonaId, spaceId, builtinOverrides)` 支持内置性格的持久化覆盖：
    - 数据库内置项（`coding-assistant`、`code-review`）：优先读后端 `presets` 中的最新 `name` 与 `system_style`（通过 `PATCH /api/presets/{id}` 持久化到 SQLite）。
    - 纯前端虚拟内置项（`gentle-friend`）：通过 `localStorage` key `'memorychat_builtin_persona_overrides_v1'` 持久化 `name` 与 `style` 覆盖，请求仍发送 `preset_id: ''` + 最新 `persona_style`。
    - 当内置性格被自定义修改后，`tagline` 与 `viewpoint` 反映修改后的描述；未修改时保留原默认副标题与看法文案。
- **`frontend/src/store/slices/spaceSlice.ts`**：
  - 状态新增 `builtinPersonaOverrides`（初始化与 `bootstrap` 时从 `localStorage` 读取）。
  - `updatePersona(id, draft)` 放开内置性格限制：有 `presetId` 则调 `api.patchPreset`，否则更新 `builtinPersonaOverrides`；统一保存 `excludedNoteIds`。
  - 新增 `resetBuiltinPersona(id)`：恢复内置性格默认名称、默认描述并清空该性格的隐藏维度（有 `presetId` 则调 `api.patchPreset` 写回默认值，否则删除对应本地覆盖）。
- **`frontend/src/components/Sidebar.tsx`**：
  - 全部性格卡片（内置 + 自定义）均在右侧常显轻量级编辑铅笔按钮（`opacity-60 group-hover:opacity-100 focus-visible:opacity-100`，绝不遮挡「读 N 个维度」）；自定义性格额外提供悬停/聚焦显示的删除按钮。
- **`frontend/src/components/memory/PersonaModal.tsx`**：
  - 移除 `&& !persona.isBuiltin` 拦截，任意性格均可打开编辑名称、性格描述与 12+ 个记忆维度勾选。
  - 编辑内置性格时底部显示「恢复默认」按钮；在 [SpaceNotebookTab.tsx](file:///e:/Projects/02_AI_Apps/MemoryChat/frontend/src/components/memory/SpaceNotebookTab.tsx) 当前性格看法卡片中也提供「编辑此性格」快捷入口。

### 4.2 独立「语气预设」系统（可勾选、可编辑、可新建、可恢复默认）
- **新增模块 `frontend/src/tones.ts`**：
  - 内置 6 种语气预设（均为 `isBuiltin: true`）：
    1. `original` — **原味**：`prompt: ''`（默认，不注入任何语气限制）
    2. `human` — **活人口语**：强去 AI 味/DeepSeek 模板腔（禁用「不是…而是…」「本质上/总而言之/顺带一提」、非必要不列 1/2/3 清单、自然短句收尾、禁机械反问）
    3. `concise` — **极简直给**：首句直给结论或代码，零寒暄零铺垫零结尾菜单
    4. `banter` — **松弛损友**：轻松自然带点真实吐槽，不端架子不说教不堆烂梗
    5. `warm` — **温和贴心**：低密度暖感短句顺着情绪接话，禁疗愈步骤清单与毒鸡汤
    6. `sharp` — **犀利短评**：先判断后硬理由，删客套缓冲与圆滑找补，对事不对人
  - 持久化至 `localStorage` key `'memorychat_tones_v1'`（`{ activeToneId, overrides, customTones }`），提供 `loadToneState` / `saveToneState` / `mergeTones` / `resolveActiveTone` / `getDefaultTone`。
- **Store 与发送链路（`spaceSlice.ts` + `conversationSlice.ts` + `types.ts`）**：
  - `ChatStreamPayload` 新增可选 `tone_style?: string`。
  - `SpaceSlice` 新增 `activeToneId`、`toneOverrides`、`customTones`、`toneModalOpen`、`editingToneId` 及 `selectTone` / `setToneModalOpen` / `saveTone` / `resetBuiltinTone` / `deleteCustomTone`。
  - `sendMessage` 解析当前激活语气：仅当 `tone.prompt.trim()` 非空时才附带 `tone_style`（截断至 1500 字），原味时省略该字段。
- **输入区语气胶囊（`ChatComposer.tsx`）+ 语气编辑弹窗（`ToneModal.tsx`，挂载于 `App.tsx`）**：
  - 在输入区底部工具栏（`技能` 与 `记忆感知` 之间）新增「语气 · 原味」胶囊按钮，点击弹出菜单（遵循 `modern-web-guidance` `menu` 规范：`role="menu"`、`role="group"`、`role="menuitemradio"`、`aria-checked` 勾选标记、箭头键导航、`Esc`/外部点击关闭并还回焦点）。
  - 菜单内每一行支持点击勾选切换语气、右侧铅笔图标打开 `<ToneModal />` 直接编辑提示词；底部提供 `+ 新建语气预设`。
  - `<ToneModal />` 复用原生 `<dialog closedby="any">` + `useMemoryDialog`（含非 `closedBy` 浏览器的坐标外点降级、可见关闭按钮与 `overscroll-behavior: contain`），支持编辑名称/简介/提示词、内置项一键「恢复默认」、自定义项「删除」。
