# P1 审计收口与 Gemini 风格多模态图片对话执行计划

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** 完成全部 6 项交叉审查 P1 收口加固与滚动摘要并发保护，并端到端实现参考 Gemini 网页端的本地多模态图片对话能力（上传/粘贴/拖拽、独立 `attachments.db` 持久化、圆角图卡与原生 `<dialog>` 灯箱、纯文本模型优雅降级）。

**Architecture:** 分为两条清晰流水线——**Workstream 1（Tasks 1–4）**以最小改动修复队列 `auto_apply_notes` 透传、`memory_search` 空间隔离、第三人称与显式记住冲突、SQLite `busy_timeout`、滚动摘要原子游标、遗留失效脚本和前端计数/Tab 同步；**Workstream 2（Tasks 5–10）**在不改动主库 `memorychat.db` v3 Schema 的前提下，通过独立 `<db_dir>/attachments/attachments.db` + 磁盘原图目录持久化图片，由 `AgentRunner` 按标准 OpenAI `image_url` 多模态格式发送，并在前端以 Gemini 网页端风格实现 `+` 菜单、缩略图条、气泡上方图卡与原生 `<dialog>` 灯箱。

**Architecture Diagram:**

```mermaid
flowchart LR
    subgraph Frontend["前端 React / Zustand (Gemini 网页端风格)"]
        COMP["ChatComposer\n(+菜单 / Ctrl+V / 拖拽 / 缩略图条)"]
        IMGUTIL["imageAttachment.ts\n(Canvas 压缩 / 校验)"]
        STORE["conversationSlice + spaceSlice\n(上传 / 乐观展示 / drawerTab)"]
        MSG["MessageList + MarkdownRenderer\n(右对齐图卡 / 安全图片渲染)"]
        LB["ImageLightbox\n(原生 dialog closedby=any)"]
        COMP --> IMGUTIL --> STORE
        STORE --> MSG --> LB
    end

    subgraph Backend["后端 FastAPI (零新增依赖 / 主库 v3 不变)"]
        ATTAPI["routers/attachments.py\nPOST / GET /api/attachments"]
        ATTSTORE["db/attachments_store.py\nattachments.db + 磁盘文件"]
        CHATAPI["routers/chat.py\n绑定附件 / 空间隔离 / 标题与记忆协同"]
        RUNNER["agent/runner.py\nOpenAI image_url 多模态组装"]
        LLM["llm/provider.py\n视觉不支持 400/422 优雅降级"]
        P1["P1 加固层\nSQLite busy_timeout / OrganizerQueue / GateService / Summary CAS"]
        ATTAPI --> ATTSTORE
        CHATAPI --> ATTSTORE
        CHATAPI --> RUNNER --> LLM
        CHATAPI --> P1
    end

    STORE -- "1. JSON Base64 上传" --> ATTAPI
    STORE -- "2. SSE (content + attachment_ids)" --> CHATAPI
    MSG -- "3. 原图回显" --> ATTAPI
```

**Tech Stack:** Python 3.12, FastAPI, SQLite 3 (WAL), Pydantic v2, httpx, pytest; React 19, TypeScript, Zustand, Tailwind CSS v4, lucide-react, Vitest (零新增第三方依赖)

**Spec:** [2026-12-11-p1-fixes-and-multimodal-images-design.md](file:///e:/Projects/02_AI_Apps/MemoryChat/docs/superpowers/specs/2026-12-11-p1-fixes-and-multimodal-images-design.md)

## Global Constraints

- 零新增第三方依赖：不修改 `backend/requirements.txt` 与 `frontend/package.json`。
- 主库 Schema 锁定 v3：不改动 `backend/db/schema.sql` 表结构、`PRAGMA user_version = 3` 及 `backend/data/memorychat.v0.bak.db`、`ml_experiments/reports/`。
- 安全与隐私红线：错误消息必须经过 `redact_secrets()`，不得暴露 `api_key` 或完整 base64；附件必须通过魔数字节头校验（仅 `PNG`/`JPEG`/`WebP`/`GIF`）并强制 `X-Content-Type-Options: nosniff`；无痕模式绝不写入记忆或过往片段。
- 现代 Web 灯箱规范：`ImageLightbox` 必须使用原生 `<dialog closedby="any">` + `showModal()`，不加冗余 `role="dialog"` / `aria-modal` / `body overflow: hidden`，必须包含 `overscroll-behavior: contain` 规则与 Safari `closedBy` 坐标检测降级。
- 方案 B 交互保持不变：前端继续维持单主空间 `coding`（「关于我.md」）与左侧多性格列表。

## Review Focus

- **魔数伪造、非法 Base64 与路径穿越**：上传伪装为 `.png` 的 HTML/脚本文本或请求 `GET /api/attachments/..%2Fsecret` 必须返回 400/404，合法图片响应带 `X-Content-Type-Options: nosniff`（由 Task 5 测试锁定）。
- **纯发图无文字轮次（正常模式 vs 无痕模式）**：`content=""` 且带 1–4 张图必须通过校验、自动标题落为 `"图片对话"`、正常模式记录 `[附 N 张图片]` 且跳过空文本 Gate 写入、无痕模式不产生 Episode（由 Task 6 测试锁定）。
- **纯文本模型收到图片**：上游返回 HTTP 400/422 视觉不支持错误时，后端必须返回清晰中文提示而非原始 JSON 或泄露密钥，且清理 pending 轮次（由 Task 6 测试锁定）。
- **跨会话窃取附件与删会话磁盘清理**：向会话 B 传入已绑定到会话 A 的 `attachment_id` 必须被拒绝（400）；删除会话 A 后 `attachments.db` 记录与磁盘文件均被清除（由 Task 5 & Task 6 测试锁定）。
- **灯箱关闭/焦点防回归、多图超限与安全 Markdown 图片**：粘贴/拖入超过 4 张图时截断并提示不崩溃；`ImageLightbox` 支持 Esc / 背景点击 / 键盘左右切换；`MarkdownRenderer` 拒绝 `javascript:` 与任意 `data:` 图片 URL，仅渲染 `https?://` 与 `/api/attachments/`（由 Task 8 & Task 9 测试锁定）。

---

## Workstream 1：P1 审计收口与滚动摘要保护

### Task 1: SQLite 写锁 `busy_timeout` 与滚动摘要原子游标/长度收紧

**Files:**
- Modify: [backend/db/connection.py](file:///e:/Projects/02_AI_Apps/MemoryChat/backend/db/connection.py#L95-L110)
- Modify: [backend/db/repos/memories_repo.py](file:///e:/Projects/02_AI_Apps/MemoryChat/backend/db/repos/memories_repo.py#L285-L330)
- Modify: [backend/memory/turn_organizer.py](file:///e:/Projects/02_AI_Apps/MemoryChat/backend/memory/turn_organizer.py#L19-L25), [backend/memory/turn_organizer.py](file:///e:/Projects/02_AI_Apps/MemoryChat/backend/memory/turn_organizer.py#L523-L560)
- Test: [backend/tests/test_repository.py](file:///e:/Projects/02_AI_Apps/MemoryChat/backend/tests/test_repository.py), [backend/tests/test_organizer_queue_and_gate.py](file:///e:/Projects/02_AI_Apps/MemoryChat/backend/tests/test_organizer_queue_and_gate.py)

**Interfaces:**
- Produces: `MemoriesRepo.upsert_summary(conversation_id, summary_text, key_topics=None, covered_until_msg_id=None, embedding_blob=None, trusted=False, *, expected_covered_until: str | None | object = _UNSET) -> SessionSummaryRecord | None`
- Produces: `SQLiteConnection._connect()` configures `timeout=15.0` and `PRAGMA busy_timeout = 15000` on every connection.

- [ ] **Step 1: Write failing tests for busy_timeout, atomic summary cursor CAS, and 3200-char rolling cap**

Add to `backend/tests/test_repository.py`:
```python
def test_connection_sets_busy_timeout(tmp_path):
    repo = Repository(tmp_path / "busy.db")
    repo.init_db()
    with repo._connect() as conn:
        assert conn.execute("PRAGMA busy_timeout").fetchone()[0] == 15000

def test_upsert_summary_rejects_stale_expected_cursor(tmp_path):
    repo = Repository(tmp_path / "cas.db")
    repo.init_db()
    conv = repo.create_conversation(title="CAS")
    m1 = repo.add_message(conv.id, "assistant", "a1")
    m2 = repo.add_message(conv.id, "assistant", "a2")
    first = repo.upsert_summary(conv.id, "v1", covered_until_msg_id=m1.id, trusted=True, expected_covered_until=None)
    assert first is not None and first.covered_until_msg_id == m1.id
    # Simulate concurrent advance to m2 before stale writer commits with expected=None
    second = repo.upsert_summary(conv.id, "v2", covered_until_msg_id=m2.id, trusted=True, expected_covered_until=m1.id)
    assert second is not None and second.covered_until_msg_id == m2.id
    stale = repo.upsert_summary(conv.id, "stale", covered_until_msg_id=m1.id, trusted=True, expected_covered_until=None)
    assert stale is None
    assert repo.get_summary(conv.id).summary_text == "v2"
```

Add to `backend/tests/test_organizer_queue_and_gate.py`:
```python
def test_maybe_roll_summary_caps_at_3200_chars(tmp_path):
    # Seed 8 completed verbatim episodes of 600 chars each, roll summary, verify len(summary_text) <= 3200
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `python -B -m pytest backend/tests/test_repository.py -k "busy_timeout or expected_cursor" backend/tests/test_organizer_queue_and_gate.py -k "caps_at_3200" -v`
Expected: FAIL (`PRAGMA busy_timeout` is 5000, `expected_covered_until` unexpected keyword argument, cap > 3200).

- [ ] **Step 3: Implement `busy_timeout`, atomic cursor check in `upsert_summary`, and `_MAX_CHARS = 3200`**

1. In [backend/db/connection.py:99-101](file:///e:/Projects/02_AI_Apps/MemoryChat/backend/db/connection.py#L99-L101): pass `timeout=15.0` to `sqlite3.connect(uri, uri=True, timeout=15.0)` and execute `conn.execute("PRAGMA busy_timeout = 15000")`.
2. In [backend/db/repos/memories_repo.py:286-330](file:///e:/Projects/02_AI_Apps/MemoryChat/backend/db/repos/memories_repo.py#L286-L330): add sentinel `_UNSET = object()` and keyword-only `expected_covered_until: str | None | object = _UNSET`; inside `with self._connect(write=True) as conn:`, select `id, covered_until_msg_id`, and if `expected_covered_until is not _UNSET`: return `None` when `(prev["covered_until_msg_id"] if prev else None) != expected_covered_until`.
3. In [backend/memory/turn_organizer.py:22,559-560](file:///e:/Projects/02_AI_Apps/MemoryChat/backend/memory/turn_organizer.py#L556-L560): set `_MAX_CHARS = 3200` and pass `expected_covered_until=cursor` to `self.repo.upsert_summary(...)`.

- [ ] **Step 4: Run targeted and full repository/organizer tests**

Run: `python -B -m pytest backend/tests/test_repository.py backend/tests/test_organizer_queue_and_gate.py -v`
Expected: ALL PASS.

- [ ] **Step 5: Commit**

```bash
git add backend/db/connection.py backend/db/repos/memories_repo.py backend/memory/turn_organizer.py backend/tests/test_repository.py backend/tests/test_organizer_queue_and_gate.py
git commit -m "fix(db,memory): set SQLite busy_timeout and harden rolling summary cursor"
```

---

### Task 2: `OrganizerQueue` 透传 `auto_apply_notes` 与 `GateService` 第三人称/显式记住优先级修复

**Files:**
- Modify: [backend/db/repos/episodes_repo.py](file:///e:/Projects/02_AI_Apps/MemoryChat/backend/db/repos/episodes_repo.py#L59-L65)
- Modify: [backend/routers/chat.py](file:///e:/Projects/02_AI_Apps/MemoryChat/backend/routers/chat.py#L314-L325)
- Modify: [backend/jobs/organizer_queue.py](file:///e:/Projects/02_AI_Apps/MemoryChat/backend/jobs/organizer_queue.py#L19-L28), [backend/jobs/organizer_queue.py](file:///e:/Projects/02_AI_Apps/MemoryChat/backend/jobs/organizer_queue.py#L188-L206)
- Modify: [backend/ml/gate_service.py](file:///e:/Projects/02_AI_Apps/MemoryChat/backend/ml/gate_service.py#L345-L361)
- Test: [backend/tests/test_organizer_queue_and_gate.py](file:///e:/Projects/02_AI_Apps/MemoryChat/backend/tests/test_organizer_queue_and_gate.py)

**Interfaces:**
- Consumes: `TurnOrganizer.organize_batch(..., auto_apply_notes: bool = False)`
- Produces: `EpisodeRecord.model_binding` persists `"auto_apply_notes": "true" | "false"` in `model_binding_json`; `OrganizerQueue` groups jobs by `(space_id, conversation_id, binding_key, auto_apply_notes)` and forwards `auto_apply_notes` on retry/manual organize.

- [ ] **Step 1: Write failing tests for queue `auto_apply_notes` retry and mixed third-person explicit remember**

Add to `backend/tests/test_organizer_queue_and_gate.py`:
```python
def test_organizer_queue_retry_preserves_auto_apply_notes(tmp_path):
    # Create an episode with model_binding={..., "auto_apply_notes": "true"} marked failed -> retry -> queue processes it
    # Assert organizer.organize_batch was called with auto_apply_notes=True and note_section was directly created (not note_suggestion)

def test_gate_service_explicit_remember_with_mixed_third_person_extracts_self_clause():
    # "请记住我有个室友叫小王，我平时写 Python" -> bypassed=True, label="profile", "Python" in triggered_clause, "小王" not in triggered_clause

def test_gate_service_explicit_remember_pure_third_person_still_skips():
    # "请记住我室友喜欢用 Java" -> label="skip", bypassed=False

def test_gate_service_explicit_remember_self_reaction_passes():
    # "请记住我讨厌别人打断我说话" -> bypassed=True, label="profile"
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `python -B -m pytest backend/tests/test_organizer_queue_and_gate.py -k "preserves_auto_apply_notes or explicit_remember" -v`
Expected: FAIL (`auto_apply_notes` stripped from `model_binding`, queue calls `organize_batch` with `False`; mixed third-person returns `skip` or misses `bypassed=True`).

- [ ] **Step 3: Implement `auto_apply_notes` binding propagation and GateService mixed-clause explicit bypass**

1. In [backend/db/repos/episodes_repo.py:60-62](file:///e:/Projects/02_AI_Apps/MemoryChat/backend/db/repos/episodes_repo.py#L60-L62): expand `model_binding` whitelist to `{'provider_id', 'model', 'protocol', 'base_url', 'auto_apply_notes'}` (storing string `'true'`/`'false'`).
2. In [backend/routers/chat.py:318-323](file:///e:/Projects/02_AI_Apps/MemoryChat/backend/routers/chat.py#L318-L323): include `"auto_apply_notes": "true" if req.auto_apply_notes else "false"` in `episode_payload["model_binding"]`.
3. In [backend/jobs/organizer_queue.py:25-26,203](file:///e:/Projects/02_AI_Apps/MemoryChat/backend/jobs/organizer_queue.py#L188-L206): include `auto_apply = (self.episode.model_binding or {}).get('auto_apply_notes') == 'true'` in `_Job.group`, and in `_run_batch` pass `auto_apply_notes=(claims[0].model_binding or {}).get('auto_apply_notes') == 'true'` to `self.organizer.organize_batch(...)`.
4. In [backend/ml/gate_service.py:345-354](file:///e:/Projects/02_AI_Apps/MemoryChat/backend/ml/gate_service.py#L345-L354): inside the `_THIRD_PERSON_RE` branch, after computing `clauses` (self-owned clauses), check `if (explicit_remember or _EXPLICIT_RE.search(text)) and clauses:` — strip leading remember verb phrase (`请记住/记住/记下来/记一下/remember`) from each self-clause, filter clauses with `len >= 2`, and if non-empty return `GateDecisionTrace(model_name="explicit-rule", label="profile", confidence=1.0, probs={"skip": 0.0, "profile": 1.0, "episodic": 0.0}, latency_ms=0.0, bypassed=True, used_context=False, skipped_llm_call=False, triggered_clause="，".join(clauses)[:120])`; otherwise fall through to `score_clauses(clauses)`.

- [ ] **Step 4: Run tests to verify they pass**

Run: `python -B -m pytest backend/tests/test_organizer_queue_and_gate.py backend/tests/test_about_me_and_personas.py -v`
Expected: ALL PASS.

- [ ] **Step 5: Commit**

```bash
git add backend/db/repos/episodes_repo.py backend/routers/chat.py backend/jobs/organizer_queue.py backend/ml/gate_service.py backend/tests/test_organizer_queue_and_gate.py
git commit -m "fix(memory,gate): preserve auto_apply_notes on retry and honor explicit self-clauses"
```

---

### Task 3: 旧工具 `memory_search` 空间隔离边界 + 清理失效根目录脚本与文档说明

**Files:**
- Modify: [backend/agent/tools.py](file:///e:/Projects/02_AI_Apps/MemoryChat/backend/agent/tools.py#L80-L117)
- Modify: [backend/routers/chat.py](file:///e:/Projects/02_AI_Apps/MemoryChat/backend/routers/chat.py#L538-L548)
- Move: `scripts/start_lab.py`, `scripts/lab_model.py`, `scripts/lab_real_smoke.py` → `archive/lab_scripts/`
- Modify: [docs/HANDOFF.md](file:///e:/Projects/02_AI_Apps/MemoryChat/docs/HANDOFF.md)
- Test: [backend/tests/test_memory_boundaries.py](file:///e:/Projects/02_AI_Apps/MemoryChat/backend/tests/test_memory_boundaries.py)

**Interfaces:**
- Produces: `_memory_search` enforces space & `allow_cross_session_recall` isolation via `ctx.conversation_id`; `chat.py` disables legacy global memory tools whenever `auto_mode or (space is not None and not space.allow_cross_session_recall)`.

- [ ] **Step 1: Write failing tests for cross-space `memory_search` isolation**

Add to `backend/tests/test_memory_boundaries.py`:
```python
def test_memory_search_tool_respects_space_and_cross_session_boundaries(tmp_path):
    # Create coding conv (cross-session True) with memory + summary, and journal conv (cross-session False) with memory + summary
    # Execute memory_search with journal conv context -> returns 0 coding items and 0 coding summaries
    # Execute memory_search with coding conv context -> returns coding items, 0 journal items

def test_chat_stream_disables_legacy_memory_tools_in_isolated_space(tmp_path):
    # POST /api/chat/stream on journal conversation with auto_apply_notes=False
    # Assert upstream payload tools list contains neither memory_search nor memory_upsert nor memory_forget
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `python -B -m pytest backend/tests/test_memory_boundaries.py -k "respects_space or isolated_space" -v`
Expected: FAIL (coding memories/summaries leak into journal `memory_search`, and journal exposes legacy tools).

- [ ] **Step 3: Implement space scoping in `_memory_search` and `chat.py`, archive broken `scripts/`, update `docs/HANDOFF.md`**

1. In [backend/agent/tools.py:97-115](file:///e:/Projects/02_AI_Apps/MemoryChat/backend/agent/tools.py#L97-L115): resolve `conv = repo.get_conversation(ctx.conversation_id)` and `space = repo.get_space(conv.space_id)` if `conv and conv.space_id`. Build helper `_allowed_conv_ids` / `_message_in_scope(msg_id)` so:
   - When `space` is present and `not space.allow_cross_session_recall`: keep only memories sourced from `ctx.conversation_id` and summaries for `ctx.conversation_id`.
   - When `space` is present and `space.allow_cross_session_recall`: exclude memories whose `source_message_id` belongs to a conversation in a different `space_id`, and keep only summaries whose conversation belongs to `conv.space_id`.
2. In [backend/routers/chat.py:546](file:///e:/Projects/02_AI_Apps/MemoryChat/backend/routers/chat.py#L546): set `disable_legacy_memory_tools=auto_mode or (space is not None and not space.allow_cross_session_recall)`.
3. Move `scripts/start_lab.py`, `scripts/lab_model.py`, `scripts/lab_real_smoke.py` into `archive/lab_scripts/` and remove empty `scripts/`.
4. Add a concise architecture note in [docs/HANDOFF.md](file:///e:/Projects/02_AI_Apps/MemoryChat/docs/HANDOFF.md) clarifying Option B's single-space frontend (`coding`) paired with backend multi-space isolation.

- [ ] **Step 4: Run tests (including legacy `test_agent_and_bge.py` to guarantee zero regressions)**

Run: `python -B -m pytest backend/tests/test_memory_boundaries.py backend/tests/test_agent_and_bge.py -v`
Expected: ALL PASS.

- [ ] **Step 5: Commit**

```bash
git add backend/agent/tools.py backend/routers/chat.py backend/tests/test_memory_boundaries.py archive/lab_scripts scripts docs/HANDOFF.md
git commit -m "fix(security,repo): enforce space isolation in memory_search and archive legacy lab scripts"
```

---

### Task 4: 前端 `note_count` 同步递减、抽屉 Tab 状态提升与 `DocumentsTab` 2MB 前置保护

**Files:**
- Modify: [frontend/src/store/slices/spaceSlice.ts](file:///e:/Projects/02_AI_Apps/MemoryChat/frontend/src/store/slices/spaceSlice.ts#L84-L160), [frontend/src/store/slices/spaceSlice.ts](file:///e:/Projects/02_AI_Apps/MemoryChat/frontend/src/store/slices/spaceSlice.ts#L552-L561)
- Modify: [frontend/src/components/MemoryDrawer.tsx](file:///e:/Projects/02_AI_Apps/MemoryChat/frontend/src/components/MemoryDrawer.tsx#L9-L25)
- Modify: [frontend/src/components/memory/DocumentsTab.tsx](file:///e:/Projects/02_AI_Apps/MemoryChat/frontend/src/components/memory/DocumentsTab.tsx#L1-L45)
- Test: [frontend/src/__tests__/SpaceNotebook.test.tsx](file:///e:/Projects/02_AI_Apps/MemoryChat/frontend/src/__tests__/SpaceNotebook.test.tsx)

**Interfaces:**
- Produces: `SpaceSlice.drawerTab: 'notebook' | 'episodes' | 'documents'`, `setDrawerTab(tab)`, `openDrawerTab(tab)` (consumed by Task 8's `+` menu「添加参考资料」action).

- [ ] **Step 1: Write failing frontend tests**

Add to `frontend/src/__tests__/SpaceNotebook.test.tsx`:
- Archiving a note section decrements `spaces.find(s => s.id === 'coding')?.note_count` by 1 immediately.
- Calling `openDrawerTab('documents')` opens `MemoryDrawer` with「参考资料」tab active (`aria-pressed="true"`).
- Uploading a file larger than 2 MB in `DocumentsTab` shows size-limit error without invoking `POST /api/spaces/coding/documents`.

- [ ] **Step 2: Run Vitest to verify failure**

Run: `cd frontend && npx vitest run src/__tests__/SpaceNotebook.test.tsx`
Expected: FAIL on the 3 new assertions.

- [ ] **Step 3: Implement `drawerTab` lift, `note_count` decrement, and 2MB document guard**

1. In `spaceSlice.ts`: export `DrawerTab = 'notebook' | 'episodes' | 'documents'`; add `drawerTab: 'notebook'`, `setDrawerTab`, `openDrawerTab: (tab) => set({ drawerOpen: true, drawerTab: tab })`; in `archiveNoteSection`, call `updateSpaceCounts(spaceId, { note_count: Math.max(0, (get().spaces.find(s => s.id === spaceId)?.note_count ?? 1) - 1) })`.
2. In `MemoryDrawer.tsx`: replace local `const [tab, setTab] = useState<DrawerTab>('notebook')` with `drawerTab` / `setDrawerTab` from `useChatStore()`.
3. In `DocumentsTab.tsx`: before `await file.text()`, check `if (file.size > 2 * 1024 * 1024)` -> set inline error `"文件超过 2 MB 上限，请拆分后导入。"` and return early.

- [ ] **Step 4: Run Vitest to verify pass**

Run: `cd frontend && npx vitest run`
Expected: ALL PASS.

- [ ] **Step 5: Commit**

```bash
git add frontend/src/store/slices/spaceSlice.ts frontend/src/components/MemoryDrawer.tsx frontend/src/components/memory/DocumentsTab.tsx frontend/src/__tests__/SpaceNotebook.test.tsx
git commit -m "fix(ui): sync note_count on archive, lift drawerTab, and cap document upload size"
```

---

## Workstream 2：Gemini 网页端风格多模态图片对话

### Task 5: 后端独立附件存储 `AttachmentStore`（`attachments.db` + 磁盘文件）与 `/api/attachments` 路由

**Files:**
- Create: `backend/db/attachments_store.py`
- Create: `backend/routers/attachments.py`
- Modify: [backend/contracts.py](file:///e:/Projects/02_AI_Apps/MemoryChat/backend/contracts.py) (add `AttachmentRecord` & `MessageRecord.attachments`)
- Modify: [backend/routers/api.py](file:///e:/Projects/02_AI_Apps/MemoryChat/backend/routers/api.py)
- Modify: [backend/routers/conversations.py](file:///e:/Projects/02_AI_Apps/MemoryChat/backend/routers/conversations.py)
- Modify: [backend/main.py](file:///e:/Projects/02_AI_Apps/MemoryChat/backend/main.py)
- Test: `backend/tests/test_attachments.py`

**Interfaces:**
- Produces:
  - `AttachmentRecord(id, conversation_id, message_id, filename, mime_type, size_bytes, width, height, rel_path, created_at)` with `to_dict()` exposing `url: f"/api/attachments/{self.id}"` (omitting internal `rel_path`).
  - `AttachmentStore(root_dir: Path)`:
    - `save_image(data: bytes, filename: str, *, width: int = 0, height: int = 0, conversation_id: str = "") -> AttachmentRecord`
    - `get(att_id: str) -> AttachmentRecord | None`
    - `read_bytes(att_id: str) -> tuple[AttachmentRecord, bytes] | None`
    - `to_data_url(att_id: str) -> str | None`
    - `bind_to_message(att_ids: Sequence[str], *, conversation_id: str, message_id: str) -> list[AttachmentRecord]`
    - `list_for_conversation(conversation_id: str) -> dict[str, list[AttachmentRecord]]`
    - `delete_for_conversation(conversation_id: str) -> int`
    - `cleanup_orphans(max_age_seconds: int = 3600) -> int`
  - HTTP API: `POST /api/attachments`, `GET /api/attachments/{att_id}`.

- [ ] **Step 1: Write failing tests in `backend/tests/test_attachments.py`**

Test cases (all using `tmp_path` so real `backend/data/` is untouched):
1. `test_upload_and_fetch_valid_png_jpeg_webp_gif`: magic-byte sniffing detects real MIME, returns `200` + `url` + `X-Content-Type-Options: nosniff` + exact bytes.
2. `test_rejects_spoofed_magic_bytes_oversized_and_invalid_base64`: HTML bytes named `evil.png` -> `400`; > 8 MB payload -> `400`; corrupt base64 -> `400`.
3. `test_rejects_path_traversal_on_get`: `GET /api/attachments/..%2Fsecret` and invalid IDs -> `404`.
4. `test_bind_prevents_cross_conversation_stealing`: binding `att_id` already bound to `conv_a` onto `conv_b` raises `ValueError`.
5. `test_messages_include_attachments_and_delete_conversation_cleans_disk`: `GET /api/conversations/{id}/messages` returns `attachments`, `DELETE /api/conversations/{id}` removes both DB rows and physical files.
6. `test_cleanup_orphans_removes_old_unbound_uploads`: unbound attachment older than cutoff is deleted from DB and disk; bound attachment is kept.

- [ ] **Step 2: Run test to verify failure**

Run: `python -B -m pytest backend/tests/test_attachments.py -v`
Expected: FAIL (`ModuleNotFoundError: No module named 'db.attachments_store'`).

- [ ] **Step 3: Implement `AttachmentRecord`, `AttachmentStore`, `/api/attachments` router, and wire into `main.py` / `api.py` / `conversations.py`**

Key constraints:
- Derive `attachments_root = repo.db_path.parent / "attachments"`.
- Sniff magic bytes (`\x89PNG\r\n\x1a\n` -> `image/png`; `\xff\xd8\xff` -> `image/jpeg`; `RIFF....WEBP` -> `image/webp`; `GIF87a`/`GIF89a` -> `image/gif`).
- Strict `att_id` regex `^att_[0-9a-f]{16}$`; validate `(self.root_dir / rel_path).resolve().is_relative_to(self.root_dir.resolve())`.
- `attachments.db` opens with `timeout=15.0`, `PRAGMA journal_mode = WAL`, `PRAGMA busy_timeout = 15000`.
- `main.py` calls `attachment_store.cleanup_orphans()` on startup lifespan (non-fatal if empty/read-only) and passes `attachment_store` into `build_api_router`.
- `conversations.py`: `list_messages` enriches returned dicts with `attachments` grouped by `message_id`; `remove_conversation` calls `attachment_store.delete_for_conversation(conv_id)`.

- [ ] **Step 4: Run tests to verify pass**

Run: `python -B -m pytest backend/tests/test_attachments.py backend/tests/test_repository.py -v`
Expected: ALL PASS (including v3 schema checks unchanged!).

- [ ] **Step 5: Commit**

```bash
git add backend/contracts.py backend/db/attachments_store.py backend/routers/attachments.py backend/routers/api.py backend/routers/conversations.py backend/main.py backend/tests/test_attachments.py
git commit -m "feat(backend): add isolated AttachmentStore and /api/attachments endpoints"
```

---

### Task 6: 后端多模态消息编码、`AgentRunner` / `provider.py` 视觉兼容与记忆协同

**Files:**
- Modify: [backend/routers/schemas.py](file:///e:/Projects/02_AI_Apps/MemoryChat/backend/routers/schemas.py#L183-L210)
- Modify: [backend/llm/provider.py](file:///e:/Projects/02_AI_Apps/MemoryChat/backend/llm/provider.py#L246-L270)
- Modify: [backend/agent/runner.py](file:///e:/Projects/02_AI_Apps/MemoryChat/backend/agent/runner.py#L91-L125)
- Modify: [backend/routers/chat.py](file:///e:/Projects/02_AI_Apps/MemoryChat/backend/routers/chat.py#L88-L120), [backend/routers/chat.py](file:///e:/Projects/02_AI_Apps/MemoryChat/backend/routers/chat.py#L250-L355), [backend/routers/chat.py](file:///e:/Projects/02_AI_Apps/MemoryChat/backend/routers/chat.py#L535-L565)
- Modify: [backend/memory/turn_organizer.py](file:///e:/Projects/02_AI_Apps/MemoryChat/backend/memory/turn_organizer.py#L260-L280)
- Test: `backend/tests/test_multimodal_chat.py`

**Interfaces:**
- Consumes: `AttachmentStore.bind_to_message`, `AttachmentStore.to_data_url`, `AttachmentStore.list_for_conversation`
- Produces:
  - `ChatStreamRequest(content: str = "", attachment_ids: list[str] = [])`
  - `AgentRunner.run_turn(..., user_image_data_urls: list[str] | None = None)`
  - SSE `done` payload stays backward-compatible and `messages` endpoint returns bound `attachments`.

- [ ] **Step 1: Write failing tests in `backend/tests/test_multimodal_chat.py`**

Test cases:
1. `test_multimodal_stream_sends_openai_image_url_parts`: upload PNG -> `POST /api/chat/stream` with text + `attachment_ids` -> assert mock upstream received `messages[-1]["content"]` as list containing `{"type": "text", ...}` and `{"type": "image_url", "image_url": {"url": "data:image/png;base64,..."}}`, and `GET /api/conversations/{id}/messages` returns the bound attachment.
2. `test_image_only_turn_succeeds_titles_and_does_not_pollute_about_me`: `content=""`, 1 image, `auto_apply_notes=True` -> `200` SSE done, conversation auto-title becomes `"图片对话"`, episode content contains `"[附 1 张图片]"`, and `关于我.md` has 0 new auto notes added.
3. `test_empty_content_and_no_attachments_rejected_422`: `content="  "`, `attachment_ids=[]` -> `422`.
4. `test_incognito_image_turn_creates_no_episode`: `memory_enabled=False`, 1 image -> streams reply, creates 0 episodes.
5. `test_text_only_model_vision_error_returns_friendly_chinese_notice`: mock upstream returns HTTP `400` `{"error": {"message": "unknown variant image_url, expected text"}}` -> SSE `error` frame contains `"当前所选模型不支持图片输入"` and contains no API key; pending turn marked `failed`.
6. `test_cross_conversation_attachment_id_rejected_400`: attachment bound to `conv_a` passed to `conv_b` -> `400` before calling upstream LLM.
7. `test_history_annotations_preserve_past_image_marker`: second text-only turn in same conversation includes `[用户附带了 1 张图片]` in history text without re-sending old base64 payload.

- [ ] **Step 2: Run tests to verify failure**

Run: `python -B -m pytest backend/tests/test_multimodal_chat.py -v`
Expected: FAIL.

- [ ] **Step 3: Implement multimodal request validation, OpenAI `image_url` assembly, vision fallback error, and memory coordination**

1. `schemas.py`: `ChatStreamRequest.content: str = Field(default="", max_length=16000)`, `attachment_ids: list[str] = Field(default_factory=list, max_length=4)`; `@model_validator` enforces `bool(self.content.strip()) or bool(self.attachment_ids)`.
2. `runner.py`: add optional `user_image_data_urls: list[str] | None = None` to `run_turn()`. When non-empty, build `user_payload = [{"type": "text", "text": live_user_content or "请结合图片回答。"}, *[{"type": "image_url", "image_url": {"url": url}} for url in user_image_data_urls]]`; otherwise keep string `live_user_content`.
3. `provider.py`: in `_stream_once`, when `resp.status_code in {400, 422}` and any message in `messages` has list `content` containing `"image_url"`, inspect up to 16 KB of error JSON; if error reason matches vision-unsupported keywords (`image_url`, `does not support image`, `vision`, `multimodal`, `unknown variant`, `expected a string`), raise `LLMProviderError("当前所选模型不支持图片输入，请切换到支持视觉/多模态的模型。")`.
4. `chat.py`: accept optional `attachment_store: AttachmentStore | None = None`. Validate `req.attachment_ids` BEFORE adding user message (all IDs must exist and be unbound or already belong to `conv.id`, else HTTP `400`); bind after `user = repo.add_message(...)`; encode `user_image_data_urls`; annotate prior image-bearing history messages with `[用户附带了 N 张图片]` text suffix; set auto-title fallback `(req.content[:20] if req.content else "图片对话")`; append `[附 N 张图片]` in `episode_payload["content"]`.
5. `turn_organizer.py`: in `_organize_note` (or before calling `_organize_note`), if `not turn.user.content.strip()`, skip Gate/note extraction cleanly so pure image turns remain valid episodes without empty-string note updates.

- [ ] **Step 4: Run tests (new multimodal + full backend suite)**

Run: `python -B -m pytest backend/tests/test_multimodal_chat.py backend/tests -v`
Expected: ALL PASS.

- [ ] **Step 5: Commit**

```bash
git add backend/routers/schemas.py backend/llm/provider.py backend/agent/runner.py backend/routers/chat.py backend/memory/turn_organizer.py backend/tests/test_multimodal_chat.py
git commit -m "feat(chat): support multimodal image turns, vision error fallback, and memory synergy"
```

---

### Task 7: 前端图片压缩工具、API 客户端与 Store 多模态发送流

**Files:**
- Create: `frontend/src/utils/imageAttachment.ts`
- Modify: [frontend/src/types.ts](file:///e:/Projects/02_AI_Apps/MemoryChat/frontend/src/types.ts)
- Modify: [frontend/src/api.ts](file:///e:/Projects/02_AI_Apps/MemoryChat/frontend/src/api.ts)
- Modify: [frontend/src/store/slices/conversationSlice.ts](file:///e:/Projects/02_AI_Apps/MemoryChat/frontend/src/store/slices/conversationSlice.ts#L209-L315)
- Test: `frontend/src/__tests__/MultimodalChat.test.tsx` (Part 1: utils + store)

**Interfaces:**
- Produces:
  - `types.ts`:
    - `MessageAttachment { id: string; filename: string; mime_type: string; size_bytes: number; width: number; height: number; url: string; created_at?: string }`
    - `PendingImageAttachment { localId: string; file: File; filename: string; mimeType: string; previewUrl: string; dataBase64: string; width: number; height: number; sizeBytes: number }`
    - `ChatMessage.attachments?: MessageAttachment[]`
    - `ChatStreamParams.attachment_ids?: string[]`
  - `utils/imageAttachment.ts`:
    - `MAX_IMAGES_PER_MESSAGE = 4`, `MAX_IMAGE_BYTES = 8 * 1024 * 1024`, `ALLOWED_IMAGE_TYPES`
    - `prepareImageFile(file: File): Promise<PendingImageAttachment>` (validates MIME & size, compresses oversized non-GIF images > 1920px or > 2MB via Canvas with safe fallback when Canvas is unavailable in jsdom, computes base64 + `previewUrl`)
    - `revokePendingImages(items: PendingImageAttachment[]): void`
  - `api.ts`: `uploadAttachment(payload: { filename: string; mime_type: string; data_base64: string; width: number; height: number; conversation_id?: string }): Promise<MessageAttachment>`
  - `conversationSlice.ts`: `sendMessage(raw: string, accepted?: () => void, pendingImages?: PendingImageAttachment[]): Promise<void>`

- [ ] **Step 1: Write failing tests for `prepareImageFile` and `sendMessage` with images**

Add to `frontend/src/__tests__/MultimodalChat.test.tsx`:
- Rejects unsupported file type (`application/pdf` / `image/svg+xml`) and > 8MB image with readable Chinese error.
- `sendMessage('', accepted, [pendingImage])` creates conversation (if needed), uploads via `POST /api/attachments`, attaches optimistic `attachments` to the user bubble, passes `attachment_ids` to `POST /api/chat/stream`, and allows empty `content`.

- [ ] **Step 2: Run Vitest to verify failure**

Run: `cd frontend && npx vitest run src/__tests__/MultimodalChat.test.tsx`
Expected: FAIL.

- [ ] **Step 3: Implement `imageAttachment.ts`, `types.ts`, `api.ts`, and `conversationSlice.ts`**

- Keep `sendMessage` backward-compatible when `pendingImages` is omitted or empty.
- Upload attachments sequentially/parallel via `Promise.all` right after ensuring `convId` exists; if upload fails before stream starts, reset `streaming: false` and show clear `notice` so user keeps their draft images!
- Once uploaded, replace local `previewUrl` with persisted `/api/attachments/<id>` URL on the optimistic user message and revoke temporary blob URLs cleanly.

- [ ] **Step 4: Run Vitest to verify pass**

Run: `cd frontend && npx vitest run src/__tests__/MultimodalChat.test.tsx`
Expected: ALL PASS.

- [ ] **Step 5: Commit**

```bash
git add frontend/src/utils/imageAttachment.ts frontend/src/types.ts frontend/src/api.ts frontend/src/store/slices/conversationSlice.ts frontend/src/__tests__/MultimodalChat.test.tsx
git commit -m "feat(frontend): add image preparation utility, upload API, and multimodal send flow"
```

---

### Task 8: Gemini 网页端风格输入区（`ChatComposer` `+` 菜单、缩略图条、粘贴与拖拽）

**Files:**
- Modify: [frontend/src/components/chat/ChatComposer.tsx](file:///e:/Projects/02_AI_Apps/MemoryChat/frontend/src/components/chat/ChatComposer.tsx)
- Test: `frontend/src/__tests__/MultimodalChat.test.tsx` (Part 2: composer interactions)

**Interfaces:**
- Consumes: `prepareImageFile`, `revokePendingImages`, `MAX_IMAGES_PER_MESSAGE`, `useChatStore().openDrawerTab('documents')`, `sendMessage(text, accepted, pendingImages)`

- [ ] **Step 1: Write failing tests for Gemini-style `ChatComposer` interactions**

Add to `frontend/src/__tests__/MultimodalChat.test.tsx`:
1. Clicking `+` button (`添加图片或参考资料`) opens menu with「上传图片」and「添加参考资料」; clicking「添加参考资料」calls `openDrawerTab('documents')` and closes menu.
2. Selecting or pasting (`clipboardData`) a PNG image displays thumbnail preview with remove (`移除图片`) button and enables send button even with empty textarea.
3. Adding 5 images caps at 4 and displays a non-blocking notice (`最多支持附带 4 张图片`).
4. Submitting clears both textarea and pending thumbnail strip cleanly.

- [ ] **Step 2: Run Vitest to verify failure**

Run: `cd frontend && npx vitest run src/__tests__/MultimodalChat.test.tsx`
Expected: FAIL.

- [ ] **Step 3: Implement Gemini-style `+` menu, thumbnail strip, paste & drag-drop in `ChatComposer.tsx`**

- Replace disabled `<Paperclip />` with circular `+` (`Plus`) menu button (`aria-haspopup="menu"`, `aria-expanded`, `Escape` + outside-click dismiss, focus restoration).
- Hidden `<input type="file" accept="image/png,image/jpeg,image/webp,image/gif" multiple>` wired to「上传图片」.
- Above `<textarea>`, render horizontal 64×64 rounded thumbnail strip (`rounded-xl border object-cover`) with hover/focus-visible top-right `×` button (`aria-label="移除图片 <filename>"`).
- Add `onPaste` (extract image items without interrupting text paste) and `onDragOver`/`onDragLeave`/`onDrop` with clean dashed overlay `"松开即可添加图片（最多 4 张）"`.
- Revoke remaining `previewUrl` object URLs on unmount; allow submitting when `input.trim() || pendingImages.length > 0`.

- [ ] **Step 4: Run Vitest to verify pass**

Run: `cd frontend && npx vitest run`
Expected: ALL PASS.

- [ ] **Step 5: Commit**

```bash
git add frontend/src/components/chat/ChatComposer.tsx frontend/src/__tests__/MultimodalChat.test.tsx
git commit -m "feat(ui): add Gemini-style + menu, thumbnail strip, paste, and drag-drop in ChatComposer"
```

---

### Task 9: Gemini 风格消息图卡、`ImageLightbox` 原生 `<dialog>` 全屏灯箱与 `MarkdownRenderer` 图片渲染

**Files:**
- Create: `frontend/src/components/chat/ImageLightbox.tsx`
- Modify: [frontend/src/components/chat/MessageList.tsx](file:///e:/Projects/02_AI_Apps/MemoryChat/frontend/src/components/chat/MessageList.tsx)
- Modify: [frontend/src/components/MarkdownRenderer.tsx](file:///e:/Projects/02_AI_Apps/MemoryChat/frontend/src/components/MarkdownRenderer.tsx)
- Modify: [frontend/src/index.css](file:///e:/Projects/02_AI_Apps/MemoryChat/frontend/src/index.css)
- Test: `frontend/src/__tests__/MultimodalChat.test.tsx` (Part 3: display + lightbox + markdown images)

**Interfaces:**
- Produces:
  - `LightboxImage { url: string; alt: string; filename?: string }`
  - `ImageLightbox({ images, activeIndex, onClose, onNavigate }: { images: LightboxImage[]; activeIndex: number | null; onClose: () => void; onNavigate: (index: number) => void })`
  - `MarkdownRenderer({ content, streaming, onImageClick }: { content: string; streaming?: boolean; onImageClick?: (img: LightboxImage) => void })`

- [ ] **Step 1: Write failing tests for Gemini message grid, lightbox dialog, and safe Markdown images**

Add to `frontend/src/__tests__/MultimodalChat.test.tsx`:
1. Single user attachment renders right-aligned image card above user text pill; image-only user message omits empty text pill.
2. Multiple user attachments (2–4) render in 2-column grid; clicking an image opens native `<dialog>` lightbox with counter `1 / 2`, next/prev navigation (`ArrowRight`/`ArrowLeft` & buttons), download link, and close button.
3. `MarkdownRenderer` renders `![图表](https://example.com/chart.png)` and `![本地](/api/attachments/att_1234567890abcdef)` as clickable rounded images, while refusing `![xss](javascript:alert(1))` and `![inline](data:text/html,abc)` as plain text.

- [ ] **Step 2: Run Vitest to verify failure**

Run: `cd frontend && npx vitest run src/__tests__/MultimodalChat.test.tsx`
Expected: FAIL.

- [ ] **Step 3: Implement `ImageLightbox.tsx`, `index.css` modal dialog rules, `MessageList.tsx` Gemini cards, and `MarkdownRenderer.tsx` image support**

1. `ImageLightbox.tsx` (Modern Web Guidance `dialog` + `light-dismiss-a-dialog`):
   - Native `<dialog ref={dialogRef} className="mc-lightbox" aria-label="图片预览" {...({ closedby: 'any' } as Record<string, string>)}>`.
   - Open with `dialog.showModal()` when `activeIndex !== null` (fallback to setting `open` attribute only if `typeof dialog.showModal !== 'function'` in jsdom); listen to native `close` event to invoke `onClose()`; NEVER add redundant `role="dialog"`, `aria-modal`, `Esc` listener, or `document.body.style.overflow = 'hidden'`.
   - Include mandatory Safari light-dismiss fallback when `!('closedBy' in HTMLDialogElement.prototype)` using `pointerdown` + `pointerup` bounding-rect check.
   - Include visible close `<button type="button" aria-label="关闭预览">`, download `<a href={current.url} download={current.filename || 'image'}>`, image counter `1 / N`, and prev/next buttons + `ArrowLeft`/`ArrowRight` navigation when `images.length > 1`.
2. `index.css`:
   - `dialog.mc-lightbox:modal { overscroll-behavior: contain; }`
   - `dialog.mc-lightbox::backdrop { overflow: hidden; overscroll-behavior: contain; background-color: rgba(0, 0, 0, 0.82); backdrop-filter: blur(8px); }`
   - Scope `display: flex` strictly to `dialog.mc-lightbox[open]` (never unconditionally on `dialog`).
3. `MessageList.tsx`:
   - Render user `message.attachments` right-aligned ABOVE the user text bubble (single image `max-w-[280px] max-h-[280px] rounded-2xl`; 2–4 images `grid-cols-2 gap-1.5 max-w-[300px]`, each `h-32 rounded-xl object-cover`). Only render text capsule when `message.content.trim().length > 0`.
   - Wire clicking user images or assistant Markdown images into a shared `lightboxState` (`images`, `index`).
4. `MarkdownRenderer.tsx`:
   - Add safe image URL check (`isSafeImageUrl`: allows `^https?:\/\/` or `^\/api\/attachments\/att_[0-9a-f]{16}$`).
   - Match `![alt](url)` in inline/standalone image lines and render rounded clickable image button with `loading="lazy"` and `decoding="async"`.

- [ ] **Step 4: Run Vitest + TypeScript production build**

Run: `cd frontend && npx vitest run && npm run build`
Expected: ALL Vitest suites PASS, `tsc -b && vite build` exits 0.

- [ ] **Step 5: Commit**

```bash
git add frontend/src/components/chat/ImageLightbox.tsx frontend/src/components/chat/MessageList.tsx frontend/src/components/MarkdownRenderer.tsx frontend/src/index.css frontend/src/__tests__/MultimodalChat.test.tsx
git commit -m "feat(ui): add Gemini-style image cards, native dialog lightbox, and Markdown image rendering"
```

---

### Task 10: 全仓回归验证、真机浏览器视觉验收与文档同步

**Files:**
- Modify: [README.md](file:///e:/Projects/02_AI_Apps/MemoryChat/README.md), [docs/HANDOFF.md](file:///e:/Projects/02_AI_Apps/MemoryChat/docs/HANDOFF.md)

- [ ] **Step 1: Run full backend + ML + frontend automated test suites and build**

Run:
```powershell
python -B -m pytest backend/tests ml_experiments/tests -v
cd frontend; npx vitest run; npm run build
```
Expected: 0 failures, 0 warnings/build errors; verify `backend/data/memorychat.db` stays at `PRAGMA user_version = 3` untouched.

- [ ] **Step 2: Live browser visual & E2E verification (`browser` subagent)**

Start local backend (`127.0.0.1:8000`) and frontend (`127.0.0.1:5173`), then delegate to `browser` subagent to visually inspect & screenshot:
1. `+` menu pop-up (both「上传图片」and「添加参考资料」jumping to right drawer Documents tab).
2. Staging 2 images in `ChatComposer` (64×64 rounded thumbnail strip + remove button).
3. Sending a real multimodal image turn -> Gemini-style right-aligned image grid above text capsule.
4. Clicking image -> dark frosted native `<dialog>` lightbox, switching images, dismissing via backdrop/`Esc`.
5. Reloading the page -> verifying persisted images still render cleanly from `/api/attachments/{id}`.

- [ ] **Step 3: Sync documentation and final commit**

Update [README.md](file:///e:/Projects/02_AI_Apps/MemoryChat/README.md) and [docs/HANDOFF.md](file:///e:/Projects/02_AI_Apps/MemoryChat/docs/HANDOFF.md) with multimodal image support, `attachments.db` local storage layout, and completed P1 audit fixes.

```bash
git add README.md docs/HANDOFF.md
git commit -m "docs: document P1 audit fixes and Gemini-style multimodal image chat"
```
