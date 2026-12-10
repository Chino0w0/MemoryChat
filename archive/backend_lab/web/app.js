'use strict';

const $ = (id) => document.getElementById(id);
const state = {
  data: null, space: null, conversation: null, tab: 'context', loading: true, stateError: '',
  epoch: 0, read: 0, controller: null, poll: null, create: null,
  older: [], loadingOlder: false, pending: new Map(), drafts: new Map(), notebooks: new Map(), activeWrites: new Set(),
};

function el(tag, className, text) {
  const node = document.createElement(tag);
  if (className) node.className = className;
  if (text != null) node.textContent = String(text);
  return node;
}

function button(label, handler, style = '') {
  const control = el('button', 'button' + (style ? ' ' + style : ''), label);
  control.type = 'button';
  control.addEventListener('click', handler);
  return control;
}

const idOf = (value) => value == null ? null : String(value);
const conversationKey = (space = state.space, conversation = state.conversation) => JSON.stringify([space, conversation]);
const sameScope = (space, conversation, epoch) => state.space === space && state.conversation === conversation && state.epoch === epoch;
const spacePath = (space, tail) => '/spaces/' + encodeURIComponent(space) + '/' + tail;
const routeId = (value) => encodeURIComponent(String(value));
const DEEPSEEK = { base_url: 'https://api.deepseek.com', model: 'deepseek-v4-pro' };
const isDeepSeek = (model) => model?.provider === 'deepseek';
const needsKey = (model) => isDeepSeek(model) && model.has_key !== true;
const modelReady = (model) => Boolean(model?.configured) && !needsKey(model);

async function api(path, { method = 'GET', body, signal } = {}) {
  const response = await fetch('/api' + path, {
    method, signal, mode: 'same-origin', redirect: 'error', headers: body === undefined ? { Accept: 'application/json' } : { Accept: 'application/json', 'Content-Type': 'application/json' },
    body: body === undefined ? undefined : JSON.stringify(body), cache: 'no-store',
  });
  const json = response.status === 204 ? null : await response.json().catch(() => null);
  if (!response.ok) {
    const detail = json?.detail ?? json?.message;
    throw new Error(typeof detail === 'string' && detail ? detail : '请求失败（HTTP ' + response.status + '）');
  }
  if (response.status !== 204 && json === null) throw new Error('工作台未返回有效的 JSON。');
  return json;
}

let noticeTimer;
function notice(message) {
  clearTimeout(noticeTimer);
  $('notice').textContent = message;
  noticeTimer = setTimeout(() => { $('notice').textContent = ''; }, 5200);
}

function setView(view) {
  $('workspace').dataset.view = view;
  for (const item of document.querySelectorAll('[data-view]:is(button)')) {
    item.setAttribute('aria-pressed', String(item.dataset.view === view));
  }
}

function draft() {
  const key = conversationKey();
  if (!state.drafts.has(key)) state.drafts.set(key, { text: '', memory: true });
  return state.drafts.get(key);
}

function applyDraft() {
  const current = draft();
  $('chat-input').value = current.text;
  $('memory-allowed').checked = current.memory;
  syncComposer();
}

function syncComposer() {
  const model = state.data?.model;
  const ready = !state.loading && !state.stateError && state.space != null && modelReady(model);
  const current = draft();
  const needsSetup = needsKey(model);
  $('model-lock').hidden = !needsSetup;
  $('chat-form').hidden = needsSetup;
  $('memory-mode').hidden = needsSetup;
  $('cloud-notice').hidden = !isDeepSeek(model) || needsSetup;
  if (!needsSetup) $('quick-key').value = '';
  $('cloud-notice').textContent = current.memory
    ? '发送给 DeepSeek：本轮问题、符合条件的近期对话及命中资料（如有）。'
    : '本轮记忆关闭时，仍会把本轮问题发送给 DeepSeek。';
  if (isDeepSeek(model) && !model.allow_remote_organizer) $('cloud-notice').textContent += ' 云端整理关闭；允许记忆的轮次仍可在本地留下经历。';
  const pending = state.pending.has(conversationKey());
  const deleting = state.conversation !== null && state.activeWrites.has('/conversations/' + routeId(state.conversation));
  $('chat-input').disabled = !ready;
  $('memory-allowed').disabled = !ready;
  $('send').disabled = !ready || pending || deleting || !draft().text.trim();
  $('send').firstChild.textContent = pending ? '等待回复 ' : '发送 ';
  $('chat-error').textContent = draft().error ?? '';
  $('memory-mode').textContent = draft().memory ? '允许本轮使用空间记忆并生成记忆记录。' : '本轮不使用或生成空间记忆；原文仍保留在此会话。';
}

function schedulePoll() {
  clearTimeout(state.poll);
  if (state.data?.context?.processing && !state.loading) {
    state.poll = setTimeout(() => void loadState({ quiet: true }), 1300);
  }
}

async function loadState({ quiet = false } = {}) {
  const epoch = state.epoch;
  const read = ++state.read;
  const keep = () => epoch === state.epoch && read === state.read;
  clearTimeout(state.poll);
  state.controller?.abort();
  const controller = new AbortController();
  state.controller = controller;
  const query = new URLSearchParams();
  if (state.space !== null) query.set('space_id', state.space);
  if (state.conversation !== null) query.set('conversation_id', state.conversation);
  try {
    const next = await api('/state' + (query.size ? '?' + query : ''), { signal: controller.signal });
    if (!keep()) return;
    const oldKey = conversationKey();
    if (state.older.length && state.conversation === idOf(next.active_conversation_id) && next.turns?.length) {
      const first = next.turns[0].seq;
      state.older.push(...(state.data?.turns ?? []).filter(t => t.seq < first));
    }
    state.space = idOf(next.active_space_id);
    state.conversation = idOf(next.active_conversation_id);
    state.data = next;
    state.loading = false;
    state.stateError = '';
    render({ bottom: oldKey !== conversationKey() });
    if (oldKey !== conversationKey()) applyDraft();
  } catch (error) {
    if (!keep() || error.name === 'AbortError') return;
    state.loading = false;
    if (!quiet || !state.data) {
      state.stateError = error.message;
      render();
    }
  } finally {
    if (keep()) schedulePoll();
  }
}

function selectScope(space, conversation = null) {
  state.space = idOf(space);
  state.conversation = idOf(conversation);
  state.epoch += 1;
  state.older = [];
  state.loadingOlder = false;
  state.loading = true;
  state.stateError = '';
  if (state.data) state.data = { spaces: state.data.spaces, conversations: state.data.conversations, model: state.data.model, embedding: state.data.embedding };
  applyDraft();
  render();
  void loadState();
}

function section(title) {
  const pane = el('section');
  pane.append(el('h3', '', title));
  return pane;
}

const muted = (text) => el('p', 'muted', text);

function renderNav(data) {
  const spaces = data.spaces ?? [];
  const conversations = (data.conversations ?? []).filter((item) => idOf(item.space_id) === state.space);
  for (const [target, items, active, label, icon, action, empty] of [
    ['spaces', spaces, state.space, 'name', '◇', (item) => selectScope(item.id), '暂无空间'],
    ['conversations', conversations, state.conversation, 'title', '◷', (item) => { selectScope(item.space_id, item.id); setView('chat'); }, '暂无会话'],
  ]) {
    const host = $(target);
    const focus = host.contains(document.activeElement) ? document.activeElement.dataset.itemId : null;
    host.replaceChildren();
    for (const item of items) {
      const control = el('button');
      control.type = 'button';
      control.dataset.itemId = idOf(item.id);
      const mark = el('span', 'nav-icon', icon);
      mark.setAttribute('aria-hidden', 'true');
      control.append(mark, el('span', '', item[label] || '未命名'));
      control.setAttribute('aria-current', String(idOf(item.id) === active));
      control.addEventListener('click', () => action(item));
      host.append(control);
      if (focus === control.dataset.itemId) control.focus({ preventScroll: true });
    }
    if (!items.length) host.append(muted(empty));
  }
  $('new-space').disabled = state.loading || Boolean(state.stateError);
  $('new-conversation').disabled = state.loading || state.space === null || state.pending.has(conversationKey(state.space, null));
  for (const id of ['rename-conversation', 'delete-conversation']) $(id).hidden = state.conversation === null || state.loading || Boolean(state.stateError);
  $('delete-conversation').disabled = state.pending.has(conversationKey()) || (state.conversation !== null && state.activeWrites.has('/conversations/' + routeId(state.conversation)));
  $('space-label').textContent = spaces.find((item) => idOf(item.id) === state.space)?.name ?? '对话';
  $('chat-title').textContent = conversations.find((item) => idOf(item.id) === state.conversation)?.title || '新对话';
  const model = data.model;
  const status = $('model-status');
  const settingsStatus = $('settings-status');
  settingsStatus.textContent = needsKey(model) ? '已预填 / 待填 Key' : (modelReady(model) && isDeepSeek(model) ? 'DeepSeek · 高思考' : '');
  settingsStatus.hidden = !settingsStatus.textContent;
  status.textContent = needsKey(model) ? 'DeepSeek 已预填 / 待填 Key'
    : modelReady(model) ? (isDeepSeek(model) ? 'DeepSeek · ' + model.model + ' · 高思考' : model.model)
    : state.loading ? '正在连接工作台…' : '尚未配置模型';
  status.parentElement.dataset.ready = String(modelReady(model));
}

// 装饰 SVG 只使用本文件内的常量；业务文本始终以 textContent 渲染。
const welcomeArt = '<svg class="welcome-art" viewBox="0 0 150 110" fill="none" aria-hidden="true"><path d="M13 85h124M26 97h98M37 28l38-16 38 16v54l-38 16-38-16V28Z" stroke="currentColor" opacity=".3"/><path d="M25 40c20 0 35 8 50 20 15-12 30-20 50-20v42c-20 0-35 7-50 17-15-10-30-17-50-17V40Z" fill="#fbfaf6" stroke="currentColor" stroke-width="1.4" stroke-linejoin="round"/><path d="M75 60v39M32 50c12 1 21 5 31 11m-31-2c12 1 21 5 31 11m-31-2c12 1 21 5 31 11m55-29c-12 1-21 5-31 11m31-2c-12 1-21 5-31 11m31-2c-12 1-21 5-31 11M75 21v21m-10-10h20m-17-7 14 14m0-14L68 39" stroke="currentColor" stroke-width="1.2" stroke-linecap="round"/></svg>';

function welcome(title, message, action) {
  const panel = el('div', 'welcome');
  panel.insertAdjacentHTML('afterbegin', welcomeArt);
  panel.append(el('h2', '', title), el('p', '', message));
  if (action) panel.append(action);
  return panel;
}

function localTime(value) {
  if (!value) return '';
  const date = new Date(value);
  return Number.isNaN(date.getTime()) ? '' : date.toLocaleString('zh-CN', { dateStyle: 'short', timeStyle: 'short' });
}

const kinds = { experience: '经历', episode: '经历', note: '笔记', notebook: '笔记', document: '文档', summary: '滚动摘要', turn: '对话', recent: '最近对话' };
function sourceList(references) {
  const details = el('details', 'sources');
  details.append(el('summary', '', '查看来源 · ' + references.length));
  for (const ref of references) {
    const item = el('div', 'entry');
    item.append(el('strong', '', [(ref.label ?? ref.source_label) ? '[' + (ref.label ?? ref.source_label) + ']' : '', ref.title || '未命名来源'].filter(Boolean).join(' ')), muted([kinds[ref.kind] ?? ref.kind ?? '来源', ref.path].filter(Boolean).join(' · ')));
    if (ref.content) item.append(el('p', '', ref.content));
    details.append(item);
  }
  return details;
}

function appendContextDetails(context, item) {
  if (!context?.notices?.length) return;
  const details = el('details', 'sources');
  details.append(el('summary', '', '本轮上下文说明'));
  const list = el('ul');
  for (const message of context.notices) list.append(el('li', '', message));
  details.append(list);
  item.append(details);
}

function turnItem(turn, pending = false) {
  const item = el('article', 'turn');
  const header = el('header');
  const mode = turn.memory_allowed ? '记忆开启' : '记忆关闭';
  header.append(el('span', 'turn-role', '你'), muted([mode, localTime(turn.created_at)].filter(Boolean).join(' · ')));
  item.append(header, el('p', 'user-turn', turn.user), el('div', 'turn-role', '助手'));
  const reply = el('p', pending ? 'assistant-turn muted' : 'assistant-turn', pending ? '正在等待模型回复…' : turn.assistant);
  if (pending) reply.setAttribute('role', 'status');
  item.append(reply);
  if (turn.references?.length) item.append(sourceList(turn.references));
  appendContextDetails(turn.context_info ?? turn.context, item);
  return item;
}

let previousTimeline = '';
function renderTimeline(data, bottom) {
  const host = $('timeline');
  const pending = state.pending.get(conversationKey());
  const turns = [...new Map([...state.older, ...(data.turns ?? [])].map(t => [t.id, t])).values()];
  const signature = JSON.stringify([state.space, state.conversation, state.stateError, state.loading, modelReady(data.model), needsKey(data.model), turns, pending?.text, pending?.memory]);
  if (signature === previousTimeline) return;
  previousTimeline = signature;
  const nearBottom = host.scrollHeight - host.scrollTop - host.clientHeight < 90;
  host.replaceChildren();
  if (state.loading) host.append(welcome('正在读取', '正在读取当前空间和会话。'));
  else if (state.stateError) host.append(welcome('无法读取工作台', state.stateError, button('重试', () => void loadState(), 'primary')));
  else {
    if (turns.length || pending) {
      if (turns[0]?.seq > 1) {
        const earlier = button('查看更早对话', async () => {
          if (state.loadingOlder) return;
          const space = state.space, cid = state.conversation, epoch = state.epoch;
          const h = host.scrollHeight, top = host.scrollTop;
          state.loadingOlder = true;
          try {
            const page = await api('/conversations/' + routeId(cid) + '/turns?before_seq=' + turns[0].seq);
            if (sameScope(space, cid, epoch)) {
              state.older = [...page.turns, ...state.older];
              renderTimeline(state.data, false);
              host.scrollTop = top + host.scrollHeight - h;
            }
          } catch (e) { if (sameScope(space, cid, epoch)) notice(e.message); }
          finally { if (sameScope(space, cid, epoch)) state.loadingOlder = false; }
        });
        host.append(earlier);
      }
      for (const turn of turns) host.append(turnItem(turn));
      if (pending && !turns.some((turn) => idOf(turn.id) === pending.turnId)) host.append(turnItem({ user: pending.text, memory_allowed: pending.memory }, true));
    } else if (needsKey(data.model)) host.append(welcome('连接 DeepSeek', '模型已选好。在下方填入你的 API Key，就可以开始对话。'));
    else if (!modelReady(data.model)) host.append(welcome('选择模型', '配置模型后，即可在当前空间开始对话。', button('选择模型', () => openModel(), 'primary')));
    else if (state.space === null) host.append(welcome('创建一个空间', '空间用于组织会话、经历、笔记和文档。', button('新建空间', () => openCreate('space'), 'primary')));
    else host.append(welcome('开始对话', state.conversation === null ? '发送第一条消息时会在当前空间创建会话。' : '从一条消息开始。你可以随时关闭本轮记忆。'));
  }
  if (bottom || pending || nearBottom) host.scrollTop = host.scrollHeight;
}

function render({ bottom = false } = {}) {
  const data = state.data ?? {};
  renderNav(data);
  renderTimeline(data, bottom);
  renderInspector(data);
  syncComposer();
}

async function send(event) {
  event.preventDefault();
  const space = state.space;
  let conversation = state.conversation;
  const epoch = state.epoch;
  const formDraft = draft();
  const text = formDraft.text.trim();
  if (!modelReady(state.data?.model) || $('send').disabled || !text) return;
  const request = { text, memory: formDraft.memory };
  let key = conversationKey(space, conversation);
  state.pending.set(key, request);
  formDraft.text = '';
  formDraft.error = '';
  applyDraft();
  render({ bottom: true });
  try {
    if (conversation === null) {
      const created = await api('/conversations', { method: 'POST', body: { space_id: space } });
      const previous = key;
      const stillOpen = sameScope(space, null, epoch);
      conversation = idOf(created.id);
      key = conversationKey(space, conversation);
      state.pending.delete(previous);
      state.pending.set(key, request);
      if (stillOpen) selectScope(space, conversation);
    }
    const result = await api('/chat', { method: 'POST', body: { conversation_id: conversation, text, memory_allowed: request.memory } });
    request.turnId = idOf(result.turn_id);
    // 响应只写入其原始会话；轮询继续以服务端状态为准。
    if (state.space === space && state.conversation === conversation && state.data) {
      const turns = state.data.turns ?? [];
      if (!turns.some((turn) => idOf(turn.id) === request.turnId)) {
        state.data.turns = [...turns, { id: result.turn_id, user: text, assistant: result.text, memory_allowed: request.memory, references: result.references, context_info: result.context }];
      }
    }
  } catch (error) {
    if (!state.drafts.has(key)) state.drafts.set(key, { text: '', memory: request.memory });
    const failedDraft = state.drafts.get(key);
    if (!failedDraft.text) failedDraft.text = text;
    failedDraft.error = '发送失败：' + error.message;
    if (state.space === space && state.conversation === conversation) applyDraft();
  } finally {
    state.pending.delete(key);
    if (state.space === space && state.conversation === conversation) {
      render({ bottom: true });
      void loadState({ quiet: Boolean(state.data) });
    } else if (state.space === space) {
      // 返回同一空间的其他会话时，只刷新当前作用域以补齐导航。
      void loadState({ quiet: true });
    }
  }
}

function contextPane(data) {
  const context = data.context ?? {};
  const pane = section('滚动摘要');
  pane.append(context.summary ? el('p', 'prose', context.summary) : muted('还没有滚动摘要。'));
  const stats = el('dl', 'context-stats');
  for (const [label, value] of [
    ['已覆盖轮数', Array.isArray(context.covered_turns) ? context.covered_turns.length : context.covered_turns],
    ['覆盖至', context.covered_through ? '第 ' + context.covered_through + ' 轮' : '—'], ['下轮近期候选数', context.recent_count],
    ['未覆盖轮数', Array.isArray(context.uncovered_turns) ? context.uncovered_turns.length : context.uncovered_turns],
  ]) stats.append(el('dt', '', label), el('dd', '', value ?? '—'));
  pane.append(stats);
  if (context.processing) {
    const status = muted('正在后台整理；此处会自动刷新。');
    status.setAttribute('role', 'status');
    pane.append(status);
  }
  if (context.last_error) {
    pane.append(el('p', 'muted danger', context.last_error));
    const target = context.last_error_turn_id;
    if (!context.processing && target != null && state.conversation !== null) {
      const conversation = state.conversation;
      pane.append(button('重试失败整理', (event) => void scopedWrite(event.currentTarget, '/conversations/' + routeId(conversation) + '/turns/' + routeId(target) + '/retry', { method: 'POST' }, '已提交重试。')));
    }
  }
  const prompt = section('上次实际发送');
  const last = context.last_prompt;
  if (last?.recent_turn_count == null) prompt.append(muted('当前会话还没有已发送的上下文。'));
  else {
    const actual = el('dl', 'context-stats');
    const retrievalNames = { none: '未使用', keyword: '词项检索', semantic: '语义检索', hybrid: '混合检索' };
    for (const [label, value] of [
      ['带入近期轮数', last.recent_turn_count], ['未带入近期轮数', last.omitted_turn_count ?? 0],
      ['使用滚动摘要', last.summary_used ? '是' : '否'],
      ['上下文裁剪', last.truncated ? '有' : '无'], ['检索方式', retrievalNames[last.retrieval_mode] ?? last.retrieval_mode ?? '—'],
    ]) actual.append(el('dt', '', label), el('dd', '', value));
    prompt.append(actual);
    if (last.notices?.length) {
      const hints = el('ul', 'muted context-hints');
      for (const text of last.notices) hints.append(el('li', '', text));
      prompt.append(hints);
    }
  }
  const retrieval = section('可用检索方式');
  const backend = data.embedding?.backend;
  if (backend) retrieval.append(muted(data.embedding.semantic ? '语义检索 · ' + backend : '词项检索 · ' + backend));
  else retrieval.append(muted('当前没有可显示的检索状态。'));
  return [pane, prompt, retrieval];
}

async function scopedWrite(control, url, request, success, onSuccess) {
  if (state.activeWrites.has(url)) return;
  const space = state.space;
  const conversation = state.conversation;
  const epoch = state.epoch;
  state.activeWrites.add(url);
  control.disabled = true;
  try {
    const response = await api(url, request);
    onSuccess?.(response);
    if (sameScope(space, conversation, epoch)) notice(success);
  } catch (error) {
    if (sameScope(space, conversation, epoch)) notice(error.message);
  } finally {
    state.activeWrites.delete(url);
    control.disabled = false;
    if (state.space === space) {
      await loadState({ quiet: true });
      if (state.tab === 'notebook') syncNotebookActions();
    }
  }
}

function askRemoval(label) {
  return window.confirm('确认删除“' + label + '”？此操作无法撤销。');
}

function episodesPane(data) {
  const space = state.space;
  const pane = section('经历记录');
  if (!data.episodes?.length) { pane.append(muted('允许记忆的对话整理后，经历会出现在这里。')); return [pane]; }
  for (const episode of data.episodes) {
    const item = el('article', 'entry');
    const header = el('header');
    header.append(el('strong', '', episode.title || '未命名经历'));
    const when = localTime(episode.created_at);
    if (when) header.append(muted(when));
    item.append(header, el('p', '', episode.content));
    const actions = el('div', 'actions');
    actions.append(button('删除经历', (event) => {
      if (askRemoval(episode.title || '该经历')) void scopedWrite(event.currentTarget, spacePath(space, 'episodes/' + routeId(episode.id)), { method: 'DELETE' }, '经历已删除。');
    }, 'danger'));
    item.append(actions);
    pane.append(item);
  }
  return [pane];
}

function download(markdown) {
  const ref = URL.createObjectURL(new Blob([markdown], { type: 'text/markdown;charset=utf-8' }));
  const link = el('a');
  link.href = ref;
  link.download = 'notebook.md';
  document.body.append(link);
  link.click();
  link.remove();
  setTimeout(() => URL.revokeObjectURL(ref), 1000);
}

function syncNotebookActions() {
  const save = $('save-notebook');
  const local = state.notebooks.get(state.space);
  if (!save || !local) return;
  save.disabled = !local.dirty || local.version !== state.data?.notebook?.version || state.activeWrites.has(spacePath(state.space, 'notebook'));
  const discard = $('discard-notebook');
  if (discard) discard.hidden = !local.dirty;
}

function notebookPane(data) {
  const space = state.space;
  const notebook = data.notebook;
  const pane = section('空间笔记');
  if (!notebook) { pane.append(muted('当前空间没有可编辑笔记。')); return [pane]; }
  let local = state.notebooks.get(space);
  if (!local?.dirty) {
    local = { text: notebook.markdown ?? '', version: notebook.version, dirty: false };
    state.notebooks.set(space, local);
  }
  const conflict = local.dirty && local.version !== notebook.version;
  pane.append(muted(conflict ? '笔记已在其他操作中更新。先导出草稿，或放弃草稿后继续编辑。' : '编辑 Markdown，保存后该笔记可用于空间记忆。'));
  const field = el('textarea', 'text-editor');
  field.value = local.text;
  field.setAttribute('aria-label', '空间笔记 Markdown');
  field.placeholder = '输入 Markdown…';
  field.addEventListener('input', () => {
    local.text = field.value;
    local.dirty = conflict || local.text !== (notebook.markdown ?? '');
    syncNotebookActions();
  });
  pane.append(field);
  const actions = el('div', 'actions');
  const discard = button('放弃草稿', () => {
    if (!window.confirm('确认放弃未保存的笔记草稿？')) return;
    state.notebooks.delete(space);
    previousInspector = '';
    renderInspector(state.data);
    $('inspector-body').querySelector('textarea')?.focus();
  });
  discard.id = 'discard-notebook';
  const url = spacePath(space, 'notebook');
  const save = button('保存笔记', (event) => {
    const text = local.text;
    void scopedWrite(event.currentTarget, url, { method: 'PUT', body: { markdown: text, version: local.version } }, '笔记已保存。', (response) => {
      if (local.text === text) local.dirty = false;
      else if (response?.version != null) local.version = response.version;
    });
  }, 'primary');
  save.id = 'save-notebook';
  discard.hidden = !local.dirty;
  save.disabled = !local.dirty || conflict || state.activeWrites.has(url);
  actions.append(save, button('导出 Markdown', () => download(field.value)), discard);
  pane.append(actions);
  const suggestions = section('笔记建议');
  if (!data.suggestions?.length) suggestions.append(muted('暂无待查看的笔记建议。'));
  for (const item of data.suggestions ?? []) {
    const entry = el('article', 'entry');
    const label = { pending: '待处理', accepted: '已采纳', rejected: '已拒绝' }[item.status] ?? item.status;
    const header = el('header');
    const verbatim = item.replacement && item.replacement === item.source_quote;
    header.append(el('strong', '', verbatim ? '原话摘录' : (item.target ? '替换笔记内容' : '新增笔记段落')), muted(label));
    entry.append(header);
    if (item.target) entry.append(muted('原内容'), el('p', '', item.target), muted('建议改为'));
    if (item.replacement != null) entry.append(el('p', '', item.replacement || '（建议删除该处内容）'));
    if (item.source_quote) {
      const quote = el('details', 'sources');
      quote.append(el('summary', '', '查看建议依据'), el('p', '', item.source_quote));
      entry.append(quote);
    }
    if (item.status === 'pending') {
      const controls = el('div', 'actions');
      for (const [action, text, success] of [['accept', '采纳', '建议已采纳。'], ['reject', '拒绝', '建议已拒绝。']]) {
        controls.append(button(text, (event) => {
          if (action === 'accept' && state.notebooks.get(space)?.dirty && !window.confirm('采纳将更新已保存的笔记。你的未保存草稿仍会保留，是否继续？')) return;
          for (const control of controls.children) control.disabled = true;
          const request = scopedWrite(event.currentTarget, spacePath(space, 'suggestions/' + routeId(item.id) + '/' + action), { method: 'POST' }, success);
          void request.finally(() => { for (const control of controls.children) control.disabled = false; });
        }, action === 'accept' ? 'primary' : ''));
      }
      entry.append(controls);
    }
    suggestions.append(entry);
  }
  return [pane, suggestions];
}

function documentsPane(data) {
  const space = state.space;
  const pane = section('导入文档');
  pane.append(muted('选择 UTF-8 编码的 .md 或 .txt，内容将加入当前空间。'));
  const picker = el('input', 'doc-picker');
  picker.type = 'file';
  picker.accept = '.md,.txt';
  picker.setAttribute('aria-label', '选择要导入的 Markdown 或文本文件');
  const importer = button('导入文档', async () => {
    const file = picker.files[0];
    if (!file) return;
    if (!/\.(md|txt)$/i.test(file.name)) { notice('请选择 .md 或 .txt 文件。'); return; }
    importer.disabled = true;
    try {
      let text;
      try { text = new TextDecoder('utf-8', { fatal: true }).decode(await file.arrayBuffer()); }
      catch { throw new Error('无法读取文件，请确认格式为 UTF-8 文本。'); }
      if (!text.trim()) throw new Error('文档内容不能为空。');
      if (state.space !== space) return;
      await scopedWrite(importer, spacePath(space, 'documents'), { method: 'POST', body: { name: file.name, text } }, '文档已导入。', () => { picker.value = ''; });
    } catch (error) { if (state.space === space) notice(error.message); }
    finally { importer.disabled = !picker.files.length; }
  }, 'primary');
  importer.disabled = true;
  picker.addEventListener('change', () => { importer.disabled = !picker.files.length; });
  pane.append(picker, importer);
  const documents = section('已导入文档');
  if (!data.documents?.length) documents.append(muted('当前空间没有文档。'));
  for (const doc of data.documents ?? []) {
    const entry = el('article', 'entry');
    const header = el('header');
    header.append(el('strong', '', doc.name || '未命名文档'));
    const count = doc.chunk_count == null ? '' : doc.chunk_count + ' 个片段';
    if (count) header.append(muted(count));
    const actions = el('div', 'actions');
    actions.append(button('删除文档', (event) => {
      if (askRemoval(doc.name || '该文档')) void scopedWrite(event.currentTarget, spacePath(space, 'documents/' + routeId(doc.id)), { method: 'DELETE' }, '文档已删除。');
    }, 'danger'));
    entry.append(header, actions);
    documents.append(entry);
  }
  return [pane, documents];
}

let previousInspector = '';
function renderInspector(data) {
  const host = $('inspector-body');
  const relevant = {
    context: [state.conversation, data.context, data.embedding, data.context?.last_error ? data.turns?.at(-1)?.id : null],
    episodes: data.episodes, notebook: [data.notebook, data.suggestions], documents: data.documents,
  }[state.tab];
  const signature = JSON.stringify([state.tab, state.space, state.loading, state.stateError, relevant]);
  if (signature === previousInspector) return;
  previousInspector = signature;
  for (const tab of $('memory-tabs').children) {
    const active = tab.dataset.tab === state.tab;
    tab.setAttribute('aria-selected', String(active));
    tab.tabIndex = active ? 0 : -1;
  }
  host.setAttribute('aria-labelledby', 'tab-' + state.tab);
  const active = document.activeElement;
  const focusedEditor = host.contains(active) && active.matches('textarea');
  const selection = focusedEditor ? [active.selectionStart, active.selectionEnd] : null;
  const scroll = host.scrollTop;
  if (state.loading) host.replaceChildren(muted('正在读取…'));
  else if (state.stateError || state.space === null) host.replaceChildren(muted('尚未加载空间记忆。'));
  else host.replaceChildren(...{ context: contextPane, episodes: episodesPane, notebook: notebookPane, documents: documentsPane }[state.tab](data));
  if (focusedEditor) {
    const editor = host.querySelector('textarea');
    editor?.focus({ preventScroll: true });
    editor?.setSelectionRange(...selection);
  }
  host.scrollTop = scroll;
}

function openCreate(kind) {
  if (state.loading || (kind !== 'space' && state.space === null)) return;
  const create = state.create = { kind, space: state.space, conversation: state.conversation, epoch: state.epoch };
  const renaming = kind === 'rename';
  $('create-title').textContent = renaming ? '重命名会话' : kind === 'space' ? '新建空间' : '新建会话';
  $('create-label').textContent = kind === 'space' ? '空间名称' : '会话标题' + (renaming ? '' : '（可留空）');
  $('create-name').required = kind === 'space' || renaming;
  $('create-name').value = renaming ? state.data?.conversations?.find((item) => idOf(item.id) === create.conversation)?.title ?? '' : '';
  $('create-error').textContent = '';
  $('create-form').querySelector('[type=submit]').textContent = renaming ? '保存' : '创建';
  $('create-dialog').showModal();
  $('create-name').focus();
  if (renaming) $('create-name').select();
}

async function submitCreate(event) {
  event.preventDefault();
  const create = state.create;
  const control = event.submitter ?? $('create-form').querySelector('[type=submit]');
  if (!create || control.disabled) return;
  const name = $('create-name').value.trim();
  if (create.kind !== 'conversation' && !name) { $('create-error').textContent = '请输入名称。'; return; }
  control.disabled = true;
  try {
    let nextSpace = create.space;
    let nextConversation;
    if (create.kind === 'space') {
      const result = await api('/spaces', { method: 'POST', body: { name } });
      nextSpace = result.id;
    } else if (create.kind === 'rename') {
      await api('/conversations/' + routeId(create.conversation), { method: 'PATCH', body: { title: name } });
      nextConversation = create.conversation;
    } else {
      const result = await api('/conversations', { method: 'POST', body: { space_id: create.space, ...(name ? { title: name } : {}) } });
      nextConversation = result.id;
    }
    if (state.create === create && $('create-dialog').open) $('create-dialog').close();
    if (sameScope(create.space, create.conversation, create.epoch)) {
      if (create.kind === 'rename') await loadState({ quiet: true });
      else selectScope(nextSpace, nextConversation);
      setView('chat');
    } else void loadState({ quiet: true });
  } catch (error) { if (state.create === create) $('create-error').textContent = error.message; }
  finally { control.disabled = false; }
}

async function deleteConversation() {
  const { space, conversation, epoch } = state;
  const key = conversationKey(space, conversation);
  if (conversation === null || state.pending.has(key)) return;
  const title = state.data?.conversations?.find((item) => idOf(item.id) === conversation)?.title;
  if (!askRemoval(title || '该会话')) return;
  const url = '/conversations/' + routeId(conversation);
  if (state.activeWrites.has(url)) return;
  state.activeWrites.add(url);
  syncComposer();
  $('delete-conversation').disabled = true;
  try {
    await api(url, { method: 'DELETE' });
    state.drafts.delete(key);
    if (sameScope(space, conversation, epoch)) {
      selectScope(space);
      notice('会话已删除。');
    } else void loadState({ quiet: true });
  } catch (error) { if (sameScope(space, conversation, epoch)) notice(error.message); }
  finally { state.activeWrites.delete(url); render(); }
}

let modelDialogEpoch = 0;
let modelDiscovery = null;
let modelSaving = false;
const usesPreset = () => $('model-provider').value === 'deepseek';
const modelAddress = () => $('model-url').value.trim();
const typedModelKey = () => usesPreset() ? $('model-key').value.trim() : '';

function resetModelDiscovery() {
  modelDiscovery?.abort();
  $('model-url').setCustomValidity('');
  $('model-options').replaceChildren();
  $('model-result').textContent = '';
}

function fillModelForm(provider, saved) {
  resetModelDiscovery();
  const official = provider === 'deepseek';
  const matching = saved?.provider === provider || (saved && !saved.provider && !official);
  $('model-provider').value = provider;
  $('model-url').value = official ? DEEPSEEK.base_url : (matching ? saved.base_url ?? '' : '');
  $('model-name').value = official ? DEEPSEEK.model : (matching ? saved.model ?? '' : '');
  $('model-url').readOnly = official;
  $('model-name').readOnly = official;
  $('model-reasoning').hidden = !official;
  $('discover-models').textContent = official ? '查询 DeepSeek 模型' : '查询本机模型';
  $('cloud-settings').hidden = !official;
  // 不从服务端回填密钥，也不在切换服务后保留输入值。
  $('model-key').value = '';
  $('model-key').disabled = !official;
  $('allow-remote-organizer').checked = Boolean(official && matching && saved.allow_remote_organizer);
  $('allow-remote-organizer').disabled = !official;
  $('model-key-help').textContent = official && matching && saved.has_key
    ? '同一官方配置留空会保留本次运行已有的 Key；不会写入 SQLite 或浏览器存储。'
    : 'Key 仅在本次运行内有效，不写入 SQLite 或浏览器存储。';
}

function openModel() {
  const dialog = $('model-dialog');
  if (dialog.open || modelSaving) return;
  const model = state.data?.model;
  modelDialogEpoch += 1;
  fillModelForm(isDeepSeek(model) || !model?.base_url ? 'deepseek' : 'local', model);
  if (usesPreset() && needsKey(model)) {
    $('model-key').value = $('quick-key').value;
    $('quick-key').value = '';
  }
  dialog.showModal();
  $(usesPreset() ? (needsKey(model) ? 'model-key' : 'model-provider') : 'model-url').focus();
}

function validModelUrl() {
  const field = $('model-url');
  if (usesPreset()) return modelAddress() === DEEPSEEK.base_url;
  field.setCustomValidity('');
  try {
    const url = new URL(modelAddress());
    const loopback = ['localhost', '[::1]'].includes(url.hostname) || /^127(?:\.\d{1,3}){3}$/.test(url.hostname);
    if (!loopback || !['http:', 'https:'].includes(url.protocol) || url.username || url.password || url.search || url.hash || !['', '/v1'].includes(url.pathname.replace(/\/+$/, ''))) throw new Error();
  } catch { field.setCustomValidity('只接受本机服务（如 http://127.0.0.1:11434/v1），不要包含凭据。'); }
  return field.reportValidity();
}

async function discoverModels() {
  if (modelSaving || !validModelUrl()) return;
  modelDiscovery?.abort();
  const controller = new AbortController();
  modelDiscovery = controller;
  const base_url = modelAddress();
  const official = usesPreset();
  const key = typedModelKey();
  if (official && !key && !(isDeepSeek(state.data?.model) && state.data.model.has_key === true)) {
    $('model-result').textContent = '请先填写 DeepSeek API Key，再查询模型。';
    $('model-key').focus();
    modelDiscovery = null;
    return;
  }
  const active = () => !controller.signal.aborted && modelDiscovery === controller && $('model-dialog').open;
  $('discover-models').disabled = true;
  $('model-result').textContent = official ? '正在查询 DeepSeek 模型…' : '正在查询本机模型…';
  try {
    const result = await api('/models', { method: 'POST', body: { base_url, ...(key ? { api_key: key } : {}) }, signal: controller.signal });
    if (!active()) return;
    const models = (result.models ?? []).filter((name) => typeof name === 'string' && name.trim());
    if (official) {
      $('model-result').textContent = models.length ? '查询成功，返回 ' + models.length + ' 个模型；官方预设仍使用 ' + DEEPSEEK.model + '。' : 'DeepSeek 未返回模型。';
    } else {
      $('model-options').replaceChildren(...models.map((name) => el('option', '', name)));
      $('model-result').textContent = models.length ? '找到 ' + models.length + ' 个模型，在模型输入框中选择或直接填写。' : '服务没有返回模型，可以直接填写已知的模型 ID。';
      $('model-name').focus();
    }
  } catch (error) {
    if (active() && error.name !== 'AbortError') $('model-result').textContent = official
      ? '无法查询 DeepSeek 模型，请检查 Key 后重试。'
      : '无法查询本机模型，可检查服务地址或直接填写已知的模型 ID。';
  } finally { if (modelDiscovery === controller) { modelDiscovery = null; $('discover-models').disabled = false; } }
}

async function persistModel(changes) {
  const saved = await api('/model', { method: 'PUT', body: changes });
  if (state.data && saved?.provider) {
    state.data.model = saved;
    render();
  }
  return saved;
}

// 首屏与完整设置使用同一保存接口；密钥不是一条聊天消息。
async function saveQuickKey(event) {
  event.preventDefault();
  if (modelSaving || !needsKey(state.data?.model)) return;
  const field = $('quick-key');
  const key = field.value.trim();
  const error = $('quick-key-error');
  if (!key) { error.textContent = '请先填写 DeepSeek API Key。'; field.focus(); return; }
  error.textContent = '';
  modelSaving = true;
  field.disabled = $('save-quick-key').disabled = true;
  try {
    const saved = await persistModel({ ...DEEPSEEK, api_key: key });
    if (!modelReady(saved)) throw new Error();
    field.value = '';
    $('chat-input').focus();
    notice('Key 已保存。发送第一条消息时才会验证是否可用。');
    void loadState({ quiet: true });
  } catch {
    error.textContent = '未能保存 Key，请检查输入并重试。';
  } finally {
    modelSaving = false;
    field.disabled = $('save-quick-key').disabled = false;
  }
}

async function saveModel(event) {
  event.preventDefault();
  const control = event.submitter ?? $('model-form').querySelector('[type=submit]');
  if (modelSaving || control.disabled || !validModelUrl()) return;
  const official = usesPreset();
  const model = official ? DEEPSEEK.model : $('model-name').value.trim();
  if (!model) { $('model-result').textContent = '请填写模型 ID。'; return; }
  const key = typedModelKey();
  const changes = { base_url: modelAddress(), model, ...(key ? { api_key: key } : {}),
    allow_remote_organizer: official && $('allow-remote-organizer').checked };
  const epoch = modelDialogEpoch;
  resetModelDiscovery();
  modelSaving = true;
  control.disabled = true;
  for (const id of ['model-provider', 'model-url', 'model-name', 'model-key', 'allow-remote-organizer']) $(id).disabled = true;
  try {
    const saved = await persistModel(changes);
    $('model-key').value = '';
    if (modelDialogEpoch === epoch && $('model-dialog').open) $('model-dialog').close();
    notice(official && needsKey(saved) ? 'DeepSeek 预设已保存，发送前请填写 Key。' : '模型设置已保存。');
    await loadState({ quiet: true });
  } catch {
    if (modelDialogEpoch === epoch && $('model-dialog').open) $('model-result').textContent = '无法保存模型设置，请检查输入后重试。';
  } finally {
    modelSaving = false;
    control.disabled = false;
    for (const id of ['model-provider', 'model-url', 'model-name']) $(id).disabled = false;
    for (const id of ['model-key', 'allow-remote-organizer']) $(id).disabled = !official;
  }
}

$('refresh').addEventListener('click', () => void loadState());
$('new-space').addEventListener('click', () => openCreate('space'));
$('new-conversation').addEventListener('click', () => openCreate('conversation'));
$('rename-conversation').addEventListener('click', () => openCreate('rename'));
$('delete-conversation').addEventListener('click', () => void deleteConversation());
$('open-model').addEventListener('click', () => openModel());
$('model-lock').addEventListener('submit', saveQuickKey);
$('quick-key').addEventListener('input', () => { $('quick-key-error').textContent = ''; });
$('create-form').addEventListener('submit', submitCreate);
$('model-form').addEventListener('submit', saveModel);
$('discover-models').addEventListener('click', () => void discoverModels());
$('model-provider').addEventListener('change', () => fillModelForm($('model-provider').value, state.data?.model));
$('model-url').addEventListener('input', resetModelDiscovery);
$('model-key').addEventListener('input', resetModelDiscovery);
$('model-dialog').addEventListener('close', () => {
  modelDiscovery?.abort();
  if (!$('model-dialog').open) $('model-key').value = '';
});
window.addEventListener('pagehide', () => { $('model-key').value = $('quick-key').value = ''; });
$('chat-form').addEventListener('submit', send);
$('chat-input').addEventListener('input', () => { draft().text = $('chat-input').value; syncComposer(); });
$('chat-input').addEventListener('keydown', (event) => {
  if (event.key === 'Enter' && (event.ctrlKey || event.metaKey) && !event.isComposing && !$('send').disabled) {
    event.preventDefault();
    $('chat-form').requestSubmit($('send'));
  }
});
$('memory-allowed').addEventListener('change', () => { draft().memory = $('memory-allowed').checked; syncComposer(); });
for (const control of document.querySelectorAll('[data-close]')) control.addEventListener('click', () => $(control.dataset.close).close());
for (const control of document.querySelectorAll('button[data-view]')) control.addEventListener('click', () => setView(control.dataset.view));
const tabs = Array.from($('memory-tabs').children);
function selectTab(tab) {
  state.tab = tab.dataset.tab;
  renderInspector(state.data ?? {});
}
for (const tab of tabs) tab.addEventListener('click', () => selectTab(tab));
$('memory-tabs').addEventListener('keydown', (event) => {
  const index = tabs.indexOf(event.target);
  if (index < 0) return;
  const next = { ArrowLeft: (index + tabs.length - 1) % tabs.length, ArrowRight: (index + 1) % tabs.length, Home: 0, End: tabs.length - 1 }[event.key];
  if (next === undefined) return;
  event.preventDefault();
  selectTab(tabs[next]);
  tabs[next].focus();
});
applyDraft();
render();
void loadState();
