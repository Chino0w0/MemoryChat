import { act, fireEvent, render, screen, waitFor, within } from '@testing-library/react';
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';
import App from '../App';
import { parseAboutMeMarkdown } from '../personas';
import { useChatStore } from '../store/useChatStore';
import type { Conversation, EpisodeItem, ModelProvider, NoteSection, NoteSuggestion, PresetInfo, SpaceDocument } from '../types';

const provider: ModelProvider = {
  id: 'chat', name: 'Chat', base_url: 'https://example.invalid/v1', models: ['model'], is_enabled: true, has_key: true,
};
const conversation: Conversation = {
  id: 'conv', title: '编程会话', active_provider_id: provider.id, active_model: provider.models[0], memory_enabled: true,
  active_skills: [], space_id: 'coding', preset_id: 'coding-assistant', created_at: '2026-12-08T00:00:00Z', updated_at: '2026-12-08T00:00:00Z',
};
const legacyConversation: Conversation = { ...conversation, id: 'legacy', title: '历史树洞', space_id: 'journal', preset_id: 'journal-reflection' };
const note: NoteSection = {
  id: 'note-1', space_id: 'coding', heading: '工作习惯', content: '使用 **TypeScript**', is_pinned: true, version: 2,
  previous_content: '旧正文', status: 'active', origin: 'manual',
};
const extra: NoteSection = { ...note, id: 'note-2', heading: '临时维度', content: '将归档', version: 1, previous_content: null };
const autoNote: NoteSection = { ...extra, id: 'note-auto', heading: '近期关注', content: '喜欢先写测试', origin: 'auto', source_quote: '我最近喜欢先写测试' };
const suggestion: NoteSuggestion = {
  id: 'suggestion-1', space_id: 'coding', action: 'add', heading: '工程约定',
  proposed_content: '保持测试可重复', source_quote: '以后测试要可重复', status: 'pending',
};
const episode: EpisodeItem = {
  id: 'episode-1', space_id: 'coding', conversation_id: conversation.id, turn_id: 'turn-1',
  title: '整理失败的经历', content: '这段内容需要重试', status: 'failed', error_message: '模型暂时不可用',
};
const reference: SpaceDocument = {
  id: 'doc-1', space_id: 'coding', filename: 'guide.md', chunk_count: 3, file_format: 'md', is_enabled: true, doc_version: 1,
};
const store = useChatStore.getState;
const button = (name: string) => screen.getByRole('button', { name });
const sse = (frames: [string, unknown][]) => new Response(frames.map(([event, data]) => `event: ${event}\ndata: ${JSON.stringify(data)}\n\n`).join(''), {
  headers: { 'Content-Type': 'text/event-stream' },
});

function mockBackend(opts: { spacesEnabled?: boolean; automatic?: NoteSection; patchFails?: boolean; legacyFirst?: boolean; initialNotes?: NoteSection[] } = {}) {
  const { spacesEnabled = true, automatic, patchFails = false, legacyFirst = false, initialNotes = [note, extra] } = opts;
  let revision = 2, notes = [...initialNotes], suggestions = [suggestion];
  const conversations = legacyFirst ? [legacyConversation, conversation] : [conversation, legacyConversation];
  const presets: PresetInfo[] = [
    { id: 'coding-assistant', name: '代码助手', space_id: 'coding', is_builtin: true },
    { id: 'code-review', name: '代码审查', space_id: 'coding', is_builtin: true },
    { id: 'journal-reflection', name: '旧树洞预设', space_id: 'journal', is_builtin: true },
  ];
  const calls: { url: string; method: string; body?: Record<string, unknown> }[] = [];
  const markdown = () => notes.map(item => `## ${item.heading}\n\n${item.content}`).join('\n\n');
  vi.stubGlobal('fetch', vi.fn(async (input: RequestInfo | URL, init: RequestInit = {}) => {
    const url = typeof input === 'string' ? input : input instanceof URL ? input.toString() : input.url;
    const method = init.method ?? 'GET';
    const body = init.body ? JSON.parse(String(init.body)) : undefined;
    calls.push({ url, method, body });
    if (url === '/api/providers') return Response.json([provider]);
    if (url === '/api/conversations' && method === 'GET') return Response.json(conversations);
    if (url === '/api/conversations' && method === 'POST') return Response.json({ ...conversation, ...body, id: 'new-conv' });
    if (url.endsWith('/messages')) return Response.json([]);
    if (url.startsWith('/api/conversations/') && method === 'PATCH') return patchFails ? Response.json({ detail: '只读' }, { status: 400 }) : Response.json({ ...conversation, ...body });
    if (url === '/api/health') return Response.json({ storage: { status: 'current' }, ...(spacesEnabled ? { features: { spaces: true, hybrid_index: true },
      embedding: { semantic: true, backend: 'bge-small' }, memory_gate: { available: true, active_backend: 'rbt3' } } : {}) });
    if (['/api/memories', '/api/summaries', '/api/skills'].includes(url)) return Response.json([]);
    if (url === '/api/spaces' && spacesEnabled) return Response.json([{ id: 'coding', name: '编程' }, { id: 'journal', name: '树洞' }]);
    if (url === '/api/presets' && spacesEnabled) {
      if (method === 'GET') return Response.json(presets);
      const preset = { ...body, id: 'preset-custom' } as PresetInfo;
      presets.push(preset);
      return Response.json(preset);
    }
    if (url === '/api/presets/preset-custom' && spacesEnabled) {
      const index = presets.findIndex(p => p.id === 'preset-custom');
      if (method === 'PATCH') { presets[index] = { ...presets[index], ...body }; return Response.json(presets[index]); }
      if (method === 'DELETE') { presets.splice(index, 1); return Response.json({ deleted: true }); }
    }
    if (url === '/api/spaces/coding/notes' && spacesEnabled) {
      if (method === 'GET') return Response.json({ space_id: 'coding', note_revision: revision, sections: notes, markdown: markdown() });
      const created = { ...extra, ...body, id: 'note-new' };
      notes.push(created);
      revision++;
      return Response.json(created);
    }
    if (url === '/api/spaces/coding/notes/export') return new Response(markdown());
    const notePath = /^\/api\/spaces\/coding\/notes\/([^/]+)(\/undo)?$/.exec(url);
    if (notePath && spacesEnabled) {
      const current = notes.find(item => item.id === notePath[1]);
      if (!current) return Response.json({ detail: '未找到维度' }, { status: 404 });
      const updated = { ...current, version: current.version + 1 };
      if (method === 'DELETE') notes = notes.filter(item => item.id !== updated.id);
      else {
        if (body.expected_version !== current.version) return Response.json({ detail: '版本已更新' }, { status: 409 });
        if (notePath[2]) Object.assign(updated, { content: current.previous_content, previous_content: null });
        else {
          const { expected_version: _, ...patch } = body;
          Object.assign(updated, patch);
        }
        notes = notes.map(item => item.id === updated.id ? updated : item);
      }
      revision++;
      return Response.json(updated);
    }
    if (url === '/api/spaces/coding/suggestions') return Response.json(suggestions);
    if (url === '/api/spaces/coding/suggestions/suggestion-1/accept') {
      const section = { ...autoNote, id: 'accepted', heading: suggestion.heading!, content: suggestion.proposed_content };
      suggestions = [];
      notes.push(section);
      revision++;
      return Response.json({ suggestion: { ...suggestion, status: 'accepted' }, section });
    }
    if (url === '/api/spaces/coding/episodes') return Response.json([episode]);
    if (url === '/api/spaces/coding/organize') return Response.json({ queued: 1 });
    if (url === '/api/spaces/coding/documents') return Response.json([reference]);
    if (url === '/api/spaces/coding/documents/doc-1' && method === 'PATCH') return Response.json({ ...reference, is_enabled: false });
    if (url === '/api/chat/stream') {
      if (automatic) { notes = [...notes.filter(item => item.id !== automatic.id), automatic]; revision++; }
      return sse([
        ['memory_context', { items: [{ id: note.id, source_kind: 'note_section', heading: note.heading, content: note.content, is_pinned: true }], retrieval_mode: 'hybrid', space_id: 'coding' }],
        ['text_delta', { delta: '回答正文' }],
        ['done', { turn_id: 'turn-1', source_message_id: 'user-1', message_id: 'assistant-1', model: 'model' }],
        ...(automatic ? [
          ['gate_trace', { gate_trace: { label: 'skip', confidence: 0.96, latency_ms: 4, skipped_llm_call: true } }],
          ['episode_updated', { episode }],
          ['suggestion_created', { suggestion }],
          ['note_updated', { note: automatic }],
        ] as [string, unknown][] : []),
      ]);
    }
    throw new Error('unexpected endpoint ' + method + ' ' + url);
  }));
  return calls;
}

async function mount() {
  render(<App />);
  await waitFor(() => expect(store().loading).toBe(false));
}
function post(content = '你好') {
  fireEvent.change(screen.getByLabelText('消息输入框'), { target: { value: content } });
  fireEvent.click(button('发送消息'));
}

beforeEach(() => {
  localStorage.clear();
  sessionStorage.clear();
  useChatStore.setState(useChatStore.getInitialState());
});
afterEach(() => vi.unstubAllGlobals());

describe('关于我.md 与 AI 性格', () => {
  it('旧后端不请求空间或预设，记忆卡默认展开，旧聊天请求不加新字段', async () => {
    const calls = mockBackend({ spacesEnabled: false });
    await mount();
    fireEvent.click(button('记忆面板开关'));
    expect(screen.getByText('旧记忆卡与摘要').closest('details')).toHaveAttribute('open');
    expect(button('添加')).toBeDisabled();
    expect(screen.queryByRole('button', { name: '+ 新建性格' })).not.toBeInTheDocument();
    post();
    expect(await screen.findByText('回答正文')).toBeVisible();
    expect(calls.some(call => /^\/api\/(spaces|presets)/.test(call.url))).toBe(false);
    expect(calls.find(call => call.url === '/api/chat/stream')?.body).not.toHaveProperty('auto_apply_notes');
  });

  it('默认阅读 Markdown、增量保存全文、导出，并保留遗留建议和其他标签', async () => {
    const calls = mockBackend();
    await mount();
    await waitFor(() => expect(store().noteSections).toHaveLength(2));
    fireEvent.click(button('记忆面板开关'));
    expect(screen.getByText('旧记忆卡与摘要').closest('details')).not.toHaveAttribute('open');
    expect(await screen.findByText('TypeScript', { selector: 'strong' })).toBeVisible();
    expect(screen.getByText('BGE · 语义检索')).toBeVisible();
    expect(screen.getByText('MemoryGate · rbt3')).toBeVisible();

    fireEvent.click(button('导出 .md'));
    await waitFor(() => expect(calls).toContainEqual(expect.objectContaining({ url: '/api/spaces/coding/notes/export' })));
    fireEvent.click(button('编辑全文'));
    const modal = within(screen.getByRole('dialog', { name: '关于我.md · 大屏阅读器' }));
    const input = modal.getByRole('textbox', { name: '关于我.md Markdown 正文' });
    expect((input as HTMLTextAreaElement).value).toContain('## 工作习惯');
    fireEvent.change(input, { target: { value: '# 关于我\n\n## 工作习惯\n\n改为 Python\n\n## 新维度\n\n散步可以减压' } });
    fireEvent.click(modal.getByRole('button', { name: '保存为最新正本' }));
    expect(await modal.findByText('已保存为最新正本。')).toBeVisible();
    expect(calls).toContainEqual({ url: '/api/spaces/coding/notes/note-1', method: 'PATCH', body: { content: '改为 Python', expected_version: 2 } });
    expect(calls).toContainEqual({ url: '/api/spaces/coding/notes', method: 'POST', body: { heading: '新维度', content: '散步可以减压', is_pinned: true } });
    expect(calls).toContainEqual({ url: '/api/spaces/coding/notes/note-2', method: 'DELETE', body: undefined });
    fireEvent.click(modal.getByRole('button', { name: '关闭关于我.md 阅读器' }));

    const legacy = await screen.findByText('遗留待审建议 · 1');
    expect(legacy.closest('details')).not.toHaveAttribute('open');
    fireEvent.click(legacy);
    fireEvent.click(button('采纳建议 保持测试可重复'));
    await waitFor(() => expect(screen.queryByRole('button', { name: '采纳建议 保持测试可重复' })).not.toBeInTheDocument());
    expect(screen.getByText('保持测试可重复')).toBeVisible();
    fireEvent.click(button('过往片段'));
    fireEvent.click(await screen.findByRole('button', { name: '整理一下' }));
    await waitFor(() => expect(calls.some(call => call.url === '/api/spaces/coding/organize')).toBe(true));
    fireEvent.click(button('参考资料'));
    expect(await screen.findByText('guide.md')).toBeVisible();
    fireEvent.click(screen.getByRole('switch', { name: '停用资料 guide.md' }));
    await waitFor(() => expect(calls.some(call => call.url === '/api/spaces/coding/documents/doc-1' && call.method === 'PATCH')).toBe(true));
  });

  it('归档笔记会立即同步减少当前空间的 note_count', async () => {
    const calls = mockBackend();
    await mount();
    act(() => useChatStore.setState(state => ({
      spaces: state.spaces.map(space => space.id === 'coding' ? { ...space, note_count: 2 } : space),
    })));
    await act(async () => { await store().archiveNoteSection('note-2'); });
    expect(calls).toContainEqual({ url: '/api/spaces/coding/notes/note-2', method: 'DELETE', body: undefined });
    expect(store().spaces.find(space => space.id === 'coding')?.note_count).toBe(1);
  });

  it('openDrawerTab 会打开抽屉并高亮参考资料 Tab', async () => {
    mockBackend();
    await mount();
    act(() => store().openDrawerTab('documents'));
    expect(store().drawerOpen).toBe(true);
    expect(store().drawerTab).toBe('documents');
    expect(button('参考资料')).toHaveAttribute('aria-pressed', 'true');
    expect(await screen.findByText('guide.md')).toBeVisible();
  });

  it('参考资料导入会在读取文件前拦截超过 2 MB 的文件', async () => {
    const calls = mockBackend();
    await mount();
    act(() => store().openDrawerTab('documents'));
    const input = document.querySelector('aside[aria-label="记忆与上下文面板"] input[type="file"]');
    expect(input).not.toBeNull();
    const file = new File([new Uint8Array(2 * 1024 * 1024 + 1)], 'large.md', { type: 'text/markdown' });
    fireEvent.change(input!, { target: { files: [file] } });
    expect(await screen.findByRole('alert')).toHaveTextContent('文件超过 2 MB 上限');
    expect(calls.some(call => call.url === '/api/spaces/coding/documents' && call.method === 'POST')).toBe(false);
  });

  it('隐藏维度按性格持久化；虚拟性格即使 PATCH 失败仍发送显式空 preset_id', async () => {
    const calls = mockBackend({ patchFails: true });
    await mount();
    fireEvent.click(button('温柔树洞朋友'));
    expect(button('温柔树洞朋友')).toHaveAttribute('aria-pressed', 'true');
    fireEvent.click(button('记忆面板开关'));
    const visibility = await screen.findByRole('switch', { name: '切换性格读取 工作习惯' });
    fireEvent.click(visibility);
    expect(visibility).toHaveAttribute('aria-checked', 'false');
    expect(JSON.parse(localStorage.getItem('memorychat_excluded_notes_v1') ?? '{}')).toEqual({ 'gentle-friend': [note.id] });
    fireEvent.click(button('毒舌参谋'));
    expect(visibility).toHaveAttribute('aria-checked', 'true');
    fireEvent.click(button('温柔树洞朋友'));
    expect(visibility).toHaveAttribute('aria-checked', 'false');
    post();
    expect(await screen.findByText('回答正文')).toBeVisible();
    expect(calls).toContainEqual({ url: '/api/conversations/conv', method: 'PATCH', body: { preset_id: '' } });
    expect(calls.find(call => call.url === '/api/chat/stream')?.body).toMatchObject({
      preset_id: '', persona_style: expect.stringContaining('温柔'), excluded_note_ids: [note.id], auto_apply_notes: true, emit_synergy_events: true,
    });
  });

  it('创建、编辑、切换与删除自定义性格', async () => {
    const calls = mockBackend();
    await mount();
    await waitFor(() => expect(store().noteSections).toHaveLength(2));
    fireEvent.click(button('+ 新建性格'));
    const modal = within(screen.getByRole('dialog', { name: '新建性格' }));
    fireEvent.click(modal.getByRole('button', { name: '哲学观察者' }));
    fireEvent.click(modal.getByRole('checkbox', { name: '工作习惯' }));
    fireEvent.click(modal.getByRole('button', { name: '创建并切换' }));
    await waitFor(() => expect(button('哲学观察者')).toHaveAttribute('aria-pressed', 'true'));
    expect(store().excludedNoteIdsByPersona['preset-custom']).toEqual([note.id]);
    expect(calls).toContainEqual(expect.objectContaining({ url: '/api/presets', method: 'POST', body: expect.objectContaining({ space_id: 'coding', name: '哲学观察者' }) }));
    fireEvent.click(button('编辑性格 哲学观察者'));
    const editor = within(screen.getByRole('dialog', { name: '编辑性格' }));
    fireEvent.change(editor.getByLabelText('性格名称'), { target: { value: '反思伙伴' } });
    fireEvent.click(editor.getByRole('button', { name: '保存性格' }));
    expect(await screen.findByRole('button', { name: '反思伙伴' })).toHaveAttribute('aria-pressed', 'true');
    expect(calls).toContainEqual(expect.objectContaining({ url: '/api/presets/preset-custom', method: 'PATCH' }));
    fireEvent.click(button('删除性格 反思伙伴'));
    await waitFor(() => expect(screen.queryByRole('button', { name: '反思伙伴' })).not.toBeInTheDocument());
    expect(calls).toContainEqual(expect.objectContaining({ url: '/api/presets/preset-custom', method: 'DELETE' }));
    expect(button('理性编程搭档')).toHaveAttribute('aria-pressed', 'true');
    expect(store().excludedNoteIdsByPersona['preset-custom']).toBeUndefined();
  });

  it('在已有消息的会话里新建性格时，不篡改旧会话的 preset_id 并切到空白新草稿', async () => {
    const calls = mockBackend();
    await mount();
    await waitFor(() => expect(store().noteSections).toHaveLength(2));
    act(() => useChatStore.setState({
      messages: [{
        id: 'm1',
        conversation_id: conversation.id,
        role: 'user',
        content: '已有历史消息',
        memory_refs: [],
        memory_events: [],
        created_at: '2026-12-08T00:00:00Z',
      }],
    }));
    fireEvent.click(button('+ 新建性格'));
    const modal = within(screen.getByRole('dialog', { name: '新建性格' }));
    fireEvent.click(modal.getByRole('button', { name: '哲学观察者' }));
    fireEvent.click(modal.getByRole('button', { name: '创建并切换' }));
    await waitFor(() => expect(button('哲学观察者')).toHaveAttribute('aria-pressed', 'true'));
    expect(store().activeConvId).toBeNull();
    expect(store().messages).toEqual([]);
    expect(store().conversations.find(c => c.id === conversation.id)?.preset_id).toBe('coding-assistant');
    expect(calls.some(call => call.url === `/api/conversations/${conversation.id}` && call.method === 'PATCH')).toBe(false);
  });

  it('统一历史保留原会话空间，笔记和新会话仍只用 coding', async () => {
    const calls = mockBackend({ legacyFirst: true });
    await mount();
    expect(store().activeSpaceId).toBe('journal');
    expect(screen.getByRole('button', { name: '编程会话' })).toBeVisible();
    fireEvent.click(button('记忆面板开关'));
    expect(await screen.findByText('TypeScript', { selector: 'strong' })).toBeVisible();
    expect(calls.some(call => call.url.startsWith('/api/spaces/journal/'))).toBe(false);
    fireEvent.click(button('新建对话'));
    await waitFor(() => expect(store().activeConvId).toBe('new-conv'));
    expect(store().activeSpaceId).toBe('coding');
    expect(calls.find(call => call.url === '/api/conversations' && call.method === 'POST')?.body).toMatchObject({ space_id: 'coding' });
    fireEvent.click(button('历史树洞'));
    await waitFor(() => expect(store().activeSpaceId).toBe('journal'));
  });

  it('本次不学习时沿用无痕的 memory_enabled 契约', async () => {
    const calls = mockBackend();
    await mount();
    fireEvent.click(button('关闭本会话记忆'));
    expect(button('关闭本会话记忆')).toHaveAttribute('aria-pressed', 'true');
    expect(screen.getByText('本次不学习')).toBeVisible();
    expect(screen.getByText(/聊天记录仍会保存/)).toBeVisible();
    post();
    expect(await screen.findByText('回答正文')).toBeVisible();
    expect(calls.find(call => call.url === '/api/chat/stream')?.body).toMatchObject({ memory_enabled: false, auto_apply_notes: true });
  });

  it('过滤陈旧 ID 后仍超 200 项则阻断发送', async () => {
    const many = Array.from({ length: 201 }, (_, index) => ({ ...note, id: `note-${index}` }));
    const calls = mockBackend({ initialNotes: many });
    localStorage.setItem('memorychat_excluded_notes_v1', JSON.stringify({ 'coding-assistant': [...many.map(item => item.id), 'stale'] }));
    await mount();
    await waitFor(() => expect(store().noteSections).toHaveLength(201));
    post();
    expect(screen.getByText(/超过 200 项上限/)).toBeVisible();
    expect(calls.some(call => call.url === '/api/chat/stream')).toBe(false);
    act(() => useChatStore.setState({ excludedNoteIdsByPersona: { 'coding-assistant': [many[0].id, 'stale'] } }));
    post();
    expect(await screen.findByText('回答正文')).toBeVisible();
    expect(calls.find(call => call.url === '/api/chat/stream')?.body).toMatchObject({ excluded_note_ids: [many[0].id] });
  });

  it.each(['archive', 'undo', 'modified'] as const)('SSE 自动更新轻回执、定位和撤销分支：%s', async action => {
    const learned = action === 'undo' ? { ...note, version: 3, content: '自动更新正文', previous_content: note.content, origin: 'auto' as const, source_quote: '我最近喜欢先写测试' } : autoNote;
    const calls = mockBackend({ automatic: learned });
    await mount();
    post();
    const receipt = await screen.findByText(`✦ 已自动更新 关于我.md · 「${learned.heading}」`);
    expect(await screen.findByText('门控拦截闲聊 · 省去大模型整理')).toBeVisible();
    expect(screen.getByText('原话：“我最近喜欢先写测试”')).toBeVisible();
    expect(screen.getByTitle('我最近喜欢先写测试')).toBeVisible();
    expect(screen.getByText('BGE+FTS5')).toBeVisible();
    expect(store().noteSections.find(item => item.id === learned.id)).toMatchObject({ version: learned.version });
    fireEvent.click(button('看看改了什么'));
    const modal = within(screen.getByRole('dialog', { name: '关于我.md · 大屏阅读器' }));
    expect(modal.getByRole('heading', { name: learned.heading }).closest('article')).toHaveFocus();
    expect(modal.getByText('原话：“我最近喜欢先写测试”')).toBeVisible();
    fireEvent.click(modal.getByRole('button', { name: '关闭关于我.md 阅读器' }));
    if (action === 'modified') await act(async () => store().updateNoteSection(learned, { content: '手工修改' }));
    fireEvent.click(within(receipt.parentElement!).getByRole('button', { name: '撤销' }));
    await waitFor(() => expect(receipt).not.toBeInTheDocument());
    const endpoint = `/api/spaces/coding/notes/${learned.id}`;
    if (action === 'archive') expect(calls).toContainEqual({ url: endpoint, method: 'DELETE', body: undefined });
    else if (action === 'undo') expect(calls).toContainEqual({ url: `${endpoint}/undo`, method: 'POST', body: { expected_version: 3 } });
    else {
      expect(calls.some(call => call.url === endpoint && call.method === 'DELETE')).toBe(false);
      expect(store().noteSections.find(item => item.id === learned.id)?.content).toBe('手工修改');
      expect(screen.getByText(/该小节已被你修改/)).toBeVisible();
    }
  });

  it('空或缺失原话不渲染溯源提示，手动笔记也不显示原话', async () => {
    const emptyQuote = { ...autoNote, id: 'note-empty-quote', source_quote: '   ' };
    const missingQuote = { ...autoNote, id: 'note-missing-quote', source_quote: undefined };
    mockBackend({ initialNotes: [note, emptyQuote, missingQuote] });
    await mount();
    expect(screen.queryByText(/原话：/)).toBeNull();
  });

  it('全文解析不会把围栏代码里的二级标题拆成新维度', () => {
    expect(parseAboutMeMarkdown('# 关于我\n\n## 习惯\n\n```md\n## 示例\n```\n\n## 兴趣\n\n散步')).toEqual([
      { heading: '习惯', content: '```md\n## 示例\n```' }, { heading: '兴趣', content: '散步' },
    ]);
    expect(() => parseAboutMeMarkdown('## 空维度')).toThrow('没有正文');
  });
});
