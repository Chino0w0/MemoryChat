import { act, fireEvent, render, screen, waitFor, within } from '@testing-library/react';
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';
import App from '../App';
import { api } from '../api';
import { useChatStore } from '../store/useChatStore';
import { WORKER_KEY } from '../store/modelRouting';
import type { ChatMessage, Conversation, ModelProvider, SessionSummary } from '../types';

const provider = (id: string): ModelProvider => ({ id, name: id.toUpperCase(), models: ['shared'], base_url: 'https://example.invalid', has_key: true, is_enabled: true });
const conv = (id: string): Conversation => ({ id, title: '会话 ' + id, active_provider_id: 'chat', active_model: 'shared', active_skills: [], memory_enabled: true, created_at: '', updated_at: '' });
const msg = (id: string, content: string): ChatMessage => ({ id: 'msg-' + id, conversation_id: id, role: 'assistant', content, memory_events: [], memory_refs: [] });
function deferred<T>() { let resolve!: (v: T) => void; const promise = new Promise<T>(r => { resolve = r; }); return { promise, resolve }; }
function liveStream() {
  let ctrl!: ReadableStreamDefaultController<Uint8Array>;
  const body = new ReadableStream<Uint8Array>({ start(c) { ctrl = c; } });
  const push = (s: string) => ctrl.enqueue(new TextEncoder().encode(s));
  return { response: new Response(body), push, frame(name: string, data: unknown) { push('event: ' + name + '\ndata: ' + JSON.stringify(data) + '\n\n'); }, close() { ctrl.close(); } };
}
const post = (text: string) => {
  const box = screen.getByRole('textbox', { name: '消息输入框' });
  fireEvent.change(box, { target: { value: text } }); fireEvent.keyDown(box, { key: 'Enter' });
};
const btn = (name: string) => screen.getByRole('button', { name });
const bodyOf = (call: unknown[]) => JSON.parse(String((call[1] as RequestInit).body));
let streams: ReturnType<typeof liveStream>[];
let fetchSpy: ReturnType<typeof vi.fn>;

beforeEach(() => {
  localStorage.clear(); useChatStore.setState(useChatStore.getInitialState()); streams = [];
  vi.spyOn(api, 'getProviders').mockResolvedValue([provider('chat'), provider('local')]);
  vi.spyOn(api, 'getConversations').mockResolvedValue([conv('A'), conv('B'), conv('C')]);
  vi.spyOn(api, 'getMessages').mockResolvedValue([]);
  vi.spyOn(api, 'getMemories').mockResolvedValue([]); vi.spyOn(api, 'getSummaries').mockResolvedValue([]);
  vi.spyOn(api, 'getHealth').mockResolvedValue({}); vi.spyOn(api, 'getSkills').mockResolvedValue([]);
  vi.spyOn(api, 'patchConversation').mockImplementation(async (id, patch) => ({ ...conv(id), ...patch }));
  fetchSpy = vi.fn(async () => { const s = liveStream(); streams.push(s); return s.response; });
  vi.stubGlobal('fetch', fetchSpy);
});
afterEach(() => { vi.restoreAllMocks(); vi.unstubAllGlobals(); });
async function mount() { render(<App />); await screen.findByRole('button', { name: '会话 A' }); await waitFor(() => expect(useChatStore.getState().loading).toBe(false)); }
function settings() { fireEvent.click(btn('切换或配置模型')); fireEvent.click(btn('配置模型服务商...')); }

describe('模型路由、来源与健康状态', () => {
  it('同名模型按服务商区分；偏好只存固定目标，关闭记忆后仍保存对话', async () => {
    await mount(); settings();
    fireEvent.change(screen.getByLabelText('记忆整理模型'), { target: { value: JSON.stringify(['local', 'shared']) } });
    expect(JSON.parse(localStorage.getItem(WORKER_KEY)!)).toEqual({ mode: 'fixed', providerId: 'local', model: 'shared' });
    fireEvent.click(btn('关闭设置弹窗')); post('第一轮');
    expect(bodyOf(fetchSpy.mock.calls[0])).toMatchObject({ provider_id: 'chat', model: 'shared', worker_provider_id: 'local', worker_model: 'shared' });
    await act(async () => { streams[0].frame('done', { message_id: 'a1', source_message_id: 'u1', turn_id: 't1' }); streams[0].close(); });
    fireEvent.click(btn('关闭本会话记忆')); expect(screen.getByText(/聊天记录仍会保存/)).toBeVisible(); post('第二轮');
    const off = bodyOf(fetchSpy.mock.calls[1]); expect(off.memory_enabled).toBe(false); expect(off).not.toHaveProperty('worker_provider_id');
    await act(async () => { streams[1].frame('done', {}); streams[1].close(); });
  });
  it('关闭记忆后的首句话只出现在聊天里，不变成侧栏标题', async () => {
    vi.mocked(api.getConversations).mockResolvedValue([{ ...conv('private'), title: '新对话', memory_enabled: false }, conv('A')]);
    await mount(); post('仅为朋友问的私人问题');
    await act(async () => { streams[0].frame('done', { turn_id: 'p' }); streams[0].close(); });
    expect(useChatStore.getState().conversations.find(c => c.id === 'private')?.title).toBe('新对话');
  });
  it('固定目标被删时仍明确发送原目标，不偷换为同名模型；对话目标失效则不发送', async () => {
    localStorage.setItem(WORKER_KEY, JSON.stringify({ mode: 'fixed', providerId: 'deleted', model: 'shared' }));
    await mount(); expect(screen.getByRole('button', { name: /固定整理目标不可用.*deleted/ })).toBeVisible();
    post('只去指定目标'); expect(bodyOf(fetchSpy.mock.calls[0]).worker_provider_id).toBe('deleted');
    await act(async () => { streams[0].frame('text_delta', { delta: '正常回复' }); streams[0].frame('done', {}); streams[0].frame('memory_error', { stage: 'memory', message: '服务商已删除' }); streams[0].close(); });
    expect(screen.getByText('记忆未整理：服务商已删除')).toBeVisible(); expect(screen.getByText('正常回复')).toBeVisible();
    act(() => useChatStore.setState({ providers: [provider('local')] })); post('不要转发');
    expect(fetchSpy).toHaveBeenCalledTimes(1); expect(screen.getByLabelText('消息输入框')).toHaveValue('不要转发');
  });
  it('损坏的偏好不等于跟随；必须明确重新选择，默认跟随不传固定路由', async () => {
    localStorage.setItem(WORKER_KEY, '{'); await mount(); post('保留草稿'); expect(fetchSpy).not.toHaveBeenCalled();
    fireEvent.change(screen.getByLabelText('记忆整理模型'), { target: { value: 'follow' } }); fireEvent.click(btn('关闭设置弹窗'));
    post('保留草稿'); expect(bodyOf(fetchSpy.mock.calls[0])).not.toHaveProperty('worker_model');
    await act(async () => { streams[0].frame('done', {}); streams[0].close(); });
  });
  it.each([[true, '语义检索'], [false, '词面匹配（降级）'], [undefined, '未检测']] as const)('仅依据明确健康数据渲染 %s', async (semantic, label) => {
    vi.mocked(api.getHealth).mockResolvedValue({ embedding: { semantic }, embedder_backend: 'an-opaque-name' });
    await mount(); fireEvent.click(btn('记忆面板开关')); expect(await screen.findByText(label)).toBeVisible();
  });
  it('刷新仍说明是整理失败，不把保存好的正文标成失败', async () => {
    vi.mocked(api.getMessages).mockResolvedValue([{ ...msg('A', '保留下来的正文'), delivery_status: 'complete', postprocess_errors: { summary: '本轮摘要整理失败。' } }]);
    await mount(); expect(await screen.findByText('保留下来的正文')).toBeVisible();
    expect(screen.getByText('本轮摘要整理失败。 聊天正文已保存。')).toBeVisible();
  });
  it('未审核旧卡即使 is_enabled=true 也不计入可引用；编辑不是授权，首次点击直接允许', async () => {
    let card: import('../types').MemoryItem = { id: 'old', layer: 'profile', category: 'general', content: '以前的偏好', recall_origin: 'unreviewed', is_enabled: true, is_pinned: true, confidence: 1, status: 'active', created_at: '' };
    vi.mocked(api.getMemories).mockImplementation(async () => [card]);
    const patch = vi.spyOn(api, 'patchMemory').mockImplementation(async (_id, delta) => {
      card = { ...card, ...delta, recall_origin: delta.is_enabled === true ? 'manual' : card.recall_origin }; return card;
    });
    await mount(); fireEvent.click(btn('记忆面板开关'));
    expect(screen.getByText('以前的记录，尚未允许引用')).toBeVisible();
    expect(screen.getByRole('switch', { name: '允许引用 以前的偏好' })).toHaveAttribute('aria-checked', 'false');
    fireEvent.click(btn('编辑记忆 以前的偏好')); const input = screen.getByLabelText('编辑记忆内容');
    fireEvent.change(input, { target: { value: '改过的偏好' } }); fireEvent.keyDown(input, { key: 'Enter' });
    const allow = await screen.findByRole('switch', { name: '允许引用 改过的偏好' });
    expect(patch.mock.calls).toEqual([['old', { content: '改过的偏好' }]]); expect(allow).toHaveAttribute('aria-checked', 'false');
    fireEvent.click(allow); await waitFor(() => expect(screen.getByRole('switch')).toHaveAttribute('aria-checked', 'true'));
    expect(patch.mock.calls[1]).toEqual(['old', { is_enabled: true }]); expect(screen.queryByText('以前的记录，尚未允许引用')).toBeNull();
  });
  it('回读区分五种来源、摘要标题、真实零分和无分，并展示持久化的失败状态', async () => {
    vi.mocked(api.getMessages).mockResolvedValue([{ ...msg('A', '旧回复'), delivery_status: 'failed', memory_refs: [
      { id: '1', source_kind: 'profile', content: '画像内容', conversation_id: 'C', conversation_title: '初次访谈' }, { id: '2', source_kind: 'pinned', content: '置顶内容', recall_origin: 'manual' },
      { id: '3', source_kind: 'recall', content: '召回内容', score: 0 }, { id: '4', source_kind: 'current_summary', content: '当前摘要内容', conversation_id: 'A' },
      { id: '5', source_kind: 'history_summary', source_label: 'R5', content: '历史摘要内容', conversation_id: 'B', conversation_title: '项目讨论' }, { id: 'legacy', content: '只有历史旧分数', score: 1 },
    ] }]); await mount(); fireEvent.click(screen.getByText('引用来源 · 6 条'));
    for (const label of ['核心画像', '置顶卡片', '召回卡片', '本会话摘要', '历史会话摘要', '项目讨论', '初次访谈', '手动添加或确认', '本轮对话失败', '[R5]']) expect(screen.getByText(label)).toBeVisible();
    expect(screen.getAllByText(/^\d+%$/)).toHaveLength(1); expect(screen.getByTitle('检索相关度，不代表正确概率')).toHaveTextContent('0%'); expect(screen.queryByText('100%')).toBeNull();
  });
});

describe('SSE 与会话生命周期', () => {
  it('done 解锁下一轮；旧轮收尾更新正确消息和抽屉，不能解锁或污染新轮', async () => {
    await mount(); post('第一条');
    await act(async () => { streams[0].push('event: text_delta\r'); streams[0].push('\ndata: {"delta":"已保存"}\r\n\r'); streams[0].push('\n'); streams[0].frame('done', { message_id: 'a1', source_message_id: 'u1', turn_id: 't1' }); });
    expect(screen.getByText('已保存')).toBeVisible(); post('第二条'); expect(btn('停止生成')).toBeVisible();
    vi.mocked(api.getSummaries).mockResolvedValue([{ id: 's1', conversation_id: 'A', summary_text: '阶段总结', key_topics: [], updated_at: '' } as SessionSummary]);
    await act(async () => { streams[0].frame('memory_updated', { action: 'ADD', memory: { id: 'm1', content: '偏好深色' } }); streams[0].frame('summary_updated', { summary: { id: 's1' } }); streams[0].frame('memory_error', { stage: 'summary', message: '摘要服务忙', turn_id: 't1', message_id: 'a1' }); streams[0].frame('memory_error', { stage: 'memory', message: '不属于此轮', turn_id: 'another' }); streams[0].close(); });
    expect(btn('停止生成')).toBeVisible();
    const rows = useChatStore.getState().messages;
    expect(rows.map(m => [m.id, m.memory_events.length]).slice(0, 2)).toEqual([['u1', 1], ['a1', 0]]);
    expect(rows[1]).toMatchObject({ content: '已保存', delivery_status: 'complete', deliveryNote: '摘要未更新：摘要服务忙' });
    expect(rows[3].streaming).toBe(true); expect(useChatStore.getState().summaries[0].summary_text).toBe('阶段总结');
    await act(async () => { streams[1].frame('error', { message: '额度不足' }); });
    expect(screen.getByRole('alert')).toHaveTextContent('发送失败：额度不足'); expect(rows[1].content).toBe('已保存');
    expect(useChatStore.getState().messages[3].content).toBe('');
  });
  it('导航立刻收起旧正文和草稿；B 的慢回读不能覆盖 C', async () => {
    const pending = deferred<ChatMessage[]>(); vi.mocked(api.getMessages).mockImplementation(id => id === 'B' ? pending.promise : Promise.resolve([msg(id, '记录 ' + id)]));
    await mount(); fireEvent.change(screen.getByLabelText('消息输入框'), { target: { value: 'A 的草稿' } });
    fireEvent.click(btn('会话 B')); expect(screen.getByLabelText('消息输入框')).toHaveValue(''); expect(screen.queryByText('记录 A')).not.toBeInTheDocument();
    post('加载中不能发送'); expect(fetchSpy).not.toHaveBeenCalled(); fireEvent.click(btn('会话 C'));
    await screen.findByText('记录 C'); await act(async () => pending.resolve([msg('B', '迟到内容')]));
    expect(screen.queryByText('迟到内容')).not.toBeInTheDocument(); expect(screen.getByText('记录 C')).toBeVisible();
  });
  it('取消或切换后即使底层仍返回旧事件，也不影响新请求', async () => {
    const calls: Parameters<typeof api.streamChat>[] = []; const pending = deferred<void>();
    vi.spyOn(api, 'streamChat').mockImplementation((...args) => { calls.push(args); return pending.promise; });
    await mount(); post('旧请求'); fireEvent.click(btn('停止生成')); post('另一请求');
    fireEvent.click(btn('会话 B')); await waitFor(() => expect(useChatStore.getState().loading).toBe(false));
    post('新会话请求');
    act(() => { for (const [, h, signal] of calls.slice(0, 2)) {
      expect(signal?.aborted).toBe(true); h.onDelta('过期正文'); h.onDone({}); h.onMemoryError({ message: '过期错误' }); h.onSummaryUpdated();
    } }); expect(btn('停止生成')).toBeVisible(); expect(screen.queryByText('过期正文')).not.toBeInTheDocument(); expect(useChatStore.getState().messages).toHaveLength(2);
    await act(async () => { calls[2][1].onDone({}); pending.resolve(); });
  });
  it('旧库 HTTP 409 原样提示，可重读；不把错误当作助手正文', async () => {
    fetchSpy.mockResolvedValue(new Response(JSON.stringify({ detail: '旧库只读，请另建数据库' }), { status: 409 }));
    await mount(); post('写一次'); expect(await screen.findByRole('alert')).toHaveTextContent('旧库只读，请另建数据库');
    vi.mocked(api.getMessages).mockResolvedValue([{ ...msg('A', '已存文本'), delivery_status: 'cancelled' }]); fireEvent.click(btn('重新读取'));
    expect(await screen.findByText('已存文本')).toBeVisible(); expect(screen.getByText('本轮已取消')).toBeVisible();
    expect(within(screen.getByRole('main')).queryByText(/旧库只读/)).not.toBeInTheDocument();
  });
  it('隐式创建期间重复发送只建一次，切换会话后晚到的创建结果不会交换正文', async () => {
    vi.mocked(api.getConversations).mockResolvedValue([]);
    const creating = deferred<Conversation>(); const create = vi.spyOn(api, 'createConversation').mockReturnValue(creating.promise);
    render(<App />); await waitFor(() => expect(useChatStore.getState().loading).toBe(false));
    post('不要在创建阶段提交我的正文'); post('第二次按回车');
    expect(create).toHaveBeenCalledTimes(1); expect(create.mock.calls[0][0]?.title).toBe('新对话');
    await act(async () => { await useChatStore.getState().selectConversation(conv('B')); });
    await act(async () => creating.resolve(conv('A'))); expect(fetchSpy).not.toHaveBeenCalled();
    expect(useChatStore.getState().activeConvId).toBe('B'); expect(screen.queryByText('不要在创建阶段提交我的正文')).toBeNull();
  });
  it('创建失败保留未提交的草稿；旧库只读提示可见', async () => {
    vi.mocked(api.getConversations).mockResolvedValue([]); vi.spyOn(api, 'createConversation').mockRejectedValue(new Error('请备份旧库后升级'));
    render(<App />); await waitFor(() => expect(useChatStore.getState().loading).toBe(false)); post('保留在这里');
    expect(await screen.findByRole('alert')).toHaveTextContent('请备份旧库后升级'); expect(screen.getByLabelText('消息输入框')).toHaveValue('保留在这里');
    expect(fetchSpy).not.toHaveBeenCalled();
  });
  it('没有 done 的 EOF 不能冒充成功', async () => {
    await mount(); post('中断'); await act(async () => { streams[0].frame('text_delta', { delta: '部分正文' }); streams[0].close(); });
    expect(screen.getByRole('alert')).toHaveTextContent('未收到正文保存确认'); expect(screen.getByText('部分正文')).toBeVisible();
  });
});
