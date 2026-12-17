import { act, fireEvent, render, screen, waitFor } from '@testing-library/react';
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';
import App from '../App';
import { api } from '../api';
import { useChatStore } from '../store/useChatStore';
import type { ChatMessage, Conversation, MessageAttachment, ModelProvider } from '../types';

const provider = (): ModelProvider => ({
  id: 'deepseek',
  name: 'DeepSeek',
  models: ['deepseek-reasoner'],
  base_url: 'https://example.invalid',
  has_key: true,
  is_enabled: true,
});

const conv = (id = 'conv-1'): Conversation => ({
  id,
  title: 'P0.1 测试会话',
  active_provider_id: 'deepseek',
  active_model: 'deepseek-reasoner',
  active_skills: [],
  memory_enabled: true,
  created_at: '',
  updated_at: '',
});

const makeMsg = (overrides: Partial<ChatMessage> & Pick<ChatMessage, 'id' | 'role' | 'content'>): ChatMessage => ({
  conversation_id: 'conv-1',
  memory_events: [],
  memory_refs: [],
  delivery_status: 'complete',
  ...overrides,
});

function liveStream() {
  let ctrl!: ReadableStreamDefaultController<Uint8Array>;
  const body = new ReadableStream<Uint8Array>({ start(c) { ctrl = c; } });
  const push = (s: string) => ctrl.enqueue(new TextEncoder().encode(s));
  return {
    response: new Response(body, { headers: { 'content-type': 'text/event-stream' } }),
    frame(name: string, data: unknown) {
      push(`event: ${name}\ndata: ${JSON.stringify(data)}\n\n`);
    },
    close() {
      ctrl.close();
    },
  };
}

let streams: ReturnType<typeof liveStream>[];
let fetchSpy: ReturnType<typeof vi.fn>;

function setScrollMetrics(el: HTMLElement, metrics: { scrollHeight: number; clientHeight: number; scrollTop: number }) {
  let top = metrics.scrollTop;
  Object.defineProperty(el, 'scrollHeight', { configurable: true, get: () => metrics.scrollHeight });
  Object.defineProperty(el, 'clientHeight', { configurable: true, get: () => metrics.clientHeight });
  Object.defineProperty(el, 'scrollTop', {
    configurable: true,
    get: () => top,
    set: (v: number) => { top = v; },
  });
  return {
    getTop: () => top,
    setHeight: (h: number) => { metrics.scrollHeight = h; },
  };
}

beforeEach(() => {
  localStorage.clear();
  useChatStore.setState(useChatStore.getInitialState());
  streams = [];
  vi.spyOn(api, 'getProviders').mockResolvedValue([provider()]);
  vi.spyOn(api, 'getConversations').mockResolvedValue([conv()]);
  vi.spyOn(api, 'getMessages').mockResolvedValue([]);
  vi.spyOn(api, 'getMemories').mockResolvedValue([]);
  vi.spyOn(api, 'getSummaries').mockResolvedValue([]);
  vi.spyOn(api, 'getHealth').mockResolvedValue({});
  vi.spyOn(api, 'getSkills').mockResolvedValue([]);
  vi.spyOn(api, 'patchConversation').mockImplementation(async (id, patch) => ({ ...conv(id), ...patch }));
  fetchSpy = vi.fn(async () => {
    const s = liveStream();
    streams.push(s);
    return s.response;
  });
  vi.stubGlobal('fetch', fetchSpy);
});

afterEach(() => {
  vi.restoreAllMocks();
  vi.unstubAllGlobals();
});

async function mountWith(messages: ChatMessage[]) {
  vi.mocked(api.getMessages).mockResolvedValue(messages);
  const view = render(<App />);
  await screen.findByRole('button', { name: 'P0.1 测试会话' });
  await waitFor(() => expect(useChatStore.getState().loading).toBe(false));
  return view;
}

function sendPrompt(text: string) {
  const box = screen.getByRole('textbox', { name: '消息输入框' });
  fireEvent.change(box, { target: { value: text } });
  fireEvent.keyDown(box, { key: 'Enter' });
}

describe('P0.1 消息操作、粘性滚动与思考过程折叠卡', () => {
  it('流式输出期间用户上滑不被拽回并显示回到底部按钮，点击后回到底部', async () => {
    const { container } = await mountWith([
      makeMsg({ id: 'u1', role: 'user', content: '历史提问' }),
      makeMsg({ id: 'a1', role: 'assistant', content: '历史回复' }),
    ]);

    const scrollEl = container.querySelector('.overflow-y-auto.px-4') as HTMLElement;
    expect(scrollEl).toBeTruthy();
    const metrics = setScrollMetrics(scrollEl, { scrollHeight: 2000, clientHeight: 600, scrollTop: 1400 });
    const scrollToSpy = vi.fn(({ top }: { top: number }) => { scrollEl.scrollTop = top; });
    Object.defineProperty(scrollEl, 'scrollTo', { configurable: true, value: scrollToSpy });

    // 发送新消息时先自动贴底
    sendPrompt('请详细分析');
    expect(metrics.getTop()).toBe(2000);

    // 用户向上滚动离开底部
    scrollEl.scrollTop = 300;
    fireEvent.scroll(scrollEl);
    const backBtn = await screen.findByRole('button', { name: '回到底部' });
    expect(backBtn).toBeVisible();

    // 收到新的流式增量后高度增加，但 scrollTop 保持在 300 不被拽回
    metrics.setHeight(2400);
    await act(async () => {
      streams[0].frame('text_delta', { delta: '增量正文内容' });
    });
    expect(metrics.getTop()).toBe(300);

    // 点击回到底部后恢复贴底并隐藏按钮
    fireEvent.click(backBtn);
    expect(scrollToSpy).toHaveBeenCalledWith({ top: 2400, behavior: 'smooth' });
    expect(metrics.getTop()).toBe(2400);
    expect(screen.queryByRole('button', { name: '回到底部' })).toBeNull();

    // 已在底部时继续流式增量会自动跟随贴底
    metrics.setHeight(2700);
    await act(async () => {
      streams[0].frame('text_delta', { delta: '继续输出' });
      streams[0].frame('done', { message_id: 'a2', source_message_id: 'u2', turn_id: 't2' });
      streams[0].close();
    });
    expect(metrics.getTop()).toBe(2700);
  });

  it('reasoning_delta 渲染原生折叠卡：思考中自动展开，正文开始到达后自动收起并允许手动展开', async () => {
    await mountWith([]);
    sendPrompt('1+1等于几');

    await act(async () => {
      streams[0].frame('reasoning_delta', { delta: '先计算个位加法' });
    });
    const summary = await screen.findByText('思考中…');
    const details = summary.closest('details') as HTMLDetailsElement;
    expect(details).toBeTruthy();
    expect(details.open).toBe(true);
    expect(screen.getByText('先计算个位加法')).toBeVisible();

    await act(async () => {
      streams[0].frame('text_delta', { delta: '等于 2。' });
      streams[0].frame('done', { message_id: 'a1', source_message_id: 'u1', turn_id: 't1' });
      streams[0].close();
    });
    expect(await screen.findByText('已思考（7 字）')).toBeVisible();
    await waitFor(() => expect(details.open).toBe(false));
    expect(screen.getByText('等于 2。')).toBeVisible();

    // 用户手动点击摘要后重新展开
    fireEvent.click(details.querySelector('summary')!);
    expect(details.open).toBe(true);
  });

  it('删除单条消息需要二次确认，取消不请求后端，确认后仅删单条', async () => {
    const delSpy = vi.spyOn(api, 'deleteMessage').mockResolvedValue({
      deleted_ids: ['u1'],
      preserved_attachment_ids: [],
    });
    await mountWith([
      makeMsg({ id: 'u1', role: 'user', content: '待删除消息' }),
      makeMsg({ id: 'a1', role: 'assistant', content: '保留回复' }),
    ]);

    const deleteButtons = screen.getAllByRole('button', { name: '删除消息' });
    fireEvent.click(deleteButtons[0]);
    fireEvent.click(screen.getByRole('button', { name: '取消删除消息' }));
    expect(delSpy).not.toHaveBeenCalled();

    fireEvent.click(screen.getAllByRole('button', { name: '删除消息' })[0]);
    fireEvent.click(screen.getByRole('button', { name: '确认删除消息' }));

    await waitFor(() => {
      expect(delSpy).toHaveBeenCalledWith('conv-1', 'u1', { includeFollowing: false });
    });
    expect(screen.queryByText('待删除消息')).toBeNull();
    expect(screen.getByText('保留回复')).toBeVisible();
  });

  it('编辑并重发带图用户消息时截断后续轮次、保留原附件并携带 attachment_ids 重发', async () => {
    const attachment: MessageAttachment = {
      id: 'att_0123456789abcdef',
      filename: 'diagram.png',
      mime_type: 'image/png',
      size_bytes: 128,
      width: 64,
      height: 64,
      url: '/api/attachments/att_0123456789abcdef',
    };
    const delSpy = vi.spyOn(api, 'deleteMessage').mockResolvedValue({
      deleted_ids: ['u1', 'a1'],
      preserved_attachment_ids: [attachment.id],
    });
    await mountWith([
      makeMsg({ id: 'u1', role: 'user', content: '旧问题', attachments: [attachment] }),
      makeMsg({ id: 'a1', role: 'assistant', content: '旧回答' }),
    ]);

    fireEvent.click(screen.getByRole('button', { name: '编辑消息' }));
    const editor = screen.getByRole('textbox', { name: '编辑消息内容' });
    fireEvent.change(editor, { target: { value: '修正后的问题' } });
    fireEvent.click(screen.getByRole('button', { name: '保存并重发' }));

    await waitFor(() => {
      expect(delSpy).toHaveBeenCalledWith('conv-1', 'u1', { includeFollowing: true, keepAttachments: true });
      expect(fetchSpy).toHaveBeenCalledTimes(1);
    });
    const reqBody = JSON.parse(String((fetchSpy.mock.calls[0][1] as RequestInit).body));
    expect(reqBody).toMatchObject({
      conversation_id: 'conv-1',
      content: '修正后的问题',
      attachment_ids: [attachment.id],
    });
    await act(async () => {
      streams[0].frame('text_delta', { delta: '新回答' });
      streams[0].frame('done', { message_id: 'a2', source_message_id: 'u2', turn_id: 't2' });
      streams[0].close();
    });
    expect(screen.queryByText('旧回答')).toBeNull();
    expect(screen.getByText('新回答')).toBeVisible();
  });

  it('重新生成与空正文失败回复的一键重试均可重发最近一条用户消息', async () => {
    const delSpy = vi.spyOn(api, 'deleteMessage').mockImplementation(async (_convId, messageId) => ({
      deleted_ids: messageId === 'u1' ? ['u1', 'a1', 'u2', 'a2'] : ['u2', 'a2'],
      preserved_attachment_ids: [],
    }));
    await mountWith([
      makeMsg({ id: 'u1', role: 'user', content: '第一问' }),
      makeMsg({ id: 'a1', role: 'assistant', content: '第一答' }),
      makeMsg({ id: 'u2', role: 'user', content: '第二问' }),
      makeMsg({ id: 'a2', role: 'assistant', content: '', delivery_status: 'failed', deliveryNote: '上游超时' }),
    ]);

    // 空正文失败回复直接展示醒目的重试生成按钮
    fireEvent.click(screen.getByRole('button', { name: '重试生成' }));
    await waitFor(() => expect(fetchSpy).toHaveBeenCalledTimes(1));
    expect(delSpy).toHaveBeenCalledWith('conv-1', 'u2', { includeFollowing: true, keepAttachments: false });
    expect(JSON.parse(String((fetchSpy.mock.calls[0][1] as RequestInit).body)).content).toBe('第二问');
    await act(async () => {
      streams[0].frame('text_delta', { delta: '第二答成功' });
      streams[0].frame('done', { message_id: 'a2b', source_message_id: 'u2b', turn_id: 't2b' });
      streams[0].close();
    });

    // 正常回复的重新生成会从对应用户轮次重发
    fireEvent.click(screen.getAllByRole('button', { name: '重新生成回复' })[0]);
    await waitFor(() => expect(fetchSpy).toHaveBeenCalledTimes(2));
    expect(delSpy).toHaveBeenLastCalledWith('conv-1', 'u1', { includeFollowing: true, keepAttachments: false });
    expect(JSON.parse(String((fetchSpy.mock.calls[1][1] as RequestInit).body)).content).toBe('第一问');
    await act(async () => {
      streams[1].frame('text_delta', { delta: '第一答重写' });
      streams[1].frame('done', { message_id: 'a1b', source_message_id: 'u1b', turn_id: 't1b' });
      streams[1].close();
    });
    expect(screen.getByText('第一答重写')).toBeVisible();
  });
});
