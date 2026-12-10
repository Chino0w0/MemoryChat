import { render, screen, fireEvent, waitFor, within } from '@testing-library/react';
import { describe, it, expect, vi, beforeEach } from 'vitest';
import App from '../App';
import { MarkdownRenderer } from '../components/MarkdownRenderer';
import { useChatStore } from '../store/useChatStore';
import type { Conversation, MemoryItem, ModelProvider } from '../types';

const MODEL = 'deepseek-chat';
const mockFetch = vi.fn();
globalThis.fetch = mockFetch as unknown as typeof fetch;

function jsonResponse(data: unknown) {
  return Promise.resolve({
    ok: true,
    status: 200,
    json: () => Promise.resolve(data),
  });
}

function sseResponse(frames: string[]) {
  const encoder = new TextEncoder();
  const stream = new ReadableStream<Uint8Array>({
    start(controller) {
      for (const frame of frames) {
        controller.enqueue(encoder.encode(frame));
      }
      controller.close();
    },
  });
  return Promise.resolve({
    ok: true,
    status: 200,
    body: stream,
    json: () => Promise.resolve({}),
  });
}

describe('MemoryChat Mainstream Chat UI', () => {
  let providersDb: ModelProvider[];
  let conversationsDb: Conversation[];
  let memoriesDb: MemoryItem[];

  beforeEach(() => {
    window.localStorage.clear();
    document.documentElement.removeAttribute('data-theme');

    useChatStore.setState({ ...useChatStore.getInitialState(), sidebarOpen: true });

    providersDb = [];
    conversationsDb = [];
    memoriesDb = [
      {
        id: 'm1',
        layer: 'profile',
        category: 'preference',
        content: '接口风格偏好 FastAPI',
        confidence: 0.95,
        is_pinned: true,
        is_enabled: true,
        status: 'active',
        created_at: '2026-11-25T15:00:00Z',
      },
    ];

    mockFetch.mockReset();
    mockFetch.mockImplementation((url: string, init?: RequestInit) => {
      const method = init?.method || 'GET';

      if (url.endsWith('/api/providers/test') && method === 'POST') {
        return jsonResponse({ ok: true, models: ['qwen2.5:7b', 'llama3.2:3b'] });
      }
      if (url.endsWith('/api/providers') && method === 'POST') {
        const body = JSON.parse(String(init?.body));
        const saved: ModelProvider = {
          id: body.id,
          name: body.name,
          base_url: body.base_url,
          models: body.models,
          is_enabled: true,
          has_key: Boolean(body.api_key),
          masked_key: body.api_key ? 'sk-****1234' : '',
        };
        providersDb = [saved, ...providersDb.filter((p) => p.id !== saved.id)];
        return jsonResponse(saved);
      }
      if (url.endsWith('/api/providers') && method === 'GET') {
        return jsonResponse(providersDb);
      }

      if (url.endsWith('/api/conversations') && method === 'GET') {
        return jsonResponse(conversationsDb);
      }
      if (url.endsWith('/api/conversations') && method === 'POST') {
        const body = JSON.parse(String(init?.body || '{}'));
        const created: Conversation = {
          id: `conv_${conversationsDb.length + 1}`,
          title: body.title || '新对话',
          active_provider_id: body.active_provider_id || '',
          active_model: body.active_model || '',
          memory_enabled: body.memory_enabled ?? true,
          active_skills: body.active_skills || [],
          created_at: new Date().toISOString(),
          updated_at: new Date().toISOString(),
        };
        conversationsDb = [created, ...conversationsDb];
        return jsonResponse(created);
      }
      if (url.includes('/api/conversations/') && method === 'PATCH') {
        const convId = decodeURIComponent(url.split('/api/conversations/')[1]);
        const patch = JSON.parse(String(init?.body || '{}'));
        conversationsDb = conversationsDb.map((c) => (c.id === convId ? { ...c, ...patch } : c));
        const found = conversationsDb.find((c) => c.id === convId) || { id: convId, ...patch };
        return jsonResponse(found);
      }
      if (url.includes('/messages') && method === 'GET') {
        return jsonResponse([]);
      }

      if (url.endsWith('/api/memories') && method === 'GET') {
        return jsonResponse(memoriesDb.filter((m) => m.status === 'active'));
      }
      if (url.endsWith('/api/memories') && method === 'POST') {
        const body = JSON.parse(String(init?.body || '{}'));
        const created: MemoryItem = {
          id: `mem_${memoriesDb.length + 1}`,
          layer: body.layer,
          category: body.category || 'general',
          content: body.content,
          confidence: 1.0,
          is_pinned: Boolean(body.is_pinned),
          is_enabled: true,
          status: 'active',
          created_at: new Date().toISOString(),
        };
        memoriesDb = [created, ...memoriesDb];
        return jsonResponse(created);
      }
      if (url.includes('/api/memories/') && method === 'PATCH') {
        const memId = decodeURIComponent(url.split('/api/memories/')[1]);
        const patch = JSON.parse(String(init?.body || '{}'));
        memoriesDb = memoriesDb.map((m) => (m.id === memId ? { ...m, ...patch } : m));
        return jsonResponse(memoriesDb.find((m) => m.id === memId));
      }

      if (url.endsWith('/api/summaries')) {
        return jsonResponse([]);
      }
      if (url.endsWith('/api/skills')) {
        return jsonResponse([
          { name: 'study-planner', description: '制定阶段化复习与课设里程碑计划' },
          { name: 'code-reviewer', description: '代码边界安全与可读性审查' },
        ]);
      }

      return jsonResponse({});
    });
  });

  it('starts with zero presets, toggles incognito dashed composer, and configures custom provider with protocol helper & model pills', async () => {
    render(<App />);

    await waitFor(() => {
      expect(useChatStore.getState().loading).toBe(false);
      expect(screen.getByText('有什么可以帮你？')).toBeInTheDocument();
    });
    expect(screen.getByText('未配置模型')).toBeInTheDocument();
    expect(screen.getByText('点击接入')).toBeInTheDocument();

    // Incognito toggle switches aria-pressed and applies dashed border on composer
    const incogBtn = screen.getByRole('button', { name: /关闭本会话记忆/i });
    expect(incogBtn).toHaveAttribute('aria-pressed', 'false');
    fireEvent.click(incogBtn);
    expect(incogBtn).toHaveAttribute('aria-pressed', 'true');
    const textarea = screen.getByLabelText('消息输入框');
    expect(textarea.closest('div')).toHaveStyle({ borderStyle: 'dashed' });

    // Open ModelSettings modal: starts completely blank (zero fake presets)
    fireEvent.click(screen.getByRole('button', { name: /切换或配置模型/i }));
    expect(screen.getByText('尚未添加服务商')).toBeInTheDocument();

    const urlInput = screen.getByLabelText(/API 地址/i) as HTMLInputElement;
    expect(urlInput.value).toBe('');

    // Protocol helper fills a blank or templated address
    fireEvent.click(screen.getByRole('button', { name: 'Ollama' }));
    expect(urlInput.value).toBe('http://127.0.0.1:11434/v1');

    fireEvent.click(screen.getByRole('button', { name: 'Gemini' }));
    expect(urlInput.value).toBe('https://generativelanguage.googleapis.com/v1beta/openai');

    // A handwritten custom URL is preserved when selecting a different template.
    fireEvent.change(urlInput, { target: { value: 'https://custom.invalid/v1' } });
    fireEvent.click(screen.getByRole('button', { name: 'OpenAI 兼容' }));
    expect(urlInput.value).toBe('https://custom.invalid/v1');

    // Masked API key show/hide eye toggle
    const keyInput = screen.getByLabelText('API 密钥') as HTMLInputElement;
    expect(keyInput.type).toBe('password');
    fireEvent.change(keyInput, { target: { value: 'dummy-ui-test-credential' } });
    fireEvent.click(screen.getByRole('button', { name: '显示密钥' }));
    expect(keyInput.type).toBe('text');

    // Test connection & pull discovered model pills
    fireEvent.click(screen.getByRole('button', { name: /获取模型/i }));
    expect(await screen.findByText(/已获取 2 个模型，请在上方勾选启用；未验证模型能否生成回复/i)).toBeInTheDocument();
    const probe = mockFetch.mock.calls.find(([url]) => url === '/api/providers/test');
    expect(JSON.parse(String(probe?.[1].body))).toMatchObject({ probe_mode: 'models' });

    // Toggle model pill selection & save custom provider
    fireEvent.change(screen.getByLabelText(/服务商名称/i), { target: { value: 'DeepSeek' } });
    fireEvent.change(screen.getByLabelText(/可用模型 ID/i), { target: { value: MODEL } });
    fireEvent.click(screen.getByRole('button', { name: /保存配置/i }));

    await waitFor(() => {
      expect(screen.getByRole('button', { name: '切换或配置模型' })).toHaveTextContent(MODEL);
    });
  });

  it('renders Markdown and fenced code blocks safely as React nodes without XSS execution', () => {
    const maliciousContent = [
      '请看以下安全示例与 `<img src=x onerror=alert(1)>` 内联代码：',
      '',
      '<script>window.__xss_triggered = true;</script>',
      '<img src="x" onerror="alert(1)" />',
      '[危险链接](javascript:alert(1)) 与 [安全文档](https://fastapi.tiangolo.com)',
      '',
      '```python',
      'from fastapi import FastAPI',
      '# <script>alert("code-xss")</script>',
      'app = FastAPI()',
      '```',
    ].join('\n');

    const { container } = render(<MarkdownRenderer content={maliciousContent} />);

    // Zero raw <script> or <img> elements injected into DOM
    expect(container.querySelector('script')).toBeNull();
    expect(container.querySelector('img')).toBeNull();

    // Unsafe javascript: scheme is blocked while https:// link is rendered safely
    const anchors = container.querySelectorAll('a');
    expect(anchors.length).toBe(1);
    expect(anchors[0]).toHaveAttribute('href', 'https://fastapi.tiangolo.com');

    // Fenced code block renders language header, copy button, and literal code text
    expect(screen.getByText('python')).toBeInTheDocument();
    expect(screen.getByRole('button', { name: '复制代码' })).toBeInTheDocument();
    expect(screen.getByText(/app = FastAPI\(\)/)).toBeInTheDocument();
  });

  it('supports click-to-edit inline memory text (PATCH /api/memories/{id}) and role="switch" enable toggle', async () => {
    render(<App />);

    // Open MemoryDrawer
    const memDrawerBtn = screen.getByRole('button', { name: /记忆面板开关/i });
    fireEvent.click(memDrawerBtn);

    const memText = await screen.findByText('接口风格偏好 FastAPI');
    expect(memText).toBeInTheDocument();

    // Click memory text to edit inline and press Enter to PATCH
    fireEvent.click(memText);
    const editInput = screen.getByLabelText('编辑记忆内容');
    fireEvent.change(editInput, { target: { value: '接口风格偏好 FastAPI + Pydantic v2' } });
    fireEvent.keyDown(editInput, { key: 'Enter' });

    await waitFor(() => {
      expect(screen.getByText('接口风格偏好 FastAPI + Pydantic v2')).toBeInTheDocument();
    });
    expect(
      mockFetch.mock.calls.some(
        ([url, init]) =>
          String(url).includes('/api/memories/m1') &&
          init?.method === 'PATCH' &&
          String(init.body).includes('FastAPI + Pydantic v2'),
      ),
    ).toBe(true);

    // Toggle accessible role="switch"
    const switchBtn = screen.getByRole('switch', { name: /切换记忆启用/i });
    expect(switchBtn).toHaveAttribute('aria-checked', 'true');
    fireEvent.click(switchBtn);

    await waitFor(() => {
      expect(switchBtn).toHaveAttribute('aria-checked', 'false');
    });
    expect(
      mockFetch.mock.calls.some(
        ([url, init]) =>
          String(url).includes('/api/memories/m1') &&
          init?.method === 'PATCH' &&
          String(init.body).includes('"is_enabled":false'),
      ),
    ).toBe(true);
  });

  it('toggles conversation active_skills via the Skills popover and supports inline conversation rename & theme switch', async () => {
    conversationsDb = [
      {
        id: 'conv_existing',
        title: '课设架构讨论',
        active_provider_id: '',
        active_model: '',
        memory_enabled: true,
        active_skills: [],
        created_at: new Date().toISOString(),
        updated_at: new Date().toISOString(),
      },
    ];

    render(<App />);

    await waitFor(() => {
      expect(screen.getByText('课设架构讨论')).toBeInTheDocument();
    });
    expect(screen.getByText('今天')).toBeInTheDocument();

    // Toggle Skills popover and check a skill
    fireEvent.click(screen.getByRole('button', { name: '挂载技能' }));
    const popover = screen.getByRole('dialog', { name: '技能选择列表' });
    const skillCheckbox = within(popover).getByRole('checkbox', { name: '启用技能 study-planner' });
    expect(skillCheckbox).not.toBeChecked();

    fireEvent.click(skillCheckbox);
    await waitFor(() => {
      expect(skillCheckbox).toBeChecked();
    });
    expect(
      mockFetch.mock.calls.some(
        ([url, init]) =>
          String(url).includes('/api/conversations/conv_existing') &&
          init?.method === 'PATCH' &&
          String(init.body).includes('"study-planner"'),
      ),
    ).toBe(true);

    // Inline conversation rename in Sidebar
    fireEvent.click(screen.getByRole('button', { name: '重命名会话 课设架构讨论' }));
    const renameInput = screen.getByLabelText('编辑会话标题');
    fireEvent.change(renameInput, { target: { value: '后端记忆网关讨论' } });
    fireEvent.keyDown(renameInput, { key: 'Enter' });

    await waitFor(() => {
      expect(screen.getByText('后端记忆网关讨论')).toBeInTheDocument();
    });

    // Theme switcher sets data-theme cleanly
    fireEvent.click(screen.getByRole('button', { name: '深色主题' }));
    expect(document.documentElement.getAttribute('data-theme')).toBe('dark');
    fireEvent.click(screen.getByRole('button', { name: '跟随系统主题' }));
    expect(document.documentElement.hasAttribute('data-theme')).toBe(false);
  });

  it('streams SSE provenance + tool_call pills and supports AbortController Stop button cancellation', async () => {
    providersDb = [
      {
        id: 'deepseek',
        name: 'DeepSeek',
        base_url: 'https://api.deepseek.com/v1',
        models: [MODEL],
        is_enabled: true,
        has_key: true,
      },
    ];

    let streamCallCount = 0;
    const baseImpl = mockFetch.getMockImplementation()!;
    mockFetch.mockImplementation((url: string, init?: RequestInit) => {
      if (url.endsWith('/api/chat/stream')) {
        streamCallCount += 1;
        if (streamCallCount === 1) {
          return sseResponse([
            `event: memory_context\ndata: ${JSON.stringify({
              items: [{ id: 'm1', source_kind: 'recall', layer: 'profile', category: 'preference', content: '接口风格偏好 FastAPI', score: 0.87, confidence: 0.95, is_pinned: true, is_enabled: true, status: 'active', created_at: '' }],
            })}\n\n`,
            `event: tool_call\ndata: ${JSON.stringify({ call_id: 'tc_1', name: 'memory_search', status: 'done' })}\n\n`,
            `event: text_delta\ndata: ${JSON.stringify({ delta: '已为您生成 FastAPI 示例。' })}\n\n`,
            `event: memory_updated\ndata: ${JSON.stringify({
              action: 'ADD',
              memory: {
                id: 'm_new_1',
                layer: 'episodic',
                category: 'project',
                content: '正在开发课设健康检查接口',
                confidence: 0.9,
                is_pinned: false,
                is_enabled: true,
                status: 'active',
                created_at: '',
              },
            })}\n\n`,
            `event: done\ndata: ${JSON.stringify({ message_id: 'msg_1', model: MODEL })}\n\n`,
          ]);
        }

        // Second stream stays open until aborted via Stop button
        const stream = new ReadableStream<Uint8Array>({
          start(controller) {
            const encoder = new TextEncoder();
            controller.enqueue(
              encoder.encode(`event: text_delta\ndata: ${JSON.stringify({ delta: '正在长篇生成中...' })}\n\n`),
            );
          },
        });
        return Promise.resolve({
          ok: true,
          status: 200,
          body: stream,
          json: () => Promise.resolve({}),
        });
      }
      return baseImpl(url, init);
    });

    render(<App />);
    await waitFor(() => {
      expect(screen.getByRole('button', { name: '切换或配置模型' })).toHaveTextContent(MODEL);
    });

    // Turn 1: complete SSE stream with memory provenance % and tool_call pill
    const input = screen.getByLabelText('消息输入框');
    fireEvent.change(input, { target: { value: '写一个健康检查路由' } });
    fireEvent.click(screen.getByRole('button', { name: '发送消息' }));

    expect(await screen.findByText('已为您生成 FastAPI 示例。')).toBeInTheDocument();
    expect(screen.getByText('引用来源 · 1 条')).toBeInTheDocument();
    expect(screen.getByText('87%')).toBeInTheDocument();
    expect(screen.getByText('memory_search')).toBeInTheDocument();
    expect(screen.getByText(/已记录记忆：正在开发课设健康检查接口/)).toBeInTheDocument();

    // Undo recorded memory inline
    fireEvent.click(screen.getByRole('button', { name: '撤销此条记忆' }));
    await waitFor(() => {
      expect(screen.queryByText(/已记录记忆：正在开发课设健康检查接口/)).toBeNull();
    });

    // Voice input button is cleanly disabled when SpeechRecognition is absent
    expect(screen.getByRole('button', { name: '语音输入' })).toBeDisabled();

    // Turn 2: hanging stream cancelled via Stop square button
    const dockedInput = screen.getByLabelText('消息输入框');
    fireEvent.change(dockedInput, { target: { value: '继续展开说明' } });
    fireEvent.click(screen.getByRole('button', { name: '发送消息' }));

    const stopBtn = await screen.findByRole('button', { name: '停止生成' });
    expect(await screen.findByText('正在长篇生成中...')).toBeInTheDocument();

    fireEvent.click(stopBtn);
    await waitFor(() => {
      expect(screen.queryByRole('button', { name: '停止生成' })).toBeNull();
    });
    expect(screen.getByRole('button', { name: '发送消息' })).toBeInTheDocument();
  });
});
