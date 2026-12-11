import { act, fireEvent, render, screen, waitFor, within } from '@testing-library/react';
import { beforeEach, describe, expect, it, vi } from 'vitest';
import { ChatComposer } from '../components/chat/ChatComposer';
import { Sidebar } from '../components/Sidebar';
import { PersonaModal } from '../components/memory/PersonaModal';
import { ToneModal } from '../components/memory/ToneModal';
import { BUILTIN_PERSONA_OVERRIDES_KEY, DEFAULT_PERSONAS } from '../personas';
import { useChatStore } from '../store/useChatStore';
import { DEFAULT_TONES, TONES_KEY } from '../tones';

function sseStream(events: Array<[string, Record<string, unknown>]>): Response {
  const body = events.map(([name, data]) => `event: ${name}\ndata: ${JSON.stringify(data)}\n\n`).join('');
  return new Response(body, { status: 200, headers: { 'Content-Type': 'text/event-stream' } });
}

describe('editable built-in personas and anti-AI-ism tone presets', () => {
  beforeEach(() => {
    vi.restoreAllMocks();
    window.localStorage.clear();
    useChatStore.setState({
      sidebarOpen: true,
      drawerOpen: false,
      loading: false,
      loadFailed: false,
      streaming: false,
      incognito: false,
      notice: '',
      activeConvId: 'conv-tone',
      conversations: [
        {
          id: 'conv-tone',
          title: '语气测试对话',
          active_provider_id: 'p1',
          active_model: 'deepseek-flash',
          memory_enabled: true,
          active_skills: [],
          space_id: 'coding',
          preset_id: 'coding-assistant',
          created_at: '2026-12-11T00:00:00Z',
          updated_at: '2026-12-11T00:00:00Z',
        },
      ],
      messages: [],
      providers: [
        {
          id: 'p1',
          name: 'Local Demo',
          base_url: 'http://127.0.0.1:11434/v1',
          models: ['deepseek-flash'],
          is_enabled: true,
          has_key: true,
        },
      ],
      selectedProviderId: 'p1',
      selectedModel: 'deepseek-flash',
      worker: { mode: 'follow' },
      health: { features: { spaces: true, hybrid_index: true } },
      presets: [
        {
          id: 'coding-assistant',
          name: '理性编程搭档',
          space_id: 'coding',
          system_style: DEFAULT_PERSONAS[0].style,
          default_memory_enabled: true,
          is_builtin: true,
        },
        {
          id: 'code-review',
          name: '毒舌参谋',
          space_id: 'coding',
          system_style: DEFAULT_PERSONAS[2].style,
          default_memory_enabled: true,
          is_builtin: true,
        },
      ],
      activeSpaceId: 'coding',
      activePresetId: 'coding-assistant',
      activePersonaId: 'coding-assistant',
      builtinPersonaOverrides: {},
      excludedNoteIdsByPersona: {},
      aboutMeNotesReady: true,
      noteSections: [
        { id: 'n1', space_id: 'coding', heading: '技术栈', content: 'Python + React', status: 'active', is_pinned: true, version: 1, sort_order: 0, origin: 'auto' },
        { id: 'n2', space_id: 'coding', heading: '作息习惯', content: '23:30 睡觉', status: 'active', is_pinned: true, version: 1, sort_order: 1, origin: 'auto' },
      ],
      activeToneId: 'original',
      toneOverrides: {},
      customTones: [],
      personaModalOpen: false,
      editingPersonaId: null,
      toneModalOpen: false,
      editingToneId: null,
    });
  });

  it('allows editing and resetting DB-backed built-in personas and hiding their memory dimensions', async () => {
    const patches: Array<{ url: string; body: Record<string, unknown> }> = [];
    vi.spyOn(globalThis, 'fetch').mockImplementation(async (input, init) => {
      const url = typeof input === 'string' ? input : input instanceof URL ? input.toString() : input.url;
      const body = init?.body ? JSON.parse(String(init.body)) : {};
      if (url === '/api/presets/coding-assistant' && init?.method === 'PATCH') {
        patches.push({ url, body });
        return Response.json({
          id: 'coding-assistant',
          name: body.name,
          space_id: 'coding',
          system_style: body.system_style,
          default_memory_enabled: true,
          is_builtin: true,
        });
      }
      return Response.json({});
    });

    render(<><Sidebar theme="light" onChangeTheme={vi.fn()} /><PersonaModal /></>);
    fireEvent.click(screen.getByRole('button', { name: '编辑性格 理性编程搭档' }));
    const dialog = screen.getByRole('dialog', { name: '编辑性格' });
    fireEvent.change(within(dialog).getByLabelText('性格名称'), { target: { value: '硬核代码搭档' } });
    fireEvent.change(within(dialog).getByLabelText('性格描述'), { target: { value: '只讲代码和性能基准，不闲聊。' } });
    fireEvent.click(within(dialog).getByLabelText('作息习惯'));
    fireEvent.click(within(dialog).getByRole('button', { name: '保存性格' }));

    await waitFor(() => expect(patches).toHaveLength(1));
    expect(patches[0].body).toEqual({ name: '硬核代码搭档', system_style: '只讲代码和性能基准，不闲聊。' });
    expect(useChatStore.getState().excludedNoteIdsByPersona['coding-assistant']).toEqual(['n2']);
    expect(screen.getByRole('button', { name: '硬核代码搭档' })).toBeVisible();

    fireEvent.click(screen.getByRole('button', { name: '编辑性格 硬核代码搭档' }));
    const reopened = screen.getByRole('dialog', { name: '编辑性格' });
    fireEvent.click(within(reopened).getByRole('button', { name: '恢复默认' }));
    await waitFor(() => expect(patches).toHaveLength(2));
    expect(patches[1].body).toEqual({ name: '理性编程搭档', system_style: DEFAULT_PERSONAS[0].style });
    expect(useChatStore.getState().excludedNoteIdsByPersona['coding-assistant']).toBeUndefined();
  });

  it('persists virtual built-in persona edits locally and sends updated persona_style with empty preset_id', async () => {
    const streamBodies: Array<Record<string, unknown>> = [];
    vi.spyOn(globalThis, 'fetch').mockImplementation(async (input, init) => {
      const url = typeof input === 'string' ? input : input instanceof URL ? input.toString() : input.url;
      if (url === '/api/chat/stream') {
        streamBodies.push(JSON.parse(String(init?.body)));
        return sseStream([
          ['delta', { text: '收到' }],
          ['done', { message_id: 'm2', source_message_id: 'm1' }],
        ]);
      }
      return Response.json({});
    });

    render(<><Sidebar theme="light" onChangeTheme={vi.fn()} /><PersonaModal /></>);
    fireEvent.click(screen.getByRole('button', { name: '温柔树洞朋友' }));
    fireEvent.click(screen.getByRole('button', { name: '编辑性格 温柔树洞朋友' }));
    const dialog = screen.getByRole('dialog', { name: '编辑性格' });
    fireEvent.change(within(dialog).getByLabelText('性格描述'), { target: { value: '像深夜小酒馆老友，慢节奏陪聊。' } });
    fireEvent.click(within(dialog).getByRole('button', { name: '保存性格' }));

    await waitFor(() => expect(screen.queryByRole('dialog', { name: '编辑性格' })).toBeNull());
    expect(window.localStorage.getItem(BUILTIN_PERSONA_OVERRIDES_KEY)).toContain('深夜小酒馆老友');

    await act(async () => {
      await useChatStore.getState().sendMessage('今天有点累');
    });
    expect(streamBodies[0]).toMatchObject({
      preset_id: '',
      persona_style: '像深夜小酒馆老友，慢节奏陪聊。',
    });
    expect(streamBodies[0]).not.toHaveProperty('tone_style');
  });

  it('selects, edits, creates, resets, and sends tone_style only when non-original tone is active', async () => {
    const streamBodies: Array<Record<string, unknown>> = [];
    vi.spyOn(globalThis, 'fetch').mockImplementation(async (input, init) => {
      const url = typeof input === 'string' ? input : input instanceof URL ? input.toString() : input.url;
      if (url === '/api/chat/stream') {
        streamBodies.push(JSON.parse(String(init?.body)));
        return sseStream([
          ['delta', { text: '行，直说。' }],
          ['done', { message_id: 'm2', source_message_id: 'm1' }],
        ]);
      }
      return Response.json({});
    });

    render(<><ChatComposer placement="docked" readOnly={false} /><ToneModal /></>);
    const trigger = screen.getByRole('button', { name: '选择说话语气' });
    expect(trigger).toHaveTextContent('语气 · 原味');

    // Open tone menu, select 活人口语, and send a message
    fireEvent.click(trigger);
    const menu = screen.getByRole('menu', { name: '说话语气预设' });
    const humanItem = within(menu).getByRole('menuitemradio', { name: /活人口语/ });
    expect(humanItem).toHaveAttribute('aria-checked', 'false');
    fireEvent.click(humanItem);
    expect(trigger).toHaveTextContent('语气 · 活人口语');

    await act(async () => {
      await useChatStore.getState().sendMessage('聊聊这个架构');
    });
    expect(streamBodies[0].tone_style).toBe(DEFAULT_TONES.find(t => t.id === 'human')?.prompt);

    // Edit built-in 活人口语 prompt and then reset to default
    fireEvent.click(trigger);
    fireEvent.click(screen.getByRole('button', { name: '编辑语气 活人口语' }));
    const editDialog = screen.getByRole('dialog', { name: /编辑语气：活人口语/ });
    fireEvent.change(within(editDialog).getByLabelText(/语气提示词/), { target: { value: '纯口语短句，绝不废话。' } });
    fireEvent.click(within(editDialog).getByRole('button', { name: '保存语气' }));
    expect(window.localStorage.getItem(TONES_KEY)).toContain('纯口语短句，绝不废话。');

    fireEvent.click(trigger);
    fireEvent.click(screen.getByRole('button', { name: '编辑语气 活人口语' }));
    const editAgain = screen.getByRole('dialog', { name: /编辑语气：活人口语/ });
    fireEvent.click(within(editAgain).getByRole('button', { name: '恢复默认' }));
    expect(useChatStore.getState().toneOverrides.human).toBeUndefined();

    // Create and then delete a custom tone
    fireEvent.click(trigger);
    fireEvent.click(screen.getByRole('menuitem', { name: '+ 新建语气预设' }));
    const createDialog = screen.getByRole('dialog', { name: '新建语气预设' });
    fireEvent.change(within(createDialog).getByLabelText('语气名称'), { target: { value: '港片老哥' } });
    fireEvent.change(within(createDialog).getByLabelText(/语气提示词/), { target: { value: '简洁干脆带点烟火气，不拽书面词。' } });
    fireEvent.click(within(createDialog).getByRole('button', { name: '创建并启用' }));
    expect(trigger).toHaveTextContent('语气 · 港片老哥');

    fireEvent.click(trigger);
    fireEvent.click(screen.getByRole('button', { name: '编辑语气 港片老哥' }));
    const customEdit = screen.getByRole('dialog', { name: /编辑语气：港片老哥/ });
    fireEvent.click(within(customEdit).getByRole('button', { name: '删除语气' }));
    expect(trigger).toHaveTextContent('语气 · 原味');

    // Verify 原味 omits tone_style completely
    await act(async () => {
      await useChatStore.getState().sendMessage('回到原味');
    });
    expect(streamBodies[1]).not.toHaveProperty('tone_style');
  });
});
