import { fireEvent, render, screen, waitFor, within } from '@testing-library/react';
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';
import App from '../App';
import { useChatStore } from '../store/useChatStore';
import type { Conversation, ModelProvider, ProviderUpsertPayload } from '../types';

const OFFICIAL = 'https://api.deepseek.com';
const MODEL = 'deepseek-chat';
const KEY = 'dummy-frontend-fixture-only';
type Profile = ProviderUpsertPayload;
const example = (id: string, name: string, base_url: string, api_key: string): Profile =>
  ({ id, name, base_url, api_key, models: [MODEL], is_enabled: true });

// 只替换 fetch 边界：App、设置弹窗、Zustand、真实请求序列化和 SSE 消费均实际运行。
function fakeBackend(initial: Profile[] = [], active?: Profile) {
  const profiles = new Map(initial.map(p => [p.id, p]));
  const publicProfile = (p: Profile): ModelProvider => ({ id: p.id, name: p.name, base_url: p.base_url,
    has_key: Boolean(p.api_key), masked_key: p.api_key ? '****' : '', models: p.models, is_enabled: p.is_enabled ?? true });
  const conversation: Conversation = { id: 'existing', title: '已有的空会话', active_provider_id: active?.id ?? '',
    active_model: active?.models[0] ?? '', memory_enabled: true, active_skills: [], created_at: '', updated_at: '' };
  const calls: { url: string; method: string; body: Record<string, unknown>; init: RequestInit }[] = [];
  const probe = { respond: undefined as (() => Response) | undefined };
  let turn = 0;
  vi.stubGlobal('fetch', async (url: string, init: RequestInit = {}) => {
    const method = init.method ?? 'GET';
    const body = JSON.parse(String(init.body ?? '{}'));
    calls.push({ url, method, body, init });
    if (method === 'GET' && url === '/api/providers') return Response.json([...profiles.values()].map(publicProfile));
    if (method === 'POST' && url === '/api/providers/test') {
      if (probe.respond) return probe.respond();
      const existing = profiles.get(body.provider_id);
      const key = body.api_key || (existing?.base_url === body.base_url ? existing?.api_key : '');
      if (body.base_url === OFFICIAL && key !== KEY) return Response.json({ detail: 'fixture: authentication required' }, { status: 401 });
      return Response.json({ ok: true, models: [MODEL], probe_scope: 'models', tool_support: 'unverified' });
    }
    if (method === 'POST' && url === '/api/providers') {
      const previous = profiles.get(body.id);
      const saved: Profile = { ...body, api_key: body.api_key_action === 'clear' ? ''
        : body.api_key || (previous?.base_url === body.base_url ? previous?.api_key : '') || '' };
      profiles.set(saved.id, saved);
      return Response.json(publicProfile(saved));
    }
    if (url === '/api/conversations' && method === 'GET') return Response.json([conversation]);
    if (url === '/api/conversations/existing' && method === 'PATCH') return Response.json(Object.assign(conversation, body));
    if (url === '/api/health' && method === 'GET') return Response.json({ storage: { status: 'current' } });
    if (method === 'GET' && ['/api/conversations/existing/messages', '/api/memories', '/api/summaries', '/api/skills'].includes(url)) return Response.json([]);
    if (method === 'POST' && url === '/api/chat/stream') {
      const profile = profiles.get(body.provider_id);
      if (!profile?.models.includes(body.model) || (profile.base_url === OFFICIAL && profile.api_key !== KEY)) {
        return Response.json({ detail: 'fixture: wrong provider, model or credential' }, { status: 401 });
      }
      const text = `已通过 ${profile.name} 回复第 ${++turn} 轮`;
      return new Response(`event: text_delta\ndata: ${JSON.stringify({ delta: text })}\n\nevent: done\ndata: ${JSON.stringify({ model: body.model, message_id: 'a' + turn, source_message_id: 'u' + turn, turn_id: 't' + turn })}\n\n`,
        { headers: { 'Content-Type': 'text/event-stream' } });
    }
    throw new Error('测试禁止访问其他端点：' + method + ' ' + url);
  });
  return { profiles, conversation, calls, probe, requests: (url: string, method = 'POST') => calls.filter(c => c.url === url && c.method === method) };
}

const button = (name: string | RegExp) => screen.getByRole('button', { name });
const click = (name: string | RegExp) => fireEvent.click(button(name));
const field = (label: string) => screen.getByLabelText(label) as HTMLInputElement;
const fill = (label: string, value: string) => fireEvent.change(field(label), { target: { value } });
const binding = () => screen.getByRole('checkbox', { name: /保存后用于当前对话/ });
async function mount() {
  const view = render(<App />);
  await waitFor(() => expect(useChatStore.getState().activeConvId).toBe('existing'));
  await waitFor(() => expect(useChatStore.getState().loading).toBe(false));
  return view;
}
function settingsMenu() { click('切换或配置模型'); click('配置模型服务商...'); }
async function save(label: '保存配置' | '连接并保存' = '保存配置') {
  click(label);
  await waitFor(() => expect(screen.queryByRole('dialog', { name: '模型设置' })).not.toBeInTheDocument());
}
async function send(text: string, reply: string) {
  fill('消息输入框', text); click('发送消息');
  expect(await screen.findByText(reply)).toBeVisible();
}

beforeEach(() => { localStorage.clear(); sessionStorage.clear(); useChatStore.setState(useChatStore.getInitialState()); });
afterEach(() => vi.unstubAllGlobals());

describe('正式设置页到聊天请求的凭据链路', () => {
  it('空会话从官方快捷填入填写密钥、自动探测并保存；重开后聊天只携带绑定的服务商和模型', async () => {
    const backend = fakeBackend();
    const view = await mount();
    click('配置模型与 API Key'); click('DeepSeek');
    expect(field('服务商名称')).toHaveValue('DeepSeek');
    expect(field('API 地址')).toHaveValue(OFFICIAL);
    expect(field('可用模型 ID')).toHaveValue('');
    const keyField = field('API 密钥');
    expect(keyField).toHaveAttribute('type', 'password'); expect(keyField).toHaveValue(''); expect(keyField).toHaveFocus();
    expect(keyField).toHaveAccessibleDescription(/明文.*后端 SQLite.*backend\/data\/memorychat.db/);
    expect(binding()).toBeChecked();
    click('获取模型'); click('连接并保存');
    expect(screen.getByText('请先填写 DeepSeek API Key。')).toBeVisible();
    expect(backend.requests('/api/providers/test')).toHaveLength(0); expect(backend.requests('/api/providers')).toHaveLength(0);

    fill('API 密钥', '  ' + KEY + '  ');
    await save('连接并保存');
    expect(backend.requests('/api/providers/test')[0].body).toEqual({ base_url: OFFICIAL, api_key: KEY, probe_mode: 'models' });
    expect(backend.requests('/api/chat/stream')).toHaveLength(0);
    const [saved] = backend.requests('/api/providers');
    expect(saved.body).toMatchObject({ name: 'DeepSeek', base_url: OFFICIAL, models: [MODEL], api_key: KEY, api_key_action: 'replace' });
    expect(saved.init).toMatchObject({ mode: 'same-origin', redirect: 'error' });
    expect(backend.conversation).toMatchObject({ active_provider_id: saved.body.id, active_model: MODEL });
    expect(keyField).toHaveValue('');

    view.unmount(); useChatStore.setState(useChatStore.getInitialState()); await mount();
    await send('测试新配置', '已通过 DeepSeek 回复第 1 轮');
    const [chat] = backend.requests('/api/chat/stream');
    expect(chat.body).toMatchObject({ conversation_id: 'existing', provider_id: saved.body.id, model: MODEL });
    expect(chat.body).not.toHaveProperty('api_key');
    expect(new Headers(chat.init.headers).has('Authorization')).toBe(false);
    expect(backend.calls.filter(c => JSON.stringify(c.body).includes(KEY)).map(c => c.url)).toEqual(['/api/providers/test', '/api/providers']);
    expect(JSON.stringify([useChatStore.getState(), localStorage, sessionStorage])).not.toContain(KEY);
  });

  it('从缺 Key 入口编辑实际选中的服务，不编辑列表首项或上次浏览项；留空只复用同地址已保存的 Key', async () => {
    const other = example('local', '本机', 'http://127.0.0.1:11434/v1', '');
    const selected = example('bound', '已绑定的官方配置', OFFICIAL, '');
    const backend = fakeBackend([other, selected], selected); await mount();
    click('填写 DeepSeek API Key');
    expect(field('服务商名称')).toHaveValue(selected.name);
    click(/^本机/); click('关闭设置弹窗'); click('填写 DeepSeek API Key');
    expect(field('服务商名称')).toHaveValue(selected.name);
    fill('API 密钥', KEY); await save();
    expect(backend.requests('/api/providers')[0].body.id).toBe('bound');
    settingsMenu(); expect(field('API 密钥')).toHaveValue('');
    expect(field('API 密钥').placeholder).toContain('留空保持不变');
    click('获取模型'); expect(await screen.findByText(/未验证模型能否生成回复/)).toBeVisible();
    expect(backend.requests('/api/providers/test')[0].body).toEqual({ provider_id: 'bound', base_url: OFFICIAL, api_key: '', probe_mode: 'models' });
    await save(); expect(backend.requests('/api/providers')[1].body).toMatchObject({ api_key: '', api_key_action: 'keep' });
    await send('确认复用', '已通过 已绑定的官方配置 回复第 1 轮');

    settingsMenu(); fill('API 密钥', 'dummy-new-address-draft'); click('显示密钥');
    fill('API 地址', 'https://different.invalid/v1');
    expect(field('API 密钥')).toHaveValue('dummy-new-address-draft'); expect(field('API 密钥')).toHaveAttribute('type', 'password');
    expect(screen.getByText('地址已更改，不会复用旧地址密钥。')).toBeVisible();
    click('获取模型'); expect(await screen.findByText(/未验证模型能否生成回复/)).toBeVisible();
    expect(backend.requests('/api/providers/test')[1].body).toEqual({ base_url: 'https://different.invalid/v1', api_key: 'dummy-new-address-draft', probe_mode: 'models' });
  });

  it('其他服务已有同名模型时新建快捷接入是新配置，仅在用户勾选后切换现有对话', async () => {
    const existing = example('original', '原服务', 'http://127.0.0.1:11434/v1', '');
    const backend = fakeBackend([existing], existing); await mount(); settingsMenu();
    fill('API 密钥', 'dummy-unrelated-draft'); click('添加模型'); click('DeepSeek');
    expect(binding()).not.toBeChecked(); expect(field('API 密钥')).toHaveValue('');
    fill('API 密钥', KEY); await save('连接并保存');
    const added = backend.requests('/api/providers')[0].body.id;
    expect(added).not.toBe(existing.id); expect(backend.profiles.get(existing.id)).toEqual(existing);
    expect(backend.requests('/api/conversations/existing', 'PATCH')).toHaveLength(0);
    await send('仍用本机', '已通过 原服务 回复第 1 轮');
    settingsMenu(); fireEvent.click(within(screen.getByRole('region', { name: '模型服务商' })).getByRole('button', { name: /^DeepSeek/ }));
    fireEvent.click(binding()); await save(); await send('现在切换', '已通过 DeepSeek 回复第 2 轮');
    expect(backend.requests('/api/chat/stream').map(c => c.body.provider_id)).toEqual([existing.id, added]);
    expect(backend.conversation.active_provider_id).toBe(added);
  });

  it('不把测试服务回显的输入密钥当作错误文案或模型选项', async () => {
    const backend = fakeBackend(); await mount(); click('配置模型与 API Key'); click('DeepSeek'); fill('API 密钥', KEY);
    backend.probe.respond = () => Response.json({ ok: true, models: ['bad-' + KEY] }); click('获取模型');
    expect(await screen.findByText(/无效的模型列表/)).toBeVisible(); expect(document.body.textContent).not.toContain(KEY);
    backend.probe.respond = () => Response.json({ detail: 'echo ' + KEY }, { status: 401 }); click('获取模型');
    expect(await screen.findByText(/包含密钥的错误信息，已隐藏/)).toBeVisible(); expect(document.body.textContent).not.toContain(KEY);
    expect(backend.requests('/api/providers')).toHaveLength(0);
  });
});
