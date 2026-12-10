import { act, fireEvent, render, screen, waitFor, within } from '@testing-library/react';
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';
import { api } from '../api';
import { ModelSettings } from '../components/ModelSettings';
import { useChatStore } from '../store/useChatStore';
import type { ModelProvider, ProviderTestResult } from '../types';

const fixture: ModelProvider = {
  id: 'stored', name: '测试服务商', base_url: 'https://example.invalid/v1', models: ['saved-model'],
  is_enabled: true, has_key: true, masked_key: '****',
};
const btn = (name: string) => screen.getByRole('button', { name });
const click = (name: string) => fireEvent.click(btn(name));
const field = (name: string) => screen.getByLabelText(name);
const fill = (name: string, value: string) => fireEvent.change(field(name), { target: { value } });

beforeEach(() => useChatStore.setState(useChatStore.getInitialState()));
afterEach(() => vi.restoreAllMocks());
function mount(provider?: ModelProvider) {
  useChatStore.setState({ settingsOpen: true, providers: provider ? [provider] : [] });
  return render(<ModelSettings />);
}

describe('模型设置弹窗', () => {
  it('提供五种快捷填入预设，保护手写地址，并在失焦时自动清理 /chat/completions', () => {
    mount();
    const group = within(screen.getByRole('group', { name: '常用平台快捷填入' }));
    expect(group.getAllByRole('button')).toHaveLength(5);
    click('OpenAI 兼容');
    expect(field('API 地址')).toHaveValue('https://api.openai.com/v1');
    expect(field('可用模型 ID')).toHaveValue('');
    click('硅基流动');
    expect(field('API 地址')).toHaveValue('https://api.siliconflow.cn/v1');
    expect(field('可用模型 ID')).toHaveValue('');
    fill('API 地址', 'https://example.invalid/v1/chat/completions');
    click('DeepSeek');
    expect(field('API 地址')).toHaveValue('https://example.invalid/v1/chat/completions');
    fireEvent.blur(field('API 地址'));
    expect(field('API 地址')).toHaveValue('https://example.invalid/v1');
    expect(screen.getByText('已自动去掉末尾 /chat/completions')).toBeVisible();
    click('套用模板地址');
    expect(field('API 地址')).toHaveValue('https://api.deepseek.com');
    expect(field('可用模型 ID')).toHaveValue('');
  });

  it('极速接入：仅填地址和密钥，点击连接并保存时自动拉取前 3 个模型（优先推荐模型）并保存', async () => {
    const probe = vi.spyOn(api, 'testProvider').mockResolvedValueOnce({ ok: true, models: ['m1', 'deepseek-chat', 'm2', 'm3'] });
    const save = vi.spyOn(api, 'saveProvider').mockResolvedValueOnce({
      id: 'new', name: 'DeepSeek', base_url: 'https://api.deepseek.com', protocol: 'deepseek',
      models: ['deepseek-chat', 'm1', 'm2'], is_enabled: true, has_key: true, masked_key: '****',
    });
    mount();
    click('DeepSeek');
    fill('API 密钥', 'dummy-quick-key');
    click('连接并保存');
    await waitFor(() => expect(screen.queryByRole('dialog')).not.toBeInTheDocument());
    expect(probe).toHaveBeenCalledWith({ base_url: 'https://api.deepseek.com', api_key: 'dummy-quick-key', probe_mode: 'models' });
    expect(save).toHaveBeenCalledWith(expect.objectContaining({
      name: 'DeepSeek', base_url: 'https://api.deepseek.com', protocol: 'deepseek',
      models: ['deepseek-chat', 'm1', 'm2'], api_key: 'dummy-quick-key', api_key_action: 'replace', is_enabled: true,
    }));
  });

  it('自动拉取返回空列表或失败时不自动保存，展开手动填写模型 ID 兜底', async () => {
    vi.spyOn(api, 'testProvider')
      .mockResolvedValueOnce({ ok: true, models: [] })
      .mockRejectedValueOnce(new Error('401 Unauthorized'));
    const save = vi.spyOn(api, 'saveProvider');
    mount();
    click('DeepSeek');
    fill('API 密钥', 'dummy-key');
    click('连接并保存');
    expect(await screen.findByLabelText('手动填写模型 ID')).toBeVisible();
    expect(save).not.toHaveBeenCalled();
    expect(screen.getByRole('dialog')).toBeInTheDocument();
    click('填入 deepseek-chat');
    expect(btn('保存配置')).toBeVisible();

    fill('可用模型 ID', '');
    click('连接并保存');
    expect(await screen.findByText(/未能自动获取模型：401 Unauthorized/)).toBeVisible();
    expect(screen.getByLabelText('手动填写模型 ID')).toBeVisible();
    expect(save).not.toHaveBeenCalled();
  });

  it('主屏直接点获取模型即可展示并搜索候选列表，再实测回复，且支持切换记忆整理模型标签', async () => {
    const models = ['gpt-4o', 'gpt-4o-mini', 'claude-3-7-sonnet', 'deepseek-chat', 'deepseek-reasoner', 'gemini-2.5-flash', 'qwen-max'];
    const probe = vi.spyOn(api, 'testProvider').mockResolvedValueOnce({ ok: true, models })
      .mockResolvedValueOnce({ ok: true, models: [] });
    mount();
    fireEvent.click(screen.getByRole('tab', { name: '记忆整理模型' }));
    expect(screen.getByLabelText('记忆整理模型')).toBeVisible();
    fireEvent.click(screen.getByRole('tab', { name: '模型接入' }));

    fill('API 地址', 'relay.example.invalid');
    fireEvent.blur(field('API 地址'));
    expect(field('API 地址')).toHaveValue('https://relay.example.invalid');
    expect(screen.getByText(/请求预览：https:\/\/relay\.example\.invalid\/v1\/chat\/completions/)).toBeVisible();
    expect(btn('实测回复')).toBeDisabled();
    click('获取模型');
    expect(await screen.findByText(/已获取 7 个模型（点击勾选启用）/)).toBeVisible();
    expect(probe).toHaveBeenNthCalledWith(1, { base_url: 'https://relay.example.invalid', api_key: '', probe_mode: 'models' });
    fill('搜索候选模型', 'claude');
    expect(btn('claude-3-7-sonnet')).toBeVisible();
    expect(screen.queryByRole('button', { name: 'gpt-4o' })).not.toBeInTheDocument();
    click('清空模型搜索');
    click('一键填入前 3 个');
    expect(field('可用模型 ID')).toHaveValue('gpt-4o, gpt-4o-mini, claude-3-7-sonnet');
    click('实测回复');
    expect(await screen.findByText('实测通过：模型能够生成回复。')).toBeVisible();
    expect(probe).toHaveBeenNthCalledWith(2, { base_url: 'https://relay.example.invalid', api_key: '', probe_mode: 'chat', model: 'gpt-4o' });
  });

  it('编辑已激活的 Local Demo 并改填真实地址时提示占位模型，勾选真实模型自动替换并勾选用于当前对话', async () => {
    vi.spyOn(api, 'testProvider').mockResolvedValueOnce({ ok: true, models: ['gpt-4o', 'claude-3-7-sonnet'] });
    const demo: ModelProvider = {
      id: 'demo-1', name: 'Local Demo', base_url: 'https://relay.example.invalid',
      models: ['memorychat-demo'], is_enabled: true, has_key: true, masked_key: 'ah-****d53a',
    };
    useChatStore.setState({ settingsOpen: true, providers: [demo], selectedProviderId: 'demo-1', selectedModel: 'memorychat-demo' });
    render(<ModelSettings />);
    expect(screen.getByText(/当前仍是示例占位模型/)).toBeVisible();
    click('改名为 relay.example.invalid');
    expect(field('服务商名称')).toHaveValue('relay.example.invalid');
    click('获取模型');
    expect(await screen.findByRole('button', { name: 'gpt-4o' })).toBeVisible();
    click('gpt-4o');
    expect(field('可用模型 ID')).toHaveValue('gpt-4o');
    expect(screen.getByRole('checkbox', { name: /保存后用于当前对话/ })).toBeChecked();
  });

  it('对规范化同址复用密钥，异址不带服务商 ID，且忽略改址前迟到的结果', async () => {
    let finish!: (value: ProviderTestResult) => void;
    const probe = vi.spyOn(api, 'testProvider').mockReturnValueOnce(new Promise(resolve => { finish = resolve; }))
      .mockResolvedValueOnce({ ok: true, models: ['new-model'] });
    mount({ ...fixture, base_url: 'https://example.invalid/v1/models' });
    fill('API 地址', ' HTTPS://EXAMPLE.INVALID./v1//models/// ');
    click('获取模型');
    expect(probe).toHaveBeenNthCalledWith(1, expect.objectContaining({ provider_id: 'stored', api_key: '' }));
    fill('API 地址', 'https://other.invalid/v1');
    expect(screen.getByText(/不会复用旧地址密钥/)).toBeVisible();
    click('获取模型');
    expect(await screen.findByRole('button', { name: 'new-model' })).toBeVisible();
    expect(probe).toHaveBeenNthCalledWith(2, { base_url: 'https://other.invalid/v1', api_key: '', probe_mode: 'models' });
    await act(async () => finish({ ok: true, models: ['stale-model'] }));
    expect(screen.queryByRole('button', { name: 'stale-model' })).not.toBeInTheDocument();
  });

  it('允许清除官方配置的已存密钥并停用，不发送留存的草稿密钥', async () => {
    const save = vi.spyOn(api, 'saveProvider').mockResolvedValue({ ...fixture, is_enabled: false, has_key: false });
    mount({ ...fixture, base_url: 'https://api.deepseek.com' });
    fireEvent.click(screen.getByText(/高级选项/));
    fill('API 密钥', 'draft-only'); click('显示密钥'); click('清除已存密钥');
    expect(field('API 密钥')).toHaveValue('');
    expect(field('API 密钥')).toHaveAttribute('type', 'password');
    expect(screen.getByText('保存后将清除已存密钥。')).toBeVisible();
    fireEvent.click(screen.getByRole('checkbox', { name: '启用此服务商' }));
    expect(screen.getByRole('checkbox', { name: /保存后用于当前对话/ })).toBeDisabled();
    click('保存配置');
    await waitFor(() => expect(screen.queryByRole('dialog')).not.toBeInTheDocument());
    expect(save).toHaveBeenCalledWith(expect.objectContaining({ id: 'stored', api_key: '', api_key_action: 'clear', is_enabled: false }));
  });

  it.each([
    [{ status: 'current', writable: false, hint: '请备份旧库后升级' }, '请备份旧库后升级'],
    [{ status: 'legacy' }, '当前数据库只读'],
  ] as const)('展示只读状态 %j', (storage, expected) => {
    useChatStore.setState({ health: { storage } });
    mount();
    expect(within(screen.getByRole('dialog')).getByRole('alert')).toHaveTextContent(expected);
  });
});
