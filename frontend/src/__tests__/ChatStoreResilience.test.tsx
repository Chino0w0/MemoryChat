import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';
import { api } from '../api';
import { useChatStore } from '../store/useChatStore';
import type { Conversation, ModelProvider, ProviderUpsertPayload } from '../types';

const store = useChatStore.getState;
const provider = (id: string): ModelProvider => ({ id, name: id, base_url: 'https://example.invalid/v1', models: ['model'], is_enabled: true, has_key: false });
const conversation: Conversation = { id: 'chat', title: '会话', active_provider_id: 'old', active_model: 'model', memory_enabled: true, active_skills: [], created_at: '', updated_at: '' };
const draft: ProviderUpsertPayload = { id: 'new', name: '新服务', base_url: 'https://example.invalid/v1', api_key: '', models: ['model'] };
function deferred<T>() {
  let resolve!: (value: T) => void, reject!: (err: Error) => void;
  const promise = new Promise<T>((res, rej) => { resolve = res; reject = rej; });
  return { promise, resolve, reject };
}

beforeEach(() => {
  useChatStore.setState(useChatStore.getInitialState());
  vi.spyOn(api, 'getProviders').mockResolvedValue([provider('old'), provider('next')]);
  vi.spyOn(api, 'getConversations').mockResolvedValue([conversation]);
  vi.spyOn(api, 'getMemories').mockResolvedValue([]);
  vi.spyOn(api, 'getSummaries').mockResolvedValue([]);
  vi.spyOn(api, 'getSkills').mockResolvedValue([]);
  vi.spyOn(api, 'getMessages').mockResolvedValue([]);
  vi.spyOn(api, 'getHealth').mockResolvedValue({ storage: { status: 'current' } });
});
afterEach(() => vi.restoreAllMocks());

describe('工作区 Store 异步恢复', () => {
  it('次要数据失败仍保留已加载的技能并打开会话', async () => {
    vi.mocked(api.getMemories).mockRejectedValue(new Error('memory unavailable'));
    vi.mocked(api.getSummaries).mockRejectedValue(new Error('summary unavailable'));
    vi.mocked(api.getSkills).mockResolvedValue([{ name: 'skill', description: 'fixture' }]);
    await store().bootstrap();
    expect(store()).toMatchObject({ loading: false, loadFailed: false, activeConvId: 'chat', selectedProviderId: 'old', skills: [{ name: 'skill' }] });
    expect(store().notice).toContain('记忆、摘要');
  });

  it.each(['getProviders', 'getConversations'] as const)('核心 %s 失败阻止发送并可重新加载', async method => {
    vi.mocked(api[method]).mockRejectedValueOnce(new Error('core unavailable'));
    await store().bootstrap();
    expect(store()).toMatchObject({ loading: false, loadFailed: true, activeConvId: null });
    expect(store().notice).toContain('core unavailable');
    expect(api.getMessages).not.toHaveBeenCalled();
    await store().reloadView();
    expect(store()).toMatchObject({ loadFailed: false, activeConvId: 'chat' });
  });

  it('PATCH 失败回滚路由、记忆开关和技能，同时保留其他字段', async () => {
    await store().bootstrap();
    const pending = deferred<Conversation>();
    const patch = vi.spyOn(api, 'patchConversation').mockReturnValueOnce(pending.promise).mockRejectedValue(new Error('只读'));
    const routeChange = store().setSelectedModel('next', 'model');
    const memoryChange = store().toggleIncognito();
    const skillChange = store().toggleSkill('skill');
    expect(store()).toMatchObject({ selectedProviderId: 'next', incognito: true, activeSkills: ['skill'] });
    expect(store().conversations[0]).toMatchObject({ active_provider_id: 'next', memory_enabled: false, active_skills: ['skill'] });
    pending.reject(new Error('只读'));
    await Promise.all([routeChange, memoryChange, skillChange]);
    expect(store()).toMatchObject({ selectedProviderId: 'old', selectedModel: 'model', incognito: false, activeSkills: [] });
    expect(store().conversations).toEqual([conversation]);
    expect(store().notice).toContain('设置尚未保存：只读');
    expect(patch.mock.calls.map(([, delta]) => delta)).toEqual([
      { active_provider_id: 'next', active_model: 'model' }, { memory_enabled: false }, { active_skills: ['skill'] },
    ]);
  });

  it('较早的 PATCH 失败不会撤销较新的同字段乐观更新', async () => {
    await store().bootstrap();
    useChatStore.setState(s => ({ providers: [...s.providers, provider('new')] }));
    const first = deferred<Conversation>(), second = deferred<Conversation>();
    const patch = vi.spyOn(api, 'patchConversation').mockReturnValueOnce(first.promise).mockReturnValueOnce(second.promise);
    const firstChange = store().setSelectedModel('next', 'model');
    const secondChange = store().setSelectedModel('new', 'model');
    first.reject(new Error('first failed'));
    await firstChange;
    expect(store().selectedProviderId).toBe('new');
    expect(store().conversations[0].active_provider_id).toBe('new');
    await vi.waitFor(() => expect(patch).toHaveBeenCalledTimes(2));
    second.resolve({ ...conversation, active_provider_id: 'new' });
    await secondChange;
    expect(store().selectedProviderId).toBe('new');
  });

  it('DELETE 成功后直接更新本地列表并提示修复受影响的会话', async () => {
    await store().bootstrap();
    vi.mocked(api.getProviders).mockRejectedValue(new Error('refresh unavailable'));
    const remove = vi.spyOn(api, 'deleteProvider').mockResolvedValue({ deleted: true });
    await store().deleteProvider('old');
    expect(remove).toHaveBeenCalledWith('old');
    expect(api.getProviders).toHaveBeenCalledTimes(1);
    expect(store().providers.map(p => p.id)).toEqual(['next']);
    expect(store().selectedProviderId).toBe('old');
    expect(store().notice).toMatch(/1 个会话.*重新选择模型/);
  });

  it('服务商保存成功但绑定失败，保留配置并向调用者报告部分失败', async () => {
    await store().bootstrap();
    vi.spyOn(api, 'saveProvider').mockResolvedValue(provider('new'));
    vi.spyOn(api, 'patchConversation').mockRejectedValue(new Error('访问被拒绝'));
    await expect(store().saveProvider(draft, 'model')).rejects.toThrow('服务商已保存，但未切换当前对话：访问被拒绝');
    expect(store().providers.map(p => p.id)).toContain('new');
    expect(store().selectedProviderId).toBe('old');
    expect(store().conversations).toEqual([conversation]);
  });
});
