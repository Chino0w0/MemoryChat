import type { StateCreator } from 'zustand';
import { api } from '../../api';
import type { ModelProvider, ProviderUpsertPayload, WorkerChoice } from '../../types';
import { available, WORKER_KEY } from '../modelRouting';
import type { ChatStore } from '../useChatStore';
import type { createConversationSlice } from './conversationSlice';
import { describeError, type SpaceRuntime } from './spaceSlice';

export interface ProviderSlice {
  providers: ModelProvider[];
  worker: WorkerChoice;
  setWorker: (choice: Exclude<WorkerChoice, { mode: 'invalid' }>) => void;
  saveProvider: (payload: ProviderUpsertPayload, chatModel?: string) => Promise<void>;
  deleteProvider: (id: string) => Promise<void>;
}

export class ProviderSavedRouteError extends Error {
  constructor(detail: string) { super(`服务商已保存，但未切换当前对话：${detail}`); }
}

export const PROVIDER_REMOVED_NOTICE = '服务商已删除。';

export function createProviderSlice(
  runtime: SpaceRuntime, selectModel: ReturnType<typeof createConversationSlice>['selectModel'],
  set: Parameters<StateCreator<ChatStore>>[0], get: () => ChatStore,
): ProviderSlice {
  return {
    providers: [], worker: { mode: 'follow' },
    setWorker: choice => {
      if (choice.mode === 'fixed' && !available(get().providers, choice.providerId, choice.model)) return;
      try {
        localStorage.setItem(WORKER_KEY, JSON.stringify(choice.mode === 'fixed' ? { mode: 'fixed', providerId: choice.providerId, model: choice.model } : { mode: 'follow' }));
        set({ worker: choice, notice: '' });
      } catch { set({ notice: '浏览器不允许保存偏好，未切换整理模型。' }); }
    },
    saveProvider: async (payload, chatModel) => {
      const epoch = runtime.view, before = get();
      const saved = await api.saveProvider(payload);
      set(s => ({ providers: s.providers.some(p => p.id === saved.id)
        ? s.providers.map(p => p.id === saved.id ? saved : p) : [...s.providers, saved] }));
      if (!chatModel) return;
      const now = get();
      // A late save must not reroute another conversation or overwrite a new model selection.
      if (epoch !== runtime.view || now.activeConvId !== before.activeConvId || now.selectedProviderId !== before.selectedProviderId || now.selectedModel !== before.selectedModel) {
        throw new ProviderSavedRouteError('会话或模型选择已更改，请手动选择保存的模型。');
      }
      const result = await selectModel(saved.id, chatModel, true);
      if (!result.ok) throw new ProviderSavedRouteError(describeError(result.error));
    },
    deleteProvider: async id => {
      await api.deleteProvider(id);
      set(s => {
        const affected = s.conversations.filter(c => c.active_provider_id === id).length;
        const activeAffected = s.selectedProviderId === id;
        const notice = affected || activeAffected
          ? `${PROVIDER_REMOVED_NOTICE}${affected ? `有 ${affected} 个会话仍绑定此服务商。` : ''}请为受影响的会话重新选择模型。`
          : s.notice;
        // Keep invalid routes visible; never silently send to a different provider.
        return { providers: s.providers.filter(p => p.id !== id), notice };
      });
    },
  };
}
