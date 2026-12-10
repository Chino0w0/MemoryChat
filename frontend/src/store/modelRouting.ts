import type { ModelProvider, WorkerChoice } from '../types';
import { isOfficialDeepSeek } from '../deepseek';

export const WORKER_KEY = 'mc-memory-worker-v1';
export function readWorker(): WorkerChoice {
  try {
    const raw = localStorage.getItem(WORKER_KEY);
    if (raw === null) return { mode: 'follow' };
    const value = JSON.parse(raw);
    if (value?.mode === 'follow') return { mode: 'follow' };
    if (value?.mode === 'fixed' && typeof value.providerId === 'string' && value.providerId.trim() &&
        typeof value.model === 'string' && value.model.trim()) {
      return { mode: 'fixed', providerId: value.providerId, model: value.model };
    }
  } catch { /* 无法读取偏好不能当作用户同意跟随。 */ }
  return { mode: 'invalid' };
}

export function available(providers: ModelProvider[], id: string, model: string) {
  return providers.some(p => p.is_enabled && p.id === id && p.models.includes(model));
}

export function routeIssue(providers: ModelProvider[], id: string, model: string, worker: WorkerChoice, memoryOff: boolean) {
  if (!available(providers, id, model)) return '请选择可用的对话模型，消息尚未发送。';
  const active = providers.find(p => p.id === id);
  if (active && isOfficialDeepSeek(active.base_url) && !active.has_key) return '请先填写 DeepSeek API Key，消息尚未发送。';
  if (!memoryOff && worker.mode === 'invalid') return '无法读取记忆整理设置。请重新选择整理模型，或关闭本次对话的记忆。';
  return null;
}
