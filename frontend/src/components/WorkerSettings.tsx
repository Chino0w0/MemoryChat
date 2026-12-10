import { ChevronDown } from 'lucide-react';
import { useChatStore } from '../store/useChatStore';
import { available } from '../store/modelRouting';

export function WorkerSettings() {
  const { worker, providers, setWorker, notice } = useChatStore();
  const fixed = worker.mode === 'fixed';
  const missing = fixed && !available(providers, worker.providerId, worker.model);
  const value = fixed ? JSON.stringify([worker.providerId, worker.model]) : worker.mode;
  return <section className="px-4 py-4 space-y-2 text-xs" style={{ borderColor: 'var(--mc-border)' }}>
    <label htmlFor="worker-model" className="font-semibold text-sm block">记忆整理模型</label>
    <div className="relative">
      <select id="worker-model" className="mc-select w-full h-9 rounded-lg border pl-3 pr-8 outline-none cursor-pointer" style={{ borderColor: 'var(--mc-border)', background: 'var(--mc-bg)' }} value={value} onChange={e => {
        if (e.target.value === 'follow') setWorker({ mode: 'follow' });
        else { const [providerId, model] = JSON.parse(e.target.value) as [string, string]; setWorker({ mode: 'fixed', providerId, model }); }
      }}>
        <option value="follow">跟随当前对话模型</option>
        {worker.mode === 'invalid' && <option disabled value="invalid">偏好无法读取，请重新选择</option>}
        {missing && <option disabled value={value}>已失效 · {worker.providerId} / {worker.model}</option>}
        {providers.filter(p => p.is_enabled && p.models.length).map(p => <optgroup key={p.id} label={p.name}>{p.models.map(model => <option key={model} value={JSON.stringify([p.id, model])}>{p.name} / {model}</option>)}</optgroup>)}
      </select>
      <ChevronDown size={14} aria-hidden="true" className="pointer-events-none absolute right-2.5 top-1/2 -translate-y-1/2" style={{ color: 'var(--mc-fg-muted)' }} />
    </div>
    <p style={{ color: 'var(--mc-fg-muted)' }}>开启记忆时，所选服务商会收到用于整理记忆和摘要的聊天内容。此偏好立即生效，仅保存在此浏览器。</p>
    {notice.startsWith('浏览器不允许保存偏好') && <p role="alert">{notice}</p>}
    {missing && <p role="status">固定目标不可用：可继续聊天，本轮不整理，不改用其他服务商。</p>}
  </section>;
}
