import { useState } from 'react';
import { mergeTones, type TonePreset } from '../../tones';
import { useChatStore } from '../../store/useChatStore';
import { useMemoryDialog } from './PersonaModal';

function ToneEditor({ editing, dismiss }: { editing?: TonePreset; dismiss: () => void }) {
  const { saveTone, resetBuiltinTone, deleteCustomTone } = useChatStore();
  const [name, setName] = useState(editing?.name ?? '');
  const [summary, setSummary] = useState(editing?.summary ?? '');
  const [prompt, setPrompt] = useState(editing?.prompt ?? '');
  const [error, setError] = useState('');
  const dialog = useMemoryDialog(dismiss);
  const isOriginal = editing?.id === 'original';

  const submit = (event: React.FormEvent) => {
    event.preventDefault();
    setError('');
    try {
      saveTone({ name, summary, prompt }, editing?.id ?? null);
      dismiss();
    } catch (err) {
      setError(err instanceof Error ? err.message : '语气未保存。');
    }
  };

  return (
    <dialog {...dialog} aria-labelledby="tone-editor-title" className="p-0" style={{ width: 'min(94vw, 34rem)', maxWidth: '34rem' }}>
      <form onSubmit={submit} className="space-y-4 p-5">
        <header className="flex items-center justify-between gap-4">
          <h2 id="tone-editor-title" className="font-semibold">
            {editing ? `编辑语气：${editing.name}` : '新建语气预设'}
          </h2>
          <button type="button" onClick={dismiss} aria-label="关闭语气弹窗" className="p-2 cursor-pointer">×</button>
        </header>

        <label className="block space-y-1 text-sm">语气名称
          <input
            value={name}
            onChange={event => setName(event.target.value)}
            required
            maxLength={40}
            placeholder="例如：活人口语 / 极简直给"
            className="block w-full rounded-lg border px-3 py-2"
            style={{ background: 'var(--mc-bg)', borderColor: 'var(--mc-border)' }}
          />
        </label>

        <label className="block space-y-1 text-sm">一句话说明（可选）
          <input
            value={summary}
            onChange={event => setSummary(event.target.value)}
            maxLength={80}
            placeholder="例如：像熟人发微信聊天，去掉 AI 模板腔"
            className="block w-full rounded-lg border px-3 py-2"
            style={{ background: 'var(--mc-bg)', borderColor: 'var(--mc-border)' }}
          />
        </label>

        <label className="block space-y-1 text-sm">
          <span>语气提示词{isOriginal ? '（留空即保持模型原味）' : ''}</span>
          <textarea
            value={prompt}
            onChange={event => setPrompt(event.target.value)}
            rows={6}
            required={!isOriginal}
            maxLength={1500}
            placeholder={isOriginal
              ? '留空即保持模型原生回复风格，也可填写你想要的轻度全局表达偏好…'
              : '写明说话节奏、禁用套话或输出质感，例如：禁止“不是…而是…”排比、少列编号清单、说完核心意思自然收尾…'}
            className="block w-full rounded-lg border px-3 py-2 leading-relaxed"
            style={{ background: 'var(--mc-bg)', borderColor: 'var(--mc-border)' }}
          />
        </label>

        {error && <p role="alert" className="text-sm">{error}</p>}

        <footer className="flex items-center justify-between gap-3 pt-1">
          <div>
            {editing?.isBuiltin && (
              <button
                type="button"
                onClick={() => { resetBuiltinTone(editing.id); dismiss(); }}
                className="rounded-lg border px-3 py-2 text-xs cursor-pointer"
                style={{ borderColor: 'var(--mc-border)', color: 'var(--mc-fg-muted)' }}
              >
                恢复默认
              </button>
            )}
            {editing && !editing.isBuiltin && (
              <button
                type="button"
                onClick={() => { deleteCustomTone(editing.id); dismiss(); }}
                className="rounded-lg border px-3 py-2 text-xs cursor-pointer"
                style={{ borderColor: 'var(--mc-border)', color: 'var(--mc-fg-muted)' }}
              >
                删除语气
              </button>
            )}
          </div>
          <div className="flex items-center gap-3">
            <button type="button" onClick={dismiss} className="p-2 cursor-pointer">取消</button>
            <button
              type="submit"
              disabled={!name.trim() || (!isOriginal && !prompt.trim())}
              className="rounded-lg px-3 py-2 text-sm disabled:opacity-45 cursor-pointer"
              style={{ background: 'var(--mc-primary)', color: 'var(--mc-primary-fg)' }}
            >
              {editing ? '保存语气' : '创建并启用'}
            </button>
          </div>
        </footer>
      </form>
    </dialog>
  );
}

export function ToneModal() {
  const { toneModalOpen, editingToneId, setToneModalOpen, toneOverrides, customTones } = useChatStore();
  if (!toneModalOpen) return null;
  const editing = editingToneId ? mergeTones(toneOverrides, customTones).find(tone => tone.id === editingToneId) : undefined;
  return <ToneEditor key={editing?.id ?? 'new'} editing={editing} dismiss={() => setToneModalOpen(false)} />;
}
