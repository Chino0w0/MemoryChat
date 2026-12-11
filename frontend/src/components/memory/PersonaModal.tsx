import { useEffect, useRef, useState } from 'react';
import { useChatStore } from '../../store/useChatStore';
import { ABOUT_ME_SPACE_ID, mergePersonas, PERSONA_INSPIRATIONS, type PersonaProfile } from '../../personas';

// Mounted only when open, so the browser restores focus on close and drafts are reset.
export function useMemoryDialog(dismiss: () => void) {
  const ref = useRef<HTMLDialogElement>(null);
  const returnFocus = useRef<HTMLElement | null>(null);
  const pointerOutside = useRef(false);
  useEffect(() => {
    const dialog = ref.current;
    if (!dialog) return;
    if (!dialog.open) {
      returnFocus.current = document.activeElement instanceof HTMLElement ? document.activeElement : null;
      if (typeof dialog.showModal === 'function') dialog.showModal();
      else dialog.setAttribute('open', '');
    }
    return () => {
      queueMicrotask(() => { if (!dialog.isConnected) returnFocus.current?.focus(); });
    };
  }, []);

  const outside = (event: React.PointerEvent<HTMLDialogElement>) => {
    const dialog = event.currentTarget;
    if ('closedBy' in HTMLDialogElement.prototype || event.target !== dialog) return false;
    const box = dialog.getBoundingClientRect();
    return event.clientX < box.left || event.clientX > box.right || event.clientY < box.top || event.clientY > box.bottom;
  };
  return {
    ref, closedby: 'any' as const,
    onCancel: (event: React.SyntheticEvent<HTMLDialogElement>) => { event.preventDefault(); dismiss(); },
    onClose: dismiss,
    onPointerDown: (event: React.PointerEvent<HTMLDialogElement>) => { pointerOutside.current = outside(event); },
    onPointerUp: (event: React.PointerEvent<HTMLDialogElement>) => {
      if (pointerOutside.current && outside(event)) dismiss();
      pointerOutside.current = false;
    },
  };
}

function PersonaEditor({ editing, dismiss }: { editing?: PersonaProfile; dismiss: () => void }) {
  const { noteSections, createPersona, updatePersona, resetBuiltinPersona, excludedNoteIdsByPersona } = useChatStore();
  const [name, setName] = useState(editing?.name ?? '');
  const [style, setStyle] = useState(editing?.style ?? '');
  const [excluded, setExcluded] = useState(() => new Set(editing ? excludedNoteIdsByPersona[editing.id] : []));
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState('');
  const dialog = useMemoryDialog(dismiss);

  const submit = async (event: React.FormEvent) => {
    event.preventDefault();
    if (busy || !name.trim() || !style.trim()) return;
    setBusy(true);
    setError('');
    try {
      const draft = { name, style, excludedNoteIds: [...excluded] };
      if (editing) await updatePersona(editing.id, draft);
      else await createPersona(draft);
      dismiss();
    } catch (err) {
      setError(err instanceof Error ? err.message : '性格未保存。');
    } finally { setBusy(false); }
  };

  return (
    <dialog {...dialog} aria-labelledby="persona-editor-title" className="p-0" style={{ width: 'min(94vw, 32rem)', maxWidth: '32rem' }}>
      <form onSubmit={event => void submit(event)} className="space-y-4 p-5">
        <header className="flex items-center justify-between gap-4">
          <h2 id="persona-editor-title" className="font-semibold">{editing ? '编辑性格' : '新建性格'}</h2>
          <button type="button" onClick={dismiss} aria-label="关闭性格弹窗" className="p-2">×</button>
        </header>
        <div className="flex flex-wrap gap-2" aria-label="性格灵感">
          {PERSONA_INSPIRATIONS.map(idea => <button key={idea.name} type="button" disabled={busy} className="rounded-full border px-3 py-1 text-xs" style={{ borderColor: 'var(--mc-border)' }}
            onClick={() => { setName(idea.name); setStyle(idea.style); }}>{idea.name}</button>)}
        </div>
        <label className="block space-y-1 text-sm">性格名称
          <input value={name} onChange={event => setName(event.target.value)} required maxLength={80} disabled={busy}
            className="block w-full rounded-lg border px-3 py-2" style={{ background: 'var(--mc-bg)', borderColor: 'var(--mc-border)' }} />
        </label>
        <label className="block space-y-1 text-sm">性格描述
          <textarea value={style} onChange={event => setStyle(event.target.value)} rows={4} required maxLength={1500} disabled={busy}
            className="block w-full rounded-lg border px-3 py-2" style={{ background: 'var(--mc-bg)', borderColor: 'var(--mc-border)' }} />
        </label>
        <fieldset className="space-y-2 text-sm" disabled={busy}>
          <legend className="mb-2 font-medium">允许读取的维度</legend>
          <div className="max-h-64 space-y-1.5 overflow-y-auto pr-1">
            {noteSections.filter(note => note.status === 'active').map(note => <label key={note.id} className="flex items-center gap-2 cursor-pointer">
              <input type="checkbox" checked={!excluded.has(note.id)} onChange={() => setExcluded(current => {
                const next = new Set(current);
                if (!next.delete(note.id)) next.add(note.id);
                return next;
              })} /> <span className="truncate">{note.heading}</span>
            </label>)}
          </div>
          {!noteSections.some(note => note.status === 'active') && <p style={{ color: 'var(--mc-fg-muted)' }}>暂无维度，可以之后在「关于我.md」设置。</p>}
        </fieldset>
        {error && <p role="alert" className="text-sm">{error}</p>}
        <footer className="flex items-center justify-between gap-3">
          <div>
            {editing?.isBuiltin && (
              <button
                type="button"
                disabled={busy}
                onClick={() => void (async () => {
                  setBusy(true);
                  setError('');
                  try {
                    await resetBuiltinPersona(editing.id);
                    dismiss();
                  } catch (err) {
                    setError(err instanceof Error ? err.message : '未能恢复默认性格。');
                  } finally {
                    setBusy(false);
                  }
                })()}
                className="rounded-lg border px-3 py-2 text-xs cursor-pointer disabled:opacity-45"
                style={{ borderColor: 'var(--mc-border)', color: 'var(--mc-fg-muted)' }}
              >
                恢复默认
              </button>
            )}
          </div>
          <div className="flex items-center gap-3">
            <button type="button" onClick={dismiss} className="p-2 cursor-pointer">取消</button>
            <button type="submit" disabled={busy || !name.trim() || !style.trim()} className="rounded-lg px-3 py-2 text-sm disabled:opacity-45 cursor-pointer" style={{ background: 'var(--mc-primary)', color: 'var(--mc-primary-fg)' }}>
              {busy ? '保存中…' : editing ? '保存性格' : '创建并切换'}
            </button>
          </div>
        </footer>
      </form>
    </dialog>
  );
}

export function PersonaModal() {
  const { personaModalOpen, editingPersonaId, setPersonaModalOpen, presets, builtinPersonaOverrides } = useChatStore();
  if (!personaModalOpen) return null;
  const editing = mergePersonas(presets, ABOUT_ME_SPACE_ID, builtinPersonaOverrides).find(persona => persona.id === editingPersonaId);
  return <PersonaEditor key={editing?.id ?? 'new'} editing={editing} dismiss={() => setPersonaModalOpen(false)} />;
}
