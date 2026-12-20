import { useEffect, useRef, useState } from 'react';
import { ABOUT_ME_SPACE_ID, resolveActivePersona } from '../../personas';
import { useChatStore } from '../../store/useChatStore';
import type { NoteSection } from '../../types';
import { MarkdownRenderer } from '../MarkdownRenderer';
import { SuggestionsList } from './SuggestionsList';

export function downloadAboutMeMarkdown(text: string) {
  if (typeof URL.createObjectURL !== 'function') return;
  const url = URL.createObjectURL(new Blob([text], { type: 'text/markdown;charset=utf-8' }));
  const anchor = document.createElement('a');
  anchor.href = url;
  anchor.download = '关于我.md';
  anchor.click();
  setTimeout(() => URL.revokeObjectURL(url), 0);
}

export function formatAboutMeMarkdown(sections: NoteSection[]): string {
  const body = sections.filter(note => note.status === 'active').map(note => `## ${note.heading}\n\n${note.content}`).join('\n\n');
  return body ? `# 关于我\n\n${body}\n` : '# 关于我\n';
}

export function AboutMeSections() {
  const { noteSections, presets, activePersonaId, builtinPersonaOverrides, excludedNoteIdsByPersona, highlightedNoteId,
    spaceLoading, toggleNoteVisibilityForPersona, undoNoteSection, setAboutMeReaderOpen, setPersonaModalOpen } = useChatStore();
  const persona = resolveActivePersona(presets, activePersonaId, ABOUT_ME_SPACE_ID, builtinPersonaOverrides);
  const hidden = new Set(excludedNoteIdsByPersona[persona.id] ?? []);
  const active = noteSections.filter(note => note.status === 'active');
  const highlight = useRef<HTMLElement | null>(null);
  const [busyId, setBusyId] = useState<string | null>(null);
  const [error, setError] = useState('');

  useEffect(() => {
    if (!highlightedNoteId || !highlight.current) return;
    highlight.current.focus({ preventScroll: true });
    highlight.current.scrollIntoView?.({ block: 'nearest' });
  }, [highlightedNoteId, noteSections]);

  const undo = async (note: NoteSection) => {
    setBusyId(note.id);
    setError('');
    try { await undoNoteSection(note); }
    catch (err) { setError(err instanceof Error ? err.message : '撤销失败。'); }
    finally { setBusyId(null); }
  };

  return <div className="space-y-3">
    <div className="rounded-lg border p-3 space-y-1" style={{ borderColor: 'var(--mc-border)', background: 'var(--mc-surface)' }}>
      <div className="flex items-center justify-between gap-2">
        <h3 className="text-sm font-semibold">{persona.name}的看法</h3>
        <button
          type="button"
          onClick={() => { setAboutMeReaderOpen(false); setPersonaModalOpen(true, persona.id); }}
          className="text-xs underline cursor-pointer shrink-0"
        >
          编辑此性格
        </button>
      </div>
      <p className="text-xs leading-relaxed break-words" style={{ color: 'var(--mc-fg-muted)' }}>{persona.viewpoint}</p>
    </div>
    {error && <p role="alert">{error}</p>}
    {!active.length && <p className="py-4 text-center" style={{ color: 'var(--mc-fg-muted)' }}>{spaceLoading ? '正在读取…' : '尚无维度，可以手动添加，也可以让 AI 从对话中学习。'}</p>}
    {active.map(note => {
      const highlighted = highlightedNoteId === note.id;
      const sourceQuote = note.origin === 'auto' ? note.source_quote?.trim() : '';
      return <article key={note.id} ref={highlighted ? highlight : undefined} tabIndex={highlighted ? -1 : undefined}
        className="space-y-2 rounded-xl border p-3 leading-relaxed break-words"
        style={{ background: 'var(--mc-bg)', borderColor: highlighted ? 'var(--mc-primary)' : 'var(--mc-border)' }}>
        <header className="flex items-start justify-between gap-2">
          <h2 className="min-w-0 text-sm font-semibold"><span aria-hidden="true" style={{ color: 'var(--mc-fg-muted)' }}>## </span>{note.heading}</h2>
          <button type="button" role="switch" aria-checked={!hidden.has(note.id)} aria-label={`切换性格读取 ${note.heading}`}
            title={hidden.has(note.id) ? '此性格不可读' : '此性格可读'} className="mc-switch shrink-0" onClick={() => toggleNoteVisibilityForPersona(persona.id, note.id)} />
        </header>
        <MarkdownRenderer content={note.content} />
        {sourceQuote && <p className="text-[11px] leading-relaxed break-words line-clamp-2" style={{ color: 'var(--mc-fg-muted)' }} title={sourceQuote}>原话：“{sourceQuote}”</p>}
        <div className="flex flex-wrap items-center gap-2 text-xs" style={{ color: 'var(--mc-fg-muted)' }}>
          {note.origin === 'auto' && <span>✦ 自动学习</span>}
          {note.previous_content && <button type="button" aria-label={`撤销正文 ${note.heading}`} disabled={busyId !== null}
            onClick={() => void undo(note)} className="underline disabled:opacity-45">撤销</button>}
        </div>
      </article>;
    })}
  </div>;
}

export function SpaceNotebookTab() {
  const { health, noteSuggestions, noteRevision, addNoteSection, exportNotebook, setAboutMeReaderOpen } = useChatStore();
  const [heading, setHeading] = useState('');
  const [draft, setDraft] = useState('');
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState('');

  if (health?.features?.spaces !== true) return null;

  const run = async (action: () => Promise<void>) => {
    setBusy(true);
    setError('');
    try { await action(); }
    catch (err) { setError(err instanceof Error ? err.message : '操作未完成。'); }
    finally { setBusy(false); }
  };

  return (
    <section className="space-y-3" aria-label="关于我.md 正本">
      <div className="flex flex-wrap items-center gap-2 text-[11px]" style={{ color: 'var(--mc-fg-muted)' }}>
        <span className="mr-auto font-mono">v{noteRevision}</span>
        <button type="button" onClick={() => setAboutMeReaderOpen(true, true)} className="underline cursor-pointer">编辑全文</button>
        <button type="button" disabled={busy} onClick={() => void run(async () => downloadAboutMeMarkdown(await exportNotebook()))} className="underline cursor-pointer disabled:opacity-45">导出 .md</button>
      </div>
      {error && <p role="alert">{error}</p>}
      <AboutMeSections />
      <form onSubmit={event => {
        event.preventDefault();
        if (busy || !heading.trim() || !draft.trim()) return;
        void run(async () => { await addNoteSection(draft, heading.trim()); setHeading(''); setDraft(''); });
      }} className="space-y-2">
        <input aria-label="新维度名称" placeholder="新维度名称" value={heading} onChange={event => setHeading(event.target.value)}
          className="w-full rounded-md border px-2 py-1.5" style={{ borderColor: 'var(--mc-border)', background: 'var(--mc-bg)' }} />
        <textarea aria-label="新维度正文" placeholder="写下一段想让 AI 了解的事…" value={draft} onChange={event => setDraft(event.target.value)} rows={2}
          className="w-full rounded-md border px-2 py-1.5" style={{ borderColor: 'var(--mc-border)', background: 'var(--mc-bg)' }} />
        <button type="submit" disabled={busy || !heading.trim() || !draft.trim()} className="rounded-md border px-2 py-1.5 disabled:opacity-45" style={{ borderColor: 'var(--mc-border)' }}>添加维度</button>
      </form>
      {noteSuggestions.length > 0 && <details className="mc-fold border-t pt-2" style={{ borderColor: 'var(--mc-border)' }}>
        <summary className="cursor-pointer text-[11px]" style={{ color: 'var(--mc-fg-muted)' }}>遗留待审建议 · {noteSuggestions.length}</summary>
        <SuggestionsList suggestions={noteSuggestions} />
      </details>}
    </section>
  );
}
