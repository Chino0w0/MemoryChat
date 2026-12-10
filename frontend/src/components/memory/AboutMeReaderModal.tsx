import { useRef, useState } from 'react';
import { useChatStore } from '../../store/useChatStore';
import { useMemoryDialog } from './PersonaModal';
import { AboutMeSections, downloadAboutMeMarkdown, formatAboutMeMarkdown } from './SpaceNotebookTab';

function AboutMeReader({ startEditing, dismiss }: { startEditing: boolean; dismiss: () => void }) {
  const { noteSections, noteRevision, saveAboutMeMarkdown, exportNotebook } = useChatStore();
  const [editing, setEditing] = useState(startEditing);
  const [draft, setDraft] = useState(() => formatAboutMeMarkdown(noteSections));
  const baseline = useRef(noteRevision);
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState('');
  const [feedback, setFeedback] = useState('');
  const dialog = useMemoryDialog(dismiss);

  const run = async (action: () => Promise<void>) => {
    if (busy) return;
    setBusy(true);
    setError('');
    setFeedback('');
    try { await action(); }
    catch (err) { setError(err instanceof Error ? err.message : '操作未完成。'); }
    finally { setBusy(false); }
  };

  const edit = () => {
    if (editing) return;
    baseline.current = noteRevision;
    setDraft(formatAboutMeMarkdown(noteSections));
    setError('');
    setFeedback('');
    setEditing(true);
  };

  const save = async () => {
    if (baseline.current !== useChatStore.getState().noteRevision) {
      throw new Error('编辑期间正本已更新。请先复制草稿，再切换到阅读排版重新打开编辑。');
    }
    await saveAboutMeMarkdown(draft);
    setEditing(false);
    setFeedback('已保存为最新正本。');
  };

  return (
    <dialog {...dialog} aria-labelledby="about-me-reader-title" className="p-0" style={{ width: 'min(94vw, 56rem)', maxHeight: '90dvh', maxWidth: 'none' }}>
      <div className="flex max-h-[90dvh] flex-col">
        <header className="flex shrink-0 flex-wrap items-center justify-between gap-2 border-b px-4 py-3" style={{ borderColor: 'var(--mc-border)' }}>
          <h2 id="about-me-reader-title" className="font-semibold">关于我.md · 大屏阅读器</h2>
          <button type="button" onClick={dismiss} aria-label="关闭关于我.md 阅读器" className="p-2">×</button>
        </header>
        <div role="group" aria-label="关于我.md 阅读模式" className="flex shrink-0 flex-wrap gap-3 px-4 py-2 text-sm">
          <button type="button" aria-pressed={!editing} disabled={busy} className={!editing ? 'font-semibold underline' : ''}
            onClick={() => { setEditing(false); setError(''); setFeedback(''); }}>阅读排版</button>
          <button type="button" aria-pressed={editing} disabled={busy} className={editing ? 'font-semibold underline' : ''} onClick={edit}>编辑 Markdown</button>
        </div>
        <div className="min-h-0 flex-1 overflow-y-auto px-4 py-2 sm:px-6">
          {editing ? <>
            <label htmlFor="about-me-markdown" className="mb-2 block text-xs" style={{ color: 'var(--mc-fg-muted)' }}>用「## 维度名」分隔维度；移除整节将在保存时归档该维度。</label>
            <textarea id="about-me-markdown" aria-label="关于我.md Markdown 正文" value={draft} onChange={event => setDraft(event.target.value)}
              disabled={busy} className="min-h-[45dvh] w-full rounded-xl border p-3 font-mono text-sm leading-relaxed"
              style={{ borderColor: 'var(--mc-border)', background: 'var(--mc-bg)' }} />
          </> : <AboutMeSections />}
        </div>
        <footer className="shrink-0 space-y-2 border-t px-4 py-3" style={{ borderColor: 'var(--mc-border)' }}>
          {error && <p role="alert" className="text-sm">{error}</p>}
          {feedback && <p role="status" className="text-sm">{feedback}</p>}
          <div className="flex flex-wrap gap-2 text-sm">
            <button type="button" disabled={busy} className="rounded-lg border px-3 py-2 disabled:opacity-45" style={{ borderColor: 'var(--mc-border)' }} onClick={() => void run(async () => {
              if (!navigator.clipboard?.writeText) throw new Error('当前环境无法访问剪贴板，可使用导出 .md。');
              await navigator.clipboard.writeText(editing ? draft : formatAboutMeMarkdown(noteSections));
              setFeedback('已复制 Markdown。');
            })}>复制 .md</button>
            <button type="button" disabled={busy} className="rounded-lg border px-3 py-2 disabled:opacity-45" style={{ borderColor: 'var(--mc-border)' }}
              onClick={() => void run(async () => downloadAboutMeMarkdown(editing ? draft : await exportNotebook()))}>导出 .md</button>
            {editing && <button type="button" disabled={busy} className="ml-auto rounded-lg px-3 py-2 disabled:opacity-45" style={{ background: 'var(--mc-primary)', color: 'var(--mc-primary-fg)' }}
              onClick={() => void run(save)}>{busy ? '处理中…' : '保存为最新正本'}</button>}
          </div>
        </footer>
      </div>
    </dialog>
  );
}

export function AboutMeReaderModal() {
  const { aboutMeReaderOpen, aboutMeReaderEditing, setAboutMeReaderOpen } = useChatStore();
  if (!aboutMeReaderOpen) return null;
  return <AboutMeReader key={String(aboutMeReaderEditing)} startEditing={aboutMeReaderEditing} dismiss={() => setAboutMeReaderOpen(false)} />;
}
