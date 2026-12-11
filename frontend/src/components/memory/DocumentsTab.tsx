import { useRef, useState } from 'react';
import { FileText, Trash2, Upload } from 'lucide-react';
import { useChatStore } from '../../store/useChatStore';

const MAX_DOC_BYTES = 2 * 1024 * 1024;

export function DocumentsTab() {
  const { health, documents, spaceLoading, importDocument, toggleDocument, removeDocument } = useChatStore();
  const inputRef = useRef<HTMLInputElement | null>(null);
  const [busyId, setBusyId] = useState<string | null>(null);
  const [error, setError] = useState('');
  const enabled = health?.features?.spaces === true;

  const run = async (id: string, operation: () => Promise<void>) => {
    setBusyId(id);
    setError('');
    try { await operation(); }
    catch (err) { setError(err instanceof Error ? err.message : '操作未完成'); }
    finally { setBusyId(null); }
  };

  const importFile = async (file: File) => {
    const extension = file.name.split('.').pop()?.toLowerCase();
    if (extension !== 'md' && extension !== 'txt') {
      setError('仅支持 .md 和 .txt 文件。');
      return;
    }
    if (file.size > MAX_DOC_BYTES) {
      setError('文件超过 2 MB 上限，请拆分后再导入。');
      return;
    }
    const content = await file.text();
    await importDocument(file.name, content);
  };

  return (
    <div className="space-y-3">
      <div className="flex items-center justify-between gap-2">
        <div>
          <h2 className="text-xs font-semibold">空间资料</h2>
          <p className="text-[11px]" style={{ color: 'var(--mc-fg-muted)' }}>{spaceLoading ? '正在读取…' : `${documents.length} 个文件`}</p>
        </div>
        <input
          ref={inputRef}
          type="file"
          accept=".md,.txt,text/markdown,text/plain"
          className="hidden"
          onChange={(event) => {
            const file = event.target.files?.[0];
            event.target.value = '';
            if (file) void run('import', () => importFile(file));
          }}
        />
        <button
          type="button"
          disabled={!enabled}
          onClick={() => inputRef.current?.click()}
          className="h-7 px-2 rounded-md border inline-flex items-center gap-1 text-[11px] cursor-pointer disabled:opacity-45"
          style={{ borderColor: 'var(--mc-border)', color: 'var(--mc-fg-muted)' }}
        >
          <Upload size={12} strokeWidth={1.75} aria-hidden="true" />
          导入 .md / .txt
        </button>
      </div>

      {!enabled && <p className="text-[11px]" style={{ color: 'var(--mc-fg-muted)' }}>当前后端未启用空间资料。</p>}
      {error && <p role="alert" className="text-[11px]">{error}</p>}

      <div className="space-y-2">
        {enabled && documents.length === 0 ? (
          <p className="py-5 text-center text-[11px]" style={{ color: 'var(--mc-fg-muted)' }}>暂无空间资料</p>
        ) : documents.map(document => (
          <div key={document.id} className="p-2.5 rounded-lg border space-y-1.5" style={{ background: 'var(--mc-bg)', borderColor: 'var(--mc-border)' }}>
            <div className="flex items-start gap-2">
              <FileText size={14} strokeWidth={1.75} className="shrink-0 mt-0.5" aria-hidden="true" style={{ color: 'var(--mc-fg-muted)' }} />
              <div className="min-w-0 flex-1">
                <p className="text-xs font-medium break-all">{document.filename}</p>
                <p className="text-[11px]" style={{ color: 'var(--mc-fg-muted)' }}>{document.file_format || 'txt'} · {document.chunk_count} 个分块</p>
              </div>
            </div>
            <div className="flex items-center gap-1.5">
              <button
                type="button"
                role="switch"
                aria-checked={document.is_enabled}
                aria-label={`${document.is_enabled ? '停用' : '启用'}资料 ${document.filename}`}
                disabled={busyId === document.id}
                onClick={() => void run(document.id, () => toggleDocument(document))}
                className="mc-switch"
              />
              <span className="text-[11px]" style={{ color: 'var(--mc-fg-muted)' }}>{document.is_enabled ? '参与检索' : '已停用'}</span>
              <button
                type="button"
                aria-label={`删除资料 ${document.filename}`}
                disabled={busyId === document.id}
                onClick={() => void run(document.id, () => removeDocument(document))}
                className="ml-auto h-7 px-2 rounded-md inline-flex items-center gap-1 text-[11px] cursor-pointer disabled:opacity-45"
                style={{ color: 'var(--mc-fg-muted)' }}
              >
                <Trash2 size={12} strokeWidth={1.75} aria-hidden="true" />
                删除
              </button>
            </div>
          </div>
        ))}
      </div>
    </div>
  );
}
