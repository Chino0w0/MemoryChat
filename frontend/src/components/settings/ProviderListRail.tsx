import { useEffect, useRef, useState } from 'react';
import { Plus, Trash2 } from 'lucide-react';
import { useChatStore } from '../../store/useChatStore';
import type { ModelProvider } from '../../types';

interface Props {
  providers: ModelProvider[];
  activeId: string;
  selectedProviderId?: string;
  open: boolean;
  onSelect: (provider?: ModelProvider) => void;
}

export function ProviderListRail({ providers, activeId, selectedProviderId, open, onSelect }: Props) {
  const deleteProvider = useChatStore(s => s.deleteProvider);
  const [error, setError] = useState('');
  const [deleting, setDeleting] = useState(false);
  const attempt = useRef(0);

  useEffect(() => {
    if (!open) {
      ++attempt.current;
      setError('');
      setDeleting(false);
    }
  }, [open]);

  const remove = async (id: string) => {
    const request = ++attempt.current;
    setError('');
    setDeleting(true);
    try {
      await deleteProvider(id);
    } catch (err) {
      if (request === attempt.current) setError('移除失败：' + (err instanceof Error ? err.message : '未知错误'));
    } finally {
      if (request === attempt.current) setDeleting(false);
    }
  };

  return (
    <section
      aria-label="模型服务商"
      className="mc-provider-rail w-[204px] shrink-0 border-r p-3 flex flex-col justify-between"
      style={{ background: 'var(--mc-sidebar)', borderColor: 'var(--mc-border)' }}
    >
      <div className="min-h-0 flex-1 flex flex-col">
        <h2 className="text-xs font-semibold px-2 pb-2 m-0 shrink-0" style={{ color: 'var(--mc-fg-muted)' }}>
          已接入服务商
        </h2>
        {providers.length === 0 ? (
          <div className="px-2 py-6 text-xs" style={{ color: 'var(--mc-fg-muted)' }}>
            尚未添加服务商
          </div>
        ) : (
          <div className="space-y-1 text-[13px] overflow-y-auto">
            {providers.map(p => {
              const isSelected = p.id === selectedProviderId;
              const subtitle = !p.is_enabled
                ? '已停用'
                : isSelected
                  ? `当前使用 · ${p.models.length} 模型`
                  : `${p.models.length} 个模型${p.has_key ? ' · 含密钥' : ''}`;
              return (
                <div
                  key={p.id}
                  className="group flex items-center justify-between gap-1 px-2.5 py-2 rounded-lg"
                  style={{ background: p.id === activeId ? 'var(--mc-surface)' : 'transparent' }}
                >
                  <button
                    type="button"
                    className="min-w-0 text-left flex-1 cursor-pointer"
                    aria-pressed={p.id === activeId}
                    onClick={() => onSelect(p)}
                  >
                    <span className="flex items-center gap-1.5">
                      <span
                        className="w-1.5 h-1.5 rounded-full shrink-0"
                        style={{ background: p.is_enabled ? '#22c55e' : 'var(--mc-border)' }}
                        aria-hidden="true"
                      />
                      <span className="truncate font-medium text-xs">{p.name}</span>
                    </span>
                    <span className="block pl-3 text-[11px] truncate" style={{ color: 'var(--mc-fg-muted)' }}>
                      {subtitle}
                    </span>
                  </button>
                  <button
                    type="button"
                    aria-label={`移除服务商 ${p.name}`}
                    onClick={() => void remove(p.id)}
                    disabled={deleting}
                    className="opacity-60 group-hover:opacity-100 focus:opacity-100 cursor-pointer shrink-0 p-1"
                    style={{ color: 'var(--mc-fg-muted)' }}
                  >
                    <Trash2 size={13} strokeWidth={1.75} aria-hidden="true" />
                  </button>
                </div>
              );
            })}
          </div>
        )}
      </div>

      {error && <p role="alert" className="text-xs break-words">{error}</p>}
      <button
        type="button"
        onClick={() => onSelect()}
        className="w-full h-8 mt-2 rounded-lg border text-xs font-medium flex items-center justify-center gap-1.5 cursor-pointer shrink-0"
        style={{ background: 'var(--mc-bg)', borderColor: 'var(--mc-border)' }}
      >
        <Plus size={13} strokeWidth={1.75} aria-hidden="true" />
        添加模型
      </button>
    </section>
  );
}
