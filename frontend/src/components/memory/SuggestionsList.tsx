import { useState } from 'react';
import { CheckCheck, X } from 'lucide-react';
import { useChatStore } from '../../store/useChatStore';
import type { NoteSuggestion } from '../../types';

const actionLabels: Record<NoteSuggestion['action'], string> = {
  add: '新增',
  replace: '替换',
  remove: '删除',
};

export function SuggestionsList({ suggestions }: { suggestions: NoteSuggestion[] }) {
  const { acceptSuggestion, rejectSuggestion } = useChatStore();
  const [busyId, setBusyId] = useState<string | null>(null);
  const [error, setError] = useState('');

  if (!suggestions.length) {
    return <p className="py-3 text-center text-[11px]" style={{ color: 'var(--mc-fg-muted)' }}>没有待审建议</p>;
  }

  const run = async (suggestion: NoteSuggestion, operation: () => Promise<void>) => {
    setBusyId(suggestion.id);
    setError('');
    try {
      await operation();
    } catch (err) {
      setError(err instanceof Error ? err.message : '操作未完成');
    } finally {
      setBusyId(null);
    }
  };

  return (
    <section className="space-y-2" aria-label="待审建议">
      <div className="flex items-center justify-between">
        <h3 className="text-xs font-semibold">待审建议</h3>
        <span className="text-[11px]" style={{ color: 'var(--mc-fg-muted)' }}>{suggestions.length} 条</span>
      </div>
      {error && <p role="alert" className="text-[11px]">{error}</p>}
      {suggestions.map(suggestion => (
        <div key={suggestion.id} className="p-2.5 rounded-lg border space-y-1.5" style={{ background: 'var(--mc-bg)', borderColor: 'var(--mc-border)' }}>
          <div className="flex items-center justify-between gap-2 text-[11px]">
            <strong>{actionLabels[suggestion.action]}{suggestion.heading ? ` · ${suggestion.heading}` : ''}</strong>
            <span style={{ color: 'var(--mc-fg-muted)' }}>待审</span>
          </div>
          <p className="leading-relaxed break-words">{suggestion.proposed_content || '删除该小节'}</p>
          {suggestion.source_quote && <p className="text-[11px] leading-relaxed break-words" style={{ color: 'var(--mc-fg-muted)' }}>原话：{suggestion.source_quote}</p>}
          <div className="flex items-center gap-1.5 pt-0.5">
            <button
              type="button"
              aria-label={`采纳建议 ${suggestion.proposed_content || suggestion.heading || suggestion.id}`}
              disabled={busyId === suggestion.id}
              onClick={() => void run(suggestion, () => acceptSuggestion(suggestion))}
              className="h-7 px-2 rounded-md inline-flex items-center gap-1 text-[11px] font-medium cursor-pointer disabled:opacity-50"
              style={{ background: 'var(--mc-primary)', color: 'var(--mc-primary-fg)' }}
            >
              <CheckCheck size={12} strokeWidth={1.75} aria-hidden="true" />
              采纳
            </button>
            <button
              type="button"
              aria-label={`拒绝建议 ${suggestion.proposed_content || suggestion.heading || suggestion.id}`}
              disabled={busyId === suggestion.id}
              onClick={() => void run(suggestion, () => rejectSuggestion(suggestion))}
              className="h-7 px-2 rounded-md inline-flex items-center gap-1 text-[11px] cursor-pointer disabled:opacity-50"
              style={{ color: 'var(--mc-fg-muted)' }}
            >
              <X size={12} strokeWidth={1.75} aria-hidden="true" />
              拒绝
            </button>
          </div>
        </div>
      ))}
    </section>
  );
}
