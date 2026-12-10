import type { ContextReference, SourceKind } from '../types';

const labels: Record<SourceKind, string> = {
  profile: '核心画像',
  pinned: '置顶卡片',
  recall: '召回卡片',
  note_section: '空间笔记',
  episode: '历史经历',
  document_chunk: '项目资料',
  current_summary: '本会话摘要',
  history_summary: '历史会话摘要',
};

function sourceLabel(reference: ContextReference): string {
  if (reference.source_kind === 'note_section') return reference.is_pinned ? '置顶笔记' : '空间笔记';
  return reference.source_kind ? labels[reference.source_kind] : '历史引用（来源未标注）';
}

function sourceDetail(reference: ContextReference): string {
  if (reference.source_kind === 'note_section') return reference.heading || reference.title || '';
  if (reference.source_kind === 'episode') return reference.title || '';
  if (reference.source_kind === 'document_chunk') {
    return [reference.filename, reference.heading_path].filter(Boolean).join(' § ');
  }
  return reference.conversation_title || (reference.conversation_id ? '会话 ' + reference.conversation_id
    : reference.recall_origin === 'manual' ? '手动添加或确认' : '');
}

export function ContextSources({ items }: { items: ContextReference[] }) {
  if (!items?.length) return null;
  return <details className="text-xs" style={{ color: 'var(--mc-fg-muted)' }}>
    <summary className="w-fit cursor-pointer px-2 py-1 rounded-md border" style={{ borderColor: 'var(--mc-border)' }}>引用来源 · {items.length} 条</summary>
    <p className="mt-2">这些资料已提供给模型，不代表回复逐条采用了它们。</p>
    <ul className="mt-2 pl-3 border-l-2 space-y-2" style={{ borderColor: 'var(--mc-border)' }}>
      {items.map((r, i) => {
        const kind = r.source_kind;
        const label = sourceLabel(r);
        const detail = sourceDetail(r);
        return <li key={[kind, r.id, i].join(':')} className="leading-relaxed break-words">
          <div className="flex items-baseline gap-2 flex-wrap">
            {r.source_label && <span className="font-mono">[{r.source_label}]</span>}
            <strong>{label}</strong>
            {(r.source_kind === 'current_summary' || r.source_kind === 'history_summary') && <span className="sr-only">会话摘要</span>}
            {detail && <span>{detail}</span>}
            {kind && labels[kind] && typeof r.score === 'number' && Number.isFinite(r.score) &&
              <span className="font-mono" title="检索相关度，不代表正确概率" aria-label={`检索相关度 ${Math.round(r.score * 100)}%，不代表正确概率`}>{Math.round(r.score * 100)}%</span>}
          </div>
          <p>{r.content}</p>
        </li>;
      })}
    </ul>
  </details>;
}

