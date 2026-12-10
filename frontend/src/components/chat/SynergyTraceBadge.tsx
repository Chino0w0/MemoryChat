import type { ChatMessage } from '../../types';

const gateLabels: Record<string, string> = {
  skip: '闲聊',
  profile: '核心画像',
  episodic: '情景记忆',
};

const retrievalLabels: Record<string, string> = {
  hybrid: 'BGE+FTS5',
  keyword: 'FTS5',
  none: '未触发检索',
};

function ms(value: number | undefined): string {
  if (value === undefined || !Number.isFinite(value)) return '';
  return `${Math.round(value)} ms`;
}

export function SynergyTraceBadge({ message }: { message: ChatMessage }) {
  const trace = message.gate_trace;
  const mode = message.retrieval_mode;
  const retrievalLatency = ms(message.retrieval_latency_ms);
  const gateLatency = ms(trace?.latency_ms);
  if (!trace && !mode && !retrievalLatency) return null;

  return (
    <div className="flex flex-wrap items-center gap-1.5 text-[11px]" aria-label="协同处理轨迹">
      {trace && (
        <span
          className="inline-flex items-center gap-1 px-2 py-0.5 rounded-md border"
          style={{ background: 'var(--mc-bg)', borderColor: 'var(--mc-border)', color: 'var(--mc-fg-muted)' }}
          title={trace.triggered_clause || undefined}
        >
          <strong style={{ color: 'var(--mc-fg)' }}>MemoryGate</strong>
          <span>{gateLabels[trace.label] || trace.label}</span>
          {typeof trace.confidence === 'number' && Number.isFinite(trace.confidence) && <span>{Math.round(trace.confidence * 100)}%</span>}
          {gateLatency && <span>{gateLatency}</span>}
        </span>
      )}
      {trace?.skipped_llm_call === true && (
        <span className="px-2 py-0.5 rounded-md border" style={{ background: 'var(--mc-surface)', borderColor: 'var(--mc-border)' }}>
          门控拦截闲聊 · 省去大模型整理
        </span>
      )}
      {(mode || retrievalLatency) && (
        <span className="inline-flex items-center gap-1 px-2 py-0.5 rounded-md border" style={{ background: 'var(--mc-bg)', borderColor: 'var(--mc-border)', color: 'var(--mc-fg-muted)' }}>
          <strong style={{ color: 'var(--mc-fg)' }}>{retrievalLabels[mode || 'none'] || mode}</strong>
          <span>{mode === 'hybrid' ? '混合检索' : mode === 'keyword' ? '词面检索' : '本轮检索'}</span>
          {retrievalLatency && <span>{retrievalLatency}</span>}
        </span>
      )}
    </div>
  );
}
