import { useEffect, useState } from 'react';
import { RefreshCw, RotateCcw, Search, Trash2, WandSparkles } from 'lucide-react';
import { useChatStore } from '../../store/useChatStore';

const EPISODE_STATUS_LABELS: Record<string, string> = {
  verbatim: '原话摘录',
  compressed: '已压缩',
  pending: '待整理',
  working: '整理中',
  failed: '整理失败',
};

export function EpisodesTab() {
  const {
    health, episodes, episodeQuery, spaceLoading,
    refreshEpisodes, organizeEpisodes, retryEpisode, retractEpisode,
  } = useChatStore();
  const [query, setQuery] = useState(episodeQuery);
  const [busyId, setBusyId] = useState<string | null>(null);
  const [expandedIds, setExpandedIds] = useState<Record<string, boolean>>({});
  const [error, setError] = useState('');
  const enabled = health?.features?.spaces === true;

  useEffect(() => { setQuery(episodeQuery); }, [episodeQuery]);

  const toggleExpand = (id: string) => setExpandedIds(prev => ({ ...prev, [id]: !prev[id] }));

  const run = async (id: string, operation: () => Promise<void>) => {
    setBusyId(id);
    setError('');
    try { await operation(); }
    catch (err) { setError(err instanceof Error ? err.message : '操作未完成'); }
    finally { setBusyId(null); }
  };

  return (
    <div className="space-y-3">
      <div className="flex items-center justify-between gap-2">
        <div>
          <h2 className="text-xs font-semibold">经历档案</h2>
          <p className="text-[11px]" style={{ color: 'var(--mc-fg-muted)' }}>{spaceLoading ? '正在读取…' : `${episodes.length} 段经历`}</p>
        </div>
        <button
          type="button"
          disabled={!enabled}
          onClick={() => void run('organize', organizeEpisodes)}
          className="h-7 px-2 rounded-md border inline-flex items-center gap-1 text-[11px] cursor-pointer disabled:opacity-45"
          style={{ borderColor: 'var(--mc-border)', color: 'var(--mc-fg-muted)' }}
        >
          <WandSparkles size={12} strokeWidth={1.75} aria-hidden="true" />
          整理一下
        </button>
      </div>

      <form onSubmit={(event) => { event.preventDefault(); void run('search', () => refreshEpisodes(query)); }} className="flex items-center gap-1.5">
        <div className="flex-1 min-w-0 flex items-center gap-2 px-2.5 h-8 rounded-lg border text-xs" style={{ background: 'var(--mc-bg)', borderColor: 'var(--mc-border)' }}>
          <Search size={13} strokeWidth={1.75} style={{ color: 'var(--mc-fg-muted)' }} aria-hidden="true" />
          <input
            value={query}
            disabled={!enabled}
            onChange={(event) => setQuery(event.target.value)}
            placeholder="搜索经历档案..."
            aria-label="搜索经历档案"
            className="w-full bg-transparent outline-none text-xs disabled:opacity-45"
          />
        </div>
        <button type="submit" disabled={!enabled || busyId === 'search'} className="h-8 px-2.5 rounded-lg text-xs font-medium cursor-pointer disabled:opacity-45" style={{ background: 'var(--mc-primary)', color: 'var(--mc-primary-fg)' }}>
          搜索
        </button>
      </form>

      {!enabled && <p className="text-[11px]" style={{ color: 'var(--mc-fg-muted)' }}>当前后端未启用经历档案。</p>}
      {error && <p role="alert" className="text-[11px]">{error}</p>}

      <div className="space-y-2">
        {enabled && episodes.length === 0 ? (
          <p className="py-5 text-center text-[11px]" style={{ color: 'var(--mc-fg-muted)' }}>{episodeQuery ? '未找到匹配经历' : '暂无经历档案'}</p>
        ) : episodes.map(episode => {
          const isLong = episode.content.length > 130;
          const expanded = Boolean(expandedIds[episode.id]);
          return (
          <div key={episode.id} className="p-2.5 rounded-lg border space-y-1.5" style={{ background: 'var(--mc-bg)', borderColor: 'var(--mc-border)' }}>
            <div className="flex items-start justify-between gap-2">
              <strong className="text-xs leading-snug break-words">{episode.title || '未命名经历'}</strong>
              <span className="text-[10px] shrink-0 px-1.5 py-0.5 rounded border whitespace-nowrap" style={{ borderColor: 'var(--mc-border)', color: 'var(--mc-fg-muted)' }}>
                {EPISODE_STATUS_LABELS[episode.status] ?? episode.status}
              </span>
            </div>
            <p className={`text-[11px] leading-relaxed break-words ${isLong && !expanded ? 'line-clamp-3' : ''}`} style={{ color: 'var(--mc-fg-muted)' }}>{episode.content}</p>
            {episode.error_message && <p className="text-[11px]" role="status">整理失败：{episode.error_message}</p>}
            <div className="flex items-center gap-1.5 pt-0.5">
              {isLong && (
                <button
                  type="button"
                  onClick={() => toggleExpand(episode.id)}
                  className="h-7 px-1.5 rounded-md text-[11px] underline cursor-pointer"
                  style={{ color: 'var(--mc-fg-muted)' }}
                >
                  {expanded ? '收起' : '展开全文'}
                </button>
              )}
              {episode.status === 'failed' && (
                <button
                  type="button"
                  aria-label={`重试经历 ${episode.title}`}
                  disabled={busyId === episode.id}
                  onClick={() => void run(episode.id, () => retryEpisode(episode))}
                  className="h-7 px-2 rounded-md inline-flex items-center gap-1 text-[11px] cursor-pointer disabled:opacity-45"
                  style={{ color: 'var(--mc-fg)' }}
                >
                  <RotateCcw size={12} strokeWidth={1.75} aria-hidden="true" />
                  重试
                </button>
              )}
              {episode.status === 'working' && <ResponsiveWorkingIcon />}
              <button
                type="button"
                aria-label={`撤回经历 ${episode.title}`}
                disabled={busyId === episode.id}
                onClick={() => void run(episode.id, () => retractEpisode(episode))}
                className="h-7 px-2 rounded-md inline-flex items-center gap-1 text-[11px] cursor-pointer disabled:opacity-45"
                style={{ color: 'var(--mc-fg-muted)' }}
              >
                <Trash2 size={12} strokeWidth={1.75} aria-hidden="true" />
                撤回
              </button>
            </div>
          </div>
          );
        })}
      </div>
    </div>
  );
}

function ResponsiveWorkingIcon() {
  return <span className="inline-flex items-center gap-1 text-[11px]" style={{ color: 'var(--mc-fg-muted)' }}>
    <RefreshCw size={11} strokeWidth={1.75} aria-hidden="true" />
    整理中
  </span>;
}
