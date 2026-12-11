import { useState } from 'react';
import { Check, Pencil, Pin, Search, Trash2, X } from 'lucide-react';
import { useChatStore } from '../store/useChatStore';
import type { MemoryItem } from '../types';
import type { DrawerTab } from '../store/slices/spaceSlice';
import { SpaceNotebookTab } from './memory/SpaceNotebookTab';
import { EpisodesTab } from './memory/EpisodesTab';
import { DocumentsTab } from './memory/DocumentsTab';

export function MemoryDrawer() {
  const [searchQuery, setSearchQuery] = useState('');
  const [draft, setDraft] = useState('');
  const [editingId, setEditingId] = useState<string | null>(null);
  const [editingText, setEditingText] = useState('');
  const [panelError, setPanelError] = useState('');

  const {
    drawerOpen, drawerTab, health, memories, summaries, topK, threshold,
    setDrawerOpen, setDrawerTab, setAboutMeReaderOpen, setTopK, setThreshold, addMemory, updateMemoryContent,
    toggleMemoryEnable, toggleMemoryPin, archiveMemory,
  } = useChatStore();

  if (!drawerOpen) return null;

  const run = (operation: Promise<void>) => {
    void operation.catch(err => setPanelError(err instanceof Error ? err.message : '操作未完成'));
  };
  const query = searchQuery.trim().toLowerCase();
  const filteredMemories = memories.filter(memory => !query
    || memory.content.toLowerCase().includes(query)
    || memory.category.toLowerCase().includes(query));
  const filteredSummaries = summaries.filter(summary => !query
    || summary.summary_text.toLowerCase().includes(query)
    || summary.key_topics?.some(topic => topic.toLowerCase().includes(query)));

  const submitAdd = async (event: React.FormEvent) => {
    event.preventDefault();
    if (!draft.trim()) return;
    await addMemory('profile', draft.trim());
    setDraft('');
  };

  const startInlineEdit = (memory: MemoryItem) => {
    setEditingId(memory.id);
    setEditingText(memory.content);
  };

  const commitInlineEdit = async (memoryId: string) => {
    const trimmed = editingText.trim();
    setEditingId(null);
    if (!trimmed) return;
    await updateMemoryContent(memoryId, trimmed);
  };

  const spacesEnabled = health?.features?.spaces === true;
  const tabs: { id: DrawerTab; label: string }[] = [
    { id: 'notebook', label: '关于我.md' },
    { id: 'episodes', label: '过往片段' },
    { id: 'documents', label: '参考资料' },
  ];

  return (
    <aside
      aria-label="记忆与上下文面板"
      className="z-20 flex w-[min(100vw,24rem)] shrink-0 flex-col border-l max-md:absolute max-md:inset-y-0 max-md:right-0"
      style={{ background: 'var(--mc-sidebar)', borderColor: 'var(--mc-border)' }}
    >
      <div className="h-[52px] px-4 flex items-center justify-between border-b shrink-0" style={{ borderColor: 'var(--mc-border)' }}>
        <h2 className="mr-auto text-sm font-semibold">{spacesEnabled ? '关于我.md' : '记忆与上下文'}</h2>
        {spacesEnabled && <button type="button" aria-label="全屏看关于我.md" onClick={() => setAboutMeReaderOpen(true)} className="mr-2 px-2 py-1 text-xs underline">全屏看</button>}
        <button type="button" onClick={() => setDrawerOpen(false)} aria-label="关闭记忆面板" className="w-7 h-7 rounded-lg flex items-center justify-center cursor-pointer" style={{ color: 'var(--mc-fg-muted)' }}>
          <X size={16} strokeWidth={1.75} aria-hidden="true" />
        </button>
      </div>

      {spacesEnabled && <div className="px-3 pt-3 shrink-0">
        <div className="grid grid-cols-3 p-0.5 rounded-lg border text-xs" style={{ background: 'var(--mc-bg)', borderColor: 'var(--mc-border)' }}>
          {tabs.map(item => {
            const active = drawerTab === item.id;
            return (
              <button
                key={item.id}
                type="button"
                aria-pressed={active}
                onClick={() => { setDrawerTab(item.id); setEditingId(null); }}
                className="py-1.5 rounded-md font-medium cursor-pointer transition-colors inline-flex items-center justify-center gap-1"
                style={{ background: active ? 'var(--mc-surface)' : 'transparent', color: active ? 'var(--mc-fg)' : 'var(--mc-fg-muted)' }}
              >
                {item.label}
              </button>
            );
          })}
        </div>
      </div>}

      {panelError && <p role="alert" className="px-3 pt-2 text-xs">{panelError}</p>}

      <div className="flex-1 min-h-0 overflow-y-auto p-3 text-xs space-y-4">
        {spacesEnabled && drawerTab === 'notebook' && <SpaceNotebookTab />}
        {spacesEnabled && drawerTab === 'episodes' && <EpisodesTab />}
        {spacesEnabled && drawerTab === 'documents' && <DocumentsTab />}

        {(!spacesEnabled || drawerTab === 'notebook') && <details open={!spacesEnabled} className="border-t pt-3" style={{ borderColor: 'var(--mc-border)' }}>
          <summary className="cursor-pointer text-xs font-semibold select-none">旧记忆卡与摘要</summary>

          <div className="pt-2.5 space-y-2.5">
            <div className="flex items-center gap-2 px-2.5 h-8 rounded-lg border text-xs" style={{ background: 'var(--mc-bg)', borderColor: 'var(--mc-border)' }}>
              <Search size={13} strokeWidth={1.75} style={{ color: 'var(--mc-fg-muted)' }} aria-hidden="true" />
              <input value={searchQuery} onChange={(event) => setSearchQuery(event.target.value)} placeholder="搜索记忆或摘要..." aria-label="搜索记忆" className="w-full bg-transparent outline-none text-xs" />
              {searchQuery && <button type="button" onClick={() => setSearchQuery('')} aria-label="清空记忆搜索" className="cursor-pointer hover:opacity-80" style={{ color: 'var(--mc-fg-muted)' }}><X size={12} strokeWidth={1.75} aria-hidden="true" /></button>}
            </div>

            <form onSubmit={(event) => { setPanelError(''); run(submitAdd(event)); }} className="flex items-center gap-1.5">
              <input value={draft} onChange={(event) => setDraft(event.target.value)} placeholder="添加一条记忆条目..." aria-label="手动添加记忆" className="flex-1 h-8 px-2.5 rounded-lg border text-xs outline-none" style={{ background: 'var(--mc-bg)', borderColor: 'var(--mc-border)' }} />
              <button type="submit" disabled={!draft.trim()} className="h-8 px-2.5 rounded-lg text-xs font-medium shrink-0 cursor-pointer disabled:opacity-45" style={{ background: 'var(--mc-primary)', color: 'var(--mc-primary-fg)' }}>添加</button>
            </form>

            {filteredMemories.length === 0 ? (
              <p className="py-5 text-center text-[11px]" style={{ color: 'var(--mc-fg-muted)' }}>{query ? '未找到匹配记录' : '暂无记录'}</p>
            ) : filteredMemories.map(memory => {
              const unreviewed = memory.recall_origin === 'unreviewed';
              const isEditing = editingId === memory.id;
              return (
                <div key={memory.id} className="group p-2.5 rounded-lg border flex items-start justify-between gap-2 transition-opacity" style={{ background: 'var(--mc-bg)', borderColor: 'var(--mc-border)', opacity: memory.is_enabled || unreviewed ? 1 : 0.7 }}>
                  {isEditing ? (
                    <div className="flex items-center gap-1 flex-1 min-w-0">
                      <input
                        aria-label="编辑记忆内容"
                        value={editingText}
                        autoFocus
                        onChange={(event) => setEditingText(event.target.value)}
                        onKeyDown={(event) => {
                          if (event.key === 'Enter') { event.preventDefault(); run(commitInlineEdit(memory.id)); }
                          else if (event.key === 'Escape') setEditingId(null);
                        }}
                        className="flex-1 min-w-0 h-7 px-2 rounded-md border text-xs outline-none"
                        style={{ background: 'var(--mc-surface)', borderColor: 'var(--mc-border)' }}
                      />
                      <button type="button" aria-label="保存记忆修改" onClick={() => { setPanelError(''); run(commitInlineEdit(memory.id)); }} className="w-6 h-6 rounded flex items-center justify-center cursor-pointer" style={{ color: 'var(--mc-fg)' }}><Check size={13} strokeWidth={1.75} aria-hidden="true" /></button>
                      <button type="button" aria-label="取消记忆修改" onClick={() => setEditingId(null)} className="w-6 h-6 rounded flex items-center justify-center cursor-pointer" style={{ color: 'var(--mc-fg-muted)' }}><X size={13} strokeWidth={1.75} aria-hidden="true" /></button>
                    </div>
                  ) : (
                    <>
                      <span
                        role="button"
                        tabIndex={0}
                        title="点击编辑记忆内容"
                        onClick={() => startInlineEdit(memory)}
                        onKeyDown={(event) => {
                          if (event.key === 'Enter' || event.key === ' ') { event.preventDefault(); startInlineEdit(memory); }
                        }}
                        className="leading-relaxed break-words flex-1 cursor-text rounded px-0.5 hover:opacity-85"
                      >
                        {memory.content}
                        {unreviewed && <small className="block text-[11px]" style={{ color: 'var(--mc-fg-muted)' }}>以前的记录，尚未允许引用</small>}
                      </span>
                      <div className="flex items-center gap-1 shrink-0 pt-0.5">
                        <button type="button" onClick={() => startInlineEdit(memory)} aria-label={`编辑记忆 ${memory.content}`} title="编辑记忆" className="opacity-0 group-hover:opacity-100 focus:opacity-100 w-6 h-6 rounded flex items-center justify-center cursor-pointer transition-opacity" style={{ color: 'var(--mc-fg-muted)' }}><Pencil size={12} strokeWidth={1.75} aria-hidden="true" /></button>
                        <button type="button" onClick={() => { setPanelError(''); run(toggleMemoryPin(memory)); }} aria-label={`置顶记忆 ${memory.content}`} aria-pressed={memory.is_pinned} title={memory.is_pinned ? '取消置顶' : '置顶记忆'} className="w-6 h-6 rounded flex items-center justify-center cursor-pointer" style={{ color: memory.is_pinned ? 'var(--mc-fg)' : 'var(--mc-fg-muted)' }}><Pin size={13} strokeWidth={1.75} aria-hidden="true" /></button>
                        <button type="button" role="switch" aria-checked={!unreviewed && memory.is_enabled} aria-label={`${unreviewed ? '允许引用' : '切换记忆启用'} ${memory.content}`} onClick={() => { setPanelError(''); run(toggleMemoryEnable(memory)); }} title={unreviewed ? '允许这条以前的记录参与引用' : '切换允许引用'} className="mc-switch" />
                        <button type="button" onClick={() => { setPanelError(''); run(archiveMemory(memory.id)); }} aria-label={`删除记忆 ${memory.content}`} title="删除记忆" className="w-6 h-6 rounded flex items-center justify-center cursor-pointer" style={{ color: 'var(--mc-fg-muted)' }}><Trash2 size={13} strokeWidth={1.75} aria-hidden="true" /></button>
                      </div>
                    </>
                  )}
                </div>
              );
            })}

            <details className="border-t pt-2" style={{ borderColor: 'var(--mc-border)' }}>
              <summary className="cursor-pointer text-[11px] select-none" style={{ color: 'var(--mc-fg-muted)' }}>会话摘要 · {filteredSummaries.length}</summary>
              <div className="space-y-2 pt-2">
                {filteredSummaries.length === 0 ? <p className="py-2 text-center text-[11px]" style={{ color: 'var(--mc-fg-muted)' }}>{query ? '未找到匹配摘要' : '长对话满阈值后自动生成阶段摘要'}</p>
                  : filteredSummaries.map(summary => (
                    <div key={summary.id} className="p-2.5 rounded-lg border space-y-1.5 leading-relaxed" style={{ background: 'var(--mc-bg)', borderColor: 'var(--mc-border)' }}>
                      <div>{summary.summary_text}</div>
                      {summary.trusted !== true && <p className="text-[11px]" style={{ color: 'var(--mc-fg-muted)' }}>仅供查看：旧摘要的来源尚未确认，不会用于回答。</p>}
                      {summary.key_topics?.length > 0 && <div className="flex flex-wrap gap-1">{summary.key_topics.map(topic => <span key={topic} className="px-1.5 py-0.5 rounded border text-[10px]" style={{ background: 'var(--mc-surface)', borderColor: 'var(--mc-border)', color: 'var(--mc-fg-muted)' }}>{topic}</span>)}</div>}
                    </div>
                  ))}
              </div>
            </details>
          </div>
        </details>}
      </div>

      <div className="p-3 border-t space-y-2 text-xs shrink-0" style={{ borderColor: 'var(--mc-border)', color: 'var(--mc-fg-muted)' }}>
        {spacesEnabled && <p className="flex flex-wrap gap-x-2 text-[11px]">
          <span>BGE · {health?.embedding?.semantic === true ? '语义检索' : health?.embedding?.semantic === false ? '词面降级' : '待检测'}</span>
          {health?.memory_gate !== undefined && <span>MemoryGate · {health.memory_gate.available === false ? '未启用' : health.memory_gate.active_backend || (health.memory_gate.available ? '已启用' : '待检测')}</span>}
        </p>}
        <details open={!spacesEnabled} className="space-y-2">
          {spacesEnabled ? <summary className="cursor-pointer text-[11px]">检索与整理详情</summary> : <summary className="sr-only">检索与整理详情</summary>}
        <div className="flex items-center justify-between gap-2">
          <span>嵌入状态</span>
          <strong style={{ color: 'var(--mc-fg)' }}>{health?.embedding?.semantic === true ? '语义检索' : health?.embedding?.semantic === false ? '词面匹配（降级）' : '未检测'}</strong>
        </div>
        {health?.memory_gate !== undefined && (
          <div className="flex items-center justify-between gap-2">
            <span>门控状态</span>
            <strong style={{ color: 'var(--mc-fg)' }}>
              {health.memory_gate.available === false
                ? '自动提炼未启用'
                : health.memory_gate.active_backend
                  ? `已启用（${health.memory_gate.active_backend}）`
                  : health.memory_gate.available === true
                    ? '已启用'
                    : '待检测'}
            </strong>
          </div>
        )}
        {(health?.memory_gate?.available_backends?.length || health?.embedding?.backend) && (
          <p className="text-[11px] leading-relaxed break-words">
            {health?.embedding?.backend ? `嵌入：${health.embedding.backend}` : ''}
            {health?.memory_gate?.available_backends?.length ? ` · 门控：${health.memory_gate.available_backends.join(' / ')}` : ''}
          </p>
        )}
        {health?.memory_gate?.available === false && <p className="text-[11px]">自动提炼未启用：没有可用的分类模型。仍可手动添加记忆。</p>}
        <div className="flex items-center justify-between">
          <span title="仅限按相关度找回的情景卡片，不包括常驻资料和会话摘要。">按需寻找的卡片</span>
          <div className="flex items-center gap-2">
            <input type="range" min={1} max={10} value={topK} aria-label="单轮最大召回条数" onChange={(event) => setTopK(Number(event.target.value))} className="w-24" />
            <span className="w-4 text-right font-mono" style={{ color: 'var(--mc-fg)' }}>{topK}</span>
          </div>
        </div>
        <div className="flex items-center justify-between">
          <span>检索相关度阈值</span>
          <div className="flex items-center gap-2">
            <input type="range" min={0.05} max={0.8} step={0.05} value={threshold} aria-label="检索相关度阈值" onChange={(event) => setThreshold(Number(event.target.value))} className="w-24" />
            <span className="w-8 text-right font-mono" style={{ color: 'var(--mc-fg)' }}>{threshold.toFixed(2)}</span>
          </div>
        </div>
        </details>
      </div>
    </aside>
  );
}
