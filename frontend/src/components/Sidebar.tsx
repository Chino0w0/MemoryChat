import { useState } from 'react';
import {
  Check,
  Layers,
  Monitor,
  Moon,
  PanelLeftClose,
  Pencil,
  Search,
  Settings,
  SquarePen,
  Sun,
  Trash2,
  X,
} from 'lucide-react';
import { ABOUT_ME_SPACE_ID, mergePersonas } from '../personas';
import { useChatStore } from '../store/useChatStore';
import type { Conversation, ThemeMode } from '../types';

interface Props {
  theme: ThemeMode;
  onChangeTheme: (mode: ThemeMode) => void;
}

type TimeGroup = '今天' | '过去 7 天' | '更早';

const TIME_GROUP_ORDER: TimeGroup[] = ['今天', '过去 7 天', '更早'];

function getTimeGroup(isoDate: string | undefined, now = new Date()): TimeGroup {
  if (!isoDate) return '今天';
  const ts = Date.parse(isoDate);
  if (Number.isNaN(ts)) return '今天';

  const startOfToday = new Date(now.getFullYear(), now.getMonth(), now.getDate()).getTime();
  const sevenDaysAgo = startOfToday - 7 * 24 * 60 * 60 * 1000;

  if (ts >= startOfToday) return '今天';
  if (ts >= sevenDaysAgo) return '过去 7 天';
  return '更早';
}

export function Sidebar({ theme, onChangeTheme }: Props) {
  const [query, setQuery] = useState('');
  const [editingConvId, setEditingConvId] = useState<string | null>(null);
  const [editingTitle, setEditingTitle] = useState('');
  const [confirmDeleteConvId, setConfirmDeleteConvId] = useState<string | null>(null);
  const [deletingPersonaId, setDeletingPersonaId] = useState<string | null>(null);

  const {
    sidebarOpen, conversations, activeConvId, memories, drawerOpen, health,
    presets, noteSections, activePersonaId, builtinPersonaOverrides, excludedNoteIdsByPersona,
    setSidebarOpen, setDrawerOpen, setSettingsOpen, setNotice,
    setAboutMeReaderOpen, setPersonaModalOpen, selectPersona, deletePersona,
    startNewConversation, selectConversation, renameConversation, removeConversation,
  } = useChatStore();

  const spacesEnabled = health?.features?.spaces === true;
  const personas = mergePersonas(presets, ABOUT_ME_SPACE_ID, builtinPersonaOverrides);
  const activeMemCount = memories.filter(m => m.is_enabled && m.recall_origin !== 'unreviewed').length;
  const normalizedQuery = query.trim().toLowerCase();
  const scoped = conversations.filter(c => !normalizedQuery || c.title.toLowerCase().includes(normalizedQuery));
  const removePersona = async (id: string) => {
    if (deletingPersonaId !== null) return;
    setDeletingPersonaId(id);
    try { await deletePersona(id); }
    catch (err) { setNotice('未能删除性格：' + (err instanceof Error ? err.message : '未知错误')); }
    finally { setDeletingPersonaId(null); }
  };

  const grouped = TIME_GROUP_ORDER.map((label) => ({
    label,
    items: scoped.filter((c) => getTimeGroup(c.updated_at || c.created_at) === label),
  })).filter((g) => g.items.length > 0);

  const startRename = (conv: Conversation) => {
    setConfirmDeleteConvId(null);
    setEditingConvId(conv.id);
    setEditingTitle(conv.title);
  };

  const commitRename = async (convId: string) => {
    const trimmed = editingTitle.trim();
    setEditingConvId(null);
    if (!trimmed) return;
    await renameConversation(convId, trimmed);
  };

  const renderConversation = (conv: Conversation) => {
    const isEditing = editingConvId === conv.id;
    const isConfirmingDelete = confirmDeleteConvId === conv.id;
    const isActive = conv.id === activeConvId;

    return (
      <div
        key={conv.id}
        className="group flex items-center justify-between px-2.5 py-2 rounded-lg cursor-pointer transition-colors"
        style={{ background: isActive ? 'var(--mc-surface)' : 'transparent' }}
      >
        {isEditing ? (
          <div className="flex items-center gap-1 w-full" onClick={(e) => e.stopPropagation()}>
            <input
              aria-label="编辑会话标题"
              value={editingTitle}
              autoFocus
              onChange={(e) => setEditingTitle(e.target.value)}
              onKeyDown={(e) => {
                if (e.key === 'Enter') {
                  e.preventDefault();
                  void commitRename(conv.id);
                } else if (e.key === 'Escape') {
                  setEditingConvId(null);
                }
              }}
              onBlur={() => void commitRename(conv.id)}
              className="flex-1 min-w-0 h-6 px-1.5 rounded border text-xs outline-none"
              style={{ background: 'var(--mc-bg)', borderColor: 'var(--mc-border)' }}
            />
            <button
              type="button"
              aria-label="确认重命名"
              onMouseDown={(e) => e.preventDefault()}
              onClick={() => void commitRename(conv.id)}
              className="w-6 h-6 rounded flex items-center justify-center cursor-pointer"
              style={{ color: 'var(--mc-fg)' }}
            >
              <Check size={13} strokeWidth={1.75} aria-hidden="true" />
            </button>
          </div>
        ) : (
          <>
            <button type="button" aria-current={isActive ? 'page' : undefined} onClick={() => { setConfirmDeleteConvId(null); void selectConversation(conv); }}
              onDoubleClick={(e) => {
                e.stopPropagation();
                startRename(conv);
              }}
              className="truncate text-left pr-2 flex-1"
              title={conv.title}
            >
              {conv.title}
            </button>
            {isConfirmingDelete ? (
              <div
                className="flex items-center gap-1 shrink-0"
                onClick={(e) => e.stopPropagation()}
                onKeyDown={(e) => { if (e.key === 'Escape') setConfirmDeleteConvId(null); }}
              >
                <button
                  type="button"
                  aria-label={`确认删除会话 ${conv.title}`}
                  onClick={() => {
                    setConfirmDeleteConvId(null);
                    void removeConversation(conv.id);
                  }}
                  className="px-1.5 py-0.5 rounded text-[11px] font-medium cursor-pointer"
                  style={{ background: 'var(--mc-primary)', color: 'var(--mc-primary-fg)' }}
                >
                  确认
                </button>
                <button
                  type="button"
                  aria-label="取消删除会话"
                  onClick={() => setConfirmDeleteConvId(null)}
                  className="px-1.5 py-0.5 rounded border text-[11px] cursor-pointer"
                  style={{ borderColor: 'var(--mc-border)', color: 'var(--mc-fg-muted)' }}
                >
                  取消
                </button>
              </div>
            ) : (
              <div className="opacity-0 group-hover:opacity-100 focus-within:opacity-100 flex items-center gap-0.5 shrink-0 transition-opacity">
                <button
                  type="button"
                  aria-label={`重命名会话 ${conv.title}`}
                  onClick={(e) => {
                    e.stopPropagation();
                    startRename(conv);
                  }}
                  className="w-6 h-6 rounded flex items-center justify-center cursor-pointer hover:opacity-80"
                  style={{ color: 'var(--mc-fg-muted)' }}
                >
                  <Pencil size={12} strokeWidth={1.75} aria-hidden="true" />
                </button>
                <button
                  type="button"
                  aria-label={`删除会话 ${conv.title}`}
                  onClick={(e) => {
                    e.stopPropagation();
                    setConfirmDeleteConvId(conv.id);
                  }}
                  className="w-6 h-6 rounded flex items-center justify-center cursor-pointer hover:opacity-80"
                  style={{ color: 'var(--mc-fg-muted)' }}
                >
                  <Trash2 size={13} strokeWidth={1.75} aria-hidden="true" />
                </button>
              </div>
            )}
          </>
        )}
      </div>
    );
  };

  return (
    <aside
      aria-label="会话侧边栏"
      aria-hidden={!sidebarOpen}
      className={`shrink-0 flex flex-col overflow-hidden transition-[width] duration-200 ease-out ${
        sidebarOpen ? 'w-[256px] border-r' : 'w-0 border-r-0'
      }`}
      style={{ background: 'var(--mc-sidebar)', borderColor: 'var(--mc-border)' }}
    >
      {sidebarOpen && (
        <>
          <div className="h-[52px] px-3 flex items-center justify-between shrink-0">
            <button
              type="button"
              onClick={() => setSidebarOpen(false)}
              aria-label="收起侧边栏"
              title="收起侧边栏"
              className="w-8 h-8 rounded-lg flex items-center justify-center cursor-pointer transition-colors hover:opacity-80"
              style={{ color: 'var(--mc-fg-muted)' }}
            >
              <PanelLeftClose size={18} strokeWidth={1.75} aria-hidden="true" />
            </button>

            <button
              type="button"
              onClick={() => void startNewConversation()}
              aria-label="新建对话"
              title="新建对话"
              className="w-8 h-8 rounded-lg flex items-center justify-center cursor-pointer transition-colors hover:opacity-80"
              style={{ color: 'var(--mc-fg-muted)' }}
            >
              <SquarePen size={18} strokeWidth={1.75} aria-hidden="true" />
            </button>
          </div>

          {spacesEnabled && <section aria-labelledby="persona-rail-title" className="px-3 pb-3 shrink-0 space-y-2">
            <div className="flex items-center justify-between gap-1">
              <h2 id="persona-rail-title" className="text-xs font-semibold">AI 性格与看法</h2>
              <button type="button" className="shrink-0 rounded-md px-1.5 py-1 text-[11px] underline cursor-pointer" onClick={() => setPersonaModalOpen(true)}>+ 新建性格</button>
            </div>
            <ul className="max-h-[min(36dvh,20rem)] space-y-1 overflow-y-auto pr-0.5">
              {personas.map(persona => {
                const active = persona.id === activePersonaId;
                const hidden = new Set(excludedNoteIdsByPersona[persona.id] ?? []);
                const visible = noteSections.filter(note => note.status === 'active' && !hidden.has(note.id)).length;
                return <li key={persona.id} className="group flex items-start gap-0.5 rounded-lg border p-1 transition-colors"
                  style={{ background: active ? 'var(--mc-surface)' : 'transparent', borderColor: active ? 'var(--mc-primary)' : 'var(--mc-border)' }}>
                  <button type="button" aria-label={persona.name} aria-pressed={active} onClick={() => void selectPersona(persona.id)} className="flex-1 min-w-0 space-y-0.5 p-1.5 text-left cursor-pointer">
                    <span className="flex items-center justify-between gap-1.5">
                      <span className="truncate text-xs font-semibold">{persona.name}</span>
                      <span className="shrink-0 text-[10px]" style={{ color: 'var(--mc-fg-muted)' }}>读 {visible} 个维度</span>
                    </span>
                    <span className="block truncate text-[11px]" style={{ color: 'var(--mc-fg-muted)' }}>{persona.tagline}</span>
                  </button>
                  <div className="flex flex-col items-center gap-0.5 pt-1 pr-0.5 shrink-0">
                    <button
                      type="button"
                      aria-label={`编辑性格 ${persona.name}`}
                      title="编辑性格与可读维度"
                      onClick={() => setPersonaModalOpen(true, persona.id)}
                      className="p-1 rounded opacity-55 group-hover:opacity-100 focus-visible:opacity-100 hover:opacity-100 transition-opacity cursor-pointer"
                      style={{ color: 'var(--mc-fg-muted)' }}
                    >
                      <Pencil size={12} aria-hidden="true" />
                    </button>
                    {!persona.isBuiltin && (
                      <button
                        type="button"
                        aria-label={`删除性格 ${persona.name}`}
                        title="删除性格"
                        onClick={() => void removePersona(persona.id)}
                        disabled={deletingPersonaId !== null}
                        className="p-1 rounded opacity-0 group-hover:opacity-100 group-has-[:focus-visible]:opacity-100 focus-visible:opacity-100 hover:opacity-100 transition-opacity cursor-pointer disabled:opacity-45"
                        style={{ color: 'var(--mc-fg-muted)' }}
                      >
                        <Trash2 size={12} aria-hidden="true" />
                      </button>
                    )}
                  </div>
                </li>;
              })}
            </ul>
          </section>}

          <div className="px-3 pb-2 shrink-0">
            <div
              className="flex items-center gap-2 px-2.5 h-8 rounded-lg border text-xs"
              style={{ background: 'var(--mc-bg)', borderColor: 'var(--mc-border)' }}
            >
              <Search size={14} strokeWidth={1.75} style={{ color: 'var(--mc-fg-muted)' }} aria-hidden="true" />
              <input
                value={query}
                onChange={(e) => setQuery(e.target.value)}
                placeholder="搜索对话..."
                aria-label="搜索历史对话"
                className="w-full bg-transparent outline-none text-xs"
              />
              {query && (
                <button
                  type="button"
                  onClick={() => setQuery('')}
                  aria-label="清空搜索"
                  className="cursor-pointer hover:opacity-80"
                  style={{ color: 'var(--mc-fg-muted)' }}
                >
                  <X size={13} strokeWidth={1.75} aria-hidden="true" />
                </button>
              )}
            </div>
          </div>

          <div className="flex-1 overflow-y-auto px-2 py-1 space-y-2 text-[13px]">
            {grouped.length === 0 ? (
              <div className="py-10 text-center text-xs" style={{ color: 'var(--mc-fg-muted)' }}>
                {query.trim() ? '未找到匹配对话' : '暂无历史对话'}
              </div>
            ) : grouped.map(group => (
              <div key={group.label} className="space-y-0.5">
                <div className="px-2.5 pt-1.5 pb-1 text-[11px] font-medium select-none" style={{ color: 'var(--mc-fg-muted)' }}>{group.label}</div>
                {group.items.map(renderConversation)}
              </div>
            ))}
          </div>

          <div className="p-2.5 border-t space-y-1 text-[13px] shrink-0" style={{ borderColor: 'var(--mc-border)' }}>
            <button
              type="button"
              onClick={() => spacesEnabled ? setAboutMeReaderOpen(true) : setDrawerOpen(!drawerOpen)}
              className="w-full flex items-center justify-between px-2.5 py-2 rounded-lg cursor-pointer transition-colors"
              style={{ background: drawerOpen ? 'var(--mc-surface)' : 'transparent' }}
            >
              <span className="flex items-center gap-2.5">
                <Layers size={16} strokeWidth={1.75} aria-hidden="true" />
                <span>{spacesEnabled ? '关于我.md' : '个人记忆库'}</span>
              </span>
              <span className="text-xs px-1.5 py-0.5 rounded-md border" style={{ borderColor: 'var(--mc-border)', color: 'var(--mc-fg-muted)' }}>
                {spacesEnabled ? noteSections.filter(note => note.status === 'active').length : activeMemCount}
              </span>
            </button>

            <div className="flex items-center justify-between gap-1.5">
              <button
                type="button"
                onClick={() => setSettingsOpen(true)}
                aria-label="打开模型服务设置"
                className="flex-1 flex items-center gap-2.5 px-2.5 py-2 rounded-lg text-left cursor-pointer transition-colors hover:opacity-85"
              >
                <Settings size={16} strokeWidth={1.75} aria-hidden="true" />
                <span>模型与密钥</span>
              </button>

              <div role="group" aria-label="主题切换" className="flex items-center p-0.5 rounded-lg border" style={{ background: 'var(--mc-bg)', borderColor: 'var(--mc-border)' }}>
                {([
                  { mode: 'light', label: '浅色主题', Icon: Sun },
                  { mode: 'dark', label: '深色主题', Icon: Moon },
                  { mode: 'auto', label: '跟随系统主题', Icon: Monitor },
                ] as const).map(({ mode, label, Icon }) => {
                  const active = theme === mode;
                  return (
                    <button
                      key={mode}
                      type="button"
                      onClick={() => onChangeTheme(mode)}
                      aria-label={label}
                      aria-pressed={active}
                      title={label}
                      className="w-7 h-7 rounded-md flex items-center justify-center cursor-pointer transition-colors"
                      style={{
                        background: active ? 'var(--mc-surface)' : 'transparent',
                        color: active ? 'var(--mc-fg)' : 'var(--mc-fg-muted)',
                      }}
                    >
                      <Icon size={14} strokeWidth={1.75} aria-hidden="true" />
                    </button>
                  );
                })}
              </div>
            </div>
          </div>
        </>
      )}
    </aside>
  );
}
