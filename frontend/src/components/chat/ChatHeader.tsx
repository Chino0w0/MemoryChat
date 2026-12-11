import { useEffect, useRef, useState } from 'react';
import { Check, ChevronDown, EyeOff, Layers, PanelLeftOpen, Plus } from 'lucide-react';
import { ABOUT_ME_SPACE_ID, resolveActivePersona } from '../../personas';
import { useChatStore } from '../../store/useChatStore';

export function ChatHeader() {
  const [modelMenuOpen, setModelMenuOpen] = useState(false);
  const modelDropdownRef = useRef<HTMLDivElement | null>(null);
  const {
    sidebarOpen, drawerOpen, incognito, providers, selectedProviderId, selectedModel,
    memories, setSidebarOpen, setDrawerOpen, setSettingsOpen, setSelectedModel,
    toggleIncognito, health, presets, activePersonaId, builtinPersonaOverrides, noteSections, excludedNoteIdsByPersona,
  } = useChatStore();

  const activeProviderModel = providers.find(provider => provider.id === selectedProviderId);
  const spacesEnabled = health?.features?.spaces === true;
  const persona = resolveActivePersona(presets, activePersonaId, ABOUT_ME_SPACE_ID, builtinPersonaOverrides);
  const hidden = new Set(excludedNoteIdsByPersona[persona.id] ?? []);
  const enabledMemCount = spacesEnabled ? noteSections.filter(note => note.status === 'active' && !hidden.has(note.id)).length
    : memories.filter(memory => memory.is_enabled && memory.recall_origin !== 'unreviewed').length;

  useEffect(() => {
    if (!modelMenuOpen) return;
    const onPointerDown = (event: PointerEvent) => {
      const target = event.target as Node | null;
      if (modelDropdownRef.current && target && !modelDropdownRef.current.contains(target)) setModelMenuOpen(false);
    };
    const onKeyDown = (event: KeyboardEvent) => {
      if (event.key === 'Escape') setModelMenuOpen(false);
    };
    document.addEventListener('pointerdown', onPointerDown);
    document.addEventListener('keydown', onKeyDown);
    return () => {
      document.removeEventListener('pointerdown', onPointerDown);
      document.removeEventListener('keydown', onKeyDown);
    };
  }, [modelMenuOpen]);

  return (
    <header className="h-[52px] px-2.5 sm:px-4 flex items-center justify-between gap-1.5 sm:gap-2 shrink-0">
      <div ref={modelDropdownRef} className="flex items-center gap-1 sm:gap-1.5 relative min-w-0 flex-1">
        {!sidebarOpen && (
          <button
            type="button"
            onClick={() => setSidebarOpen(true)}
            aria-label="展开侧边栏"
            title="展开侧边栏"
            className="h-9 w-9 sm:h-8 sm:w-8 shrink-0 rounded-lg flex items-center justify-center cursor-pointer"
            style={{ color: 'var(--mc-fg-muted)' }}
          >
            <PanelLeftOpen size={18} strokeWidth={1.75} aria-hidden="true" />
          </button>
        )}

        <button
          type="button"
          aria-label="切换或配置模型"
          aria-expanded={providers.length > 0 ? modelMenuOpen : undefined}
          onClick={() => {
            if (providers.length === 0) setSettingsOpen(true);
            else setModelMenuOpen(open => !open);
          }}
          className="min-w-0 flex items-center gap-1.5 sm:gap-2 px-1.5 sm:px-2.5 py-1.5 rounded-lg text-sm font-medium cursor-pointer transition-colors hover:opacity-90"
        >
          <span className="truncate">{selectedModel || '未配置模型'}</span>
          <span className="hidden sm:inline truncate text-xs font-normal" style={{ color: 'var(--mc-fg-muted)' }}>
            {activeProviderModel?.name || selectedProviderId || '点击接入'}
          </span>
          <ChevronDown size={14} strokeWidth={1.75} className="shrink-0" style={{ color: 'var(--mc-fg-muted)' }} aria-hidden="true" />
        </button>

        {modelMenuOpen && providers.length > 0 && (
          <div role="menu" aria-label="可用模型列表" className="absolute left-0 top-11 w-64 rounded-xl border p-1.5 shadow-xl z-30" style={{ background: 'var(--mc-elevated)', borderColor: 'var(--mc-border)' }}>
            <div className="space-y-2 max-h-64 overflow-y-auto text-[13px]">
              {providers.map(provider => (
                <div key={provider.id} className="space-y-0.5">
                  <div className="px-2.5 pt-1 pb-0.5 text-[11px] font-semibold truncate select-none" style={{ color: 'var(--mc-fg-muted)' }}>
                    {provider.name}{!provider.is_enabled && '（已停用）'}
                  </div>
                  {provider.models.map(model => {
                    const selected = provider.id === selectedProviderId && model === selectedModel;
                    return (
                      <button
                        key={`${provider.id}:${model}`}
                        type="button"
                        role="menuitem"
                        disabled={!provider.is_enabled}
                        onClick={() => {
                          void setSelectedModel(provider.id, model);
                          setModelMenuOpen(false);
                        }}
                        className="w-full flex items-center justify-between px-2.5 py-1.5 rounded-lg text-left cursor-pointer transition-colors disabled:opacity-50 disabled:cursor-not-allowed"
                        style={{ background: selected ? 'var(--mc-surface)' : 'transparent' }}
                      >
                        <span className="truncate font-medium pr-2">{model}</span>
                        {selected && <Check size={13} strokeWidth={1.75} aria-hidden="true" />}
                      </button>
                    );
                  })}
                </div>
              ))}
            </div>
            <div className="border-t mt-1.5 pt-1.5" style={{ borderColor: 'var(--mc-border)' }}>
              <button
                type="button"
                onClick={() => {
                  setModelMenuOpen(false);
                  setSettingsOpen(true);
                }}
                className="w-full flex items-center gap-2 px-2.5 py-1.5 rounded-lg text-xs font-medium cursor-pointer"
                style={{ color: 'var(--mc-fg-muted)' }}
              >
                <Plus size={14} strokeWidth={1.75} aria-hidden="true" />
                配置模型服务商...
              </button>
            </div>
          </div>
        )}
      </div>

      <div className="flex shrink-0 items-center justify-end gap-1 sm:gap-1.5">
        {spacesEnabled && <span title={incognito ? '无痕模式下不使用性格风格' : persona.name}
          className="max-w-[5.75rem] sm:max-w-none truncate rounded-full border px-2 py-0.5 sm:py-1 text-[11px]" style={{ borderColor: 'var(--mc-border)', color: 'var(--mc-fg-muted)' }}>{persona.name}</span>}
        <button
          type="button"
          aria-label="关闭本会话记忆"
          aria-pressed={incognito}
          onClick={() => void toggleIncognito()}
          title="关闭记忆后，不读取或整理个人记忆，也不使用性格风格；聊天仍会保存"
          className="flex shrink-0 items-center gap-1 sm:gap-1.5 px-1.5 sm:px-2.5 h-8 rounded-lg border text-xs font-medium cursor-pointer transition-colors"
          style={{
            background: incognito ? 'var(--mc-surface)' : 'transparent',
            borderColor: incognito ? 'var(--mc-border)' : 'transparent',
            color: incognito ? 'var(--mc-fg)' : 'var(--mc-fg-muted)',
          }}
        >
          {incognito ? <EyeOff size={14} strokeWidth={1.75} aria-hidden="true" />
            : <span aria-hidden="true" className="size-1.5 rounded-full shrink-0" style={{ background: 'var(--mc-primary)' }} />}
          <span className={`${incognito ? 'inline' : 'hidden sm:inline'} text-[11px] sm:text-xs whitespace-nowrap`}>
            {incognito ? '本次不学习' : '自动学习中'}
          </span>
        </button>

        <button
          type="button"
          aria-label="记忆面板开关"
          aria-expanded={drawerOpen}
          onClick={() => setDrawerOpen(!drawerOpen)}
          className="flex shrink-0 items-center gap-1 sm:gap-1.5 px-2 sm:px-2.5 h-8 rounded-lg border text-xs font-medium cursor-pointer"
          style={{ background: drawerOpen ? 'var(--mc-surface)' : 'transparent', borderColor: 'var(--mc-border)' }}
        >
          <Layers size={15} strokeWidth={1.75} aria-hidden="true" />
          <span>{enabledMemCount}</span>
        </button>
      </div>
    </header>
  );
}


