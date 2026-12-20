import { useEffect, useRef, useState } from 'react';
import { X } from 'lucide-react';
import { isOfficialDeepSeek } from '../deepseek';
import { api } from '../api';
import { useChatStore } from '../store/useChatStore';
import { PROVIDER_REMOVED_NOTICE } from '../store/slices/providerSlice';
import type { ModelProvider } from '../types';
import { WorkerSettings } from './WorkerSettings';
import { ProviderForm } from './settings/ProviderForm';
import { ProviderListRail } from './settings/ProviderListRail';

function newDraft(provider?: ModelProvider) {
  const version = globalThis.crypto.getRandomValues(new Uint32Array(3)).join('-');
  return { version, id: provider?.id ?? `provider-${version}`, provider };
}

export function ModelSettings() {
  const dialogRef = useRef<HTMLDialogElement | null>(null);
  const { settingsOpen, setSettingsOpen, providers, selectedProviderId, notice, health } = useChatStore();
  const initialChatBinding = useChatStore(s => !s.selectedProviderId && !s.selectedModel && !s.messages.length);
  const [draft, setDraft] = useState(() => newDraft());
  const [tab, setTab] = useState<'connect' | 'worker'>('connect');
  const [backupState, setBackupState] = useState<'idle' | 'loading' | 'success' | 'error'>('idle');
  const [backupMessage, setBackupMessage] = useState('');
  const wasOpen = useRef(false);
  const lastSavedId = useRef<string>();

  useEffect(() => {
    if (settingsOpen && (!wasOpen.current || (lastSavedId.current === draft.id && !providers.some(p => p.id === draft.id)))) {
      setDraft(newDraft(providers.find(p => p.id === selectedProviderId) ?? providers[0]));
      setTab('connect');
    }
    wasOpen.current = settingsOpen;
    lastSavedId.current = providers.some(p => p.id === draft.id) ? draft.id : undefined;
  }, [draft.id, providers, selectedProviderId, settingsOpen]);

  useEffect(() => {
    const dialog = dialogRef.current;
    if (!dialog) return;
    if (settingsOpen && !dialog.hasAttribute('open')) {
      dialog.showModal();
    } else if (!settingsOpen && dialog.hasAttribute('open')) {
      dialog.close();
    }
  }, [settingsOpen]);

  useEffect(() => {
    const dialog = dialogRef.current;
    if (!dialog) return;
    const handleClose = () => {
      dialog.returnValue = '';
      setSettingsOpen(false);
    };
    dialog.addEventListener('close', handleClose);

    let cleanupFallback: (() => void) | undefined;
    if (typeof HTMLDialogElement !== 'undefined' && !('closedBy' in HTMLDialogElement.prototype)) {
      let pressedOutside = false;
      const isOutside = (e: PointerEvent) => {
        const r = dialog.getBoundingClientRect();
        return e.clientX < r.left || e.clientX > r.right || e.clientY < r.top || e.clientY > r.bottom;
      };
      const onDown = (e: PointerEvent) => { pressedOutside = e.target === dialog && isOutside(e); };
      const onUp = (e: PointerEvent) => {
        if (pressedOutside && e.target === dialog && isOutside(e)) dialog.close();
        pressedOutside = false;
      };
      dialog.addEventListener('pointerdown', onDown);
      dialog.addEventListener('pointerup', onUp);
      cleanupFallback = () => {
        dialog.removeEventListener('pointerdown', onDown);
        dialog.removeEventListener('pointerup', onUp);
      };
    }
    return () => {
      dialog.removeEventListener('close', handleClose);
      cleanupFallback?.();
    };
  }, [setSettingsOpen]);

  const storage = health?.storage;
  const readOnly = storage?.writable === false || Boolean(storage?.status && storage.status !== 'current');
  const autoFocusKey = Boolean(draft.provider && isOfficialDeepSeek(draft.provider.base_url) && !draft.provider.has_key);

  const exportBackup = async () => {
    if (backupState === 'loading') return;
    setBackupState('loading');
    setBackupMessage('');
    try {
      const filename = await api.downloadBackup();
      setBackupState('success');
      setBackupMessage(`备份已下载：${filename}`);
    } catch (error) {
      setBackupState('error');
      setBackupMessage(error instanceof Error ? error.message : '备份导出失败，请稍后重试。');
    }
  };


  return (
    <dialog
      ref={dialogRef}
      aria-labelledby="model-settings-heading"
      {...({ closedby: 'any' } as Record<string, string>)}
    >
      <header className="flex items-center justify-between gap-3 px-4 py-2.5 border-b" style={{ borderColor: 'var(--mc-border)' }}>
        <div className="flex items-center gap-3 min-w-0">
          <h1 id="model-settings-heading" className="font-semibold text-sm shrink-0">模型设置</h1>
          <div role="tablist" aria-label="模型设置分类" className="inline-flex p-0.5 rounded-lg border text-xs" style={{ background: 'var(--mc-sidebar)', borderColor: 'var(--mc-border)' }}>
            {([
              { id: 'connect', label: '模型接入' },
              { id: 'worker', label: '记忆整理模型' },
            ] as const).map(item => {
              const active = tab === item.id;
              return (
                <button
                  key={item.id}
                  type="button"
                  role="tab"
                  aria-selected={active}
                  onClick={() => setTab(item.id)}
                  className="px-2.5 py-1 rounded-md font-medium cursor-pointer transition-colors"
                  style={{
                    background: active ? 'var(--mc-elevated)' : 'transparent',
                    color: active ? 'var(--mc-fg)' : 'var(--mc-fg-muted)',
                  }}
                >
                  {item.label}
                </button>
              );
            })}
          </div>
        </div>
        <button type="button" aria-label="关闭设置弹窗" onClick={() => dialogRef.current?.close()} className="w-8 h-8 grid place-items-center rounded-lg cursor-pointer" style={{ color: 'var(--mc-fg-muted)' }}>
          <X size={16} aria-hidden="true" />
        </button>
      </header>

      {readOnly && (
        <p role="alert" className="px-4 py-2 text-xs border-b" style={{ borderColor: 'var(--mc-border)', background: 'var(--mc-sidebar)' }}>
          {storage?.hint || '当前数据库只读，配置无法保存。请检查数据库状态后重试。'}
        </p>
      )}
      {notice.startsWith(PROVIDER_REMOVED_NOTICE) && <p role="status" className="px-4 py-2 text-xs">{notice}</p>}

      <div role="tabpanel" hidden={tab !== 'connect'} className={tab === 'connect' ? 'mc-settings-body flex min-h-0' : 'hidden'}>
        <ProviderListRail
          providers={providers}
          activeId={draft.id}
          selectedProviderId={selectedProviderId}
          open={settingsOpen}
          onSelect={provider => setDraft(newDraft(provider))}
        />
        <ProviderForm
          key={draft.version}
          id={draft.id}
          initialProvider={draft.provider}
          autoFocusKey={autoFocusKey}
          open={settingsOpen}
          initialChatBinding={initialChatBinding}
          onSaved={() => dialogRef.current?.close('saved')}
        />
      </div>

      <div role="tabpanel" hidden={tab !== 'worker'} className={tab === 'worker' ? 'mc-settings-body overflow-y-auto' : 'hidden'}>
        <WorkerSettings />
      </div>

      <footer className="border-t px-4 py-3" style={{ borderColor: 'var(--mc-border)' }}>
        <button type="button" onClick={() => void exportBackup()} disabled={backupState === 'loading'} className="px-3 py-2 rounded-lg border text-sm font-medium cursor-pointer disabled:opacity-50 disabled:cursor-not-allowed" style={{ borderColor: 'var(--mc-border)' }}>
          {backupState === 'loading' ? '导出中…' : '导出本地备份（ZIP）'}
        </button>
        <p className="mt-2 text-xs" style={{ color: 'var(--mc-fg-muted)' }}>备份含个人记忆与 API Key，请妥善保存，勿上传公开仓库。</p>
        {backupMessage && <p role={backupState === 'error' ? 'alert' : 'status'} className="mt-1 text-xs">{backupMessage}</p>}
      </footer>
    </dialog>
  );
}
