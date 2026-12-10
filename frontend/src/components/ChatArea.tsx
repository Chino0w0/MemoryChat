import { available } from '../store/modelRouting';
import { useChatStore } from '../store/useChatStore';
import { isOfficialDeepSeek } from '../deepseek';
import { ChatHeader } from './chat/ChatHeader';
import { MessageList } from './chat/MessageList';

export function ChatArea() {
  const {
    messages, providers, selectedProviderId, selectedModel, worker, incognito,
    loading, loadFailed, notice, reloadView, setSettingsOpen, health,
  } = useChatStore();

  const readOnly = health?.storage?.status === 'legacy' || health?.storage?.status === 'unsupported';
  const activeProvider = providers.find(provider => provider.id === selectedProviderId);
  const missingKey = Boolean(activeProvider && isOfficialDeepSeek(activeProvider.base_url) && !activeProvider.has_key);
  const showSetup = !loading && !loadFailed && !readOnly && (providers.length === 0 || missingKey);
  const setupButton = showSetup && (
    <button type="button" className="mc-setup-action" onClick={() => setSettingsOpen(true)}>
      {missingKey ? '填写 DeepSeek API Key' : '配置模型与 API Key'}
    </button>
  );
  const fixedMissing = worker.mode === 'fixed' && !available(providers, worker.providerId, worker.model);
  const chatMissing = Boolean(selectedModel || selectedProviderId) && !available(providers, selectedProviderId, selectedModel);

  return (
    <main className="flex-1 flex flex-col min-w-0 relative">
      <ChatHeader />

      <div className="mc-notices">
        {messages.length > 0 && setupButton}
        {readOnly && <p role="status">当前资料库只读，不能发送或保存更改。可以切换到新库；使用旧库前请先备份并离线升级。</p>}
        {incognito && <p>记忆已关闭：不读取或整理个人记忆，聊天记录仍会保存。</p>}
        {chatMissing && <p>对话模型已失效，请在顶部重新选择。不会自动切换服务商。</p>}
        {!incognito && worker.mode !== 'follow' && (
          <button type="button" onClick={() => setSettingsOpen(true)} className="underline underline-offset-2 break-all">
            {worker.mode === 'invalid' ? '整理设置无法读取，请重新选择'
              : fixedMissing ? '固定整理目标不可用，可继续聊天但不整理：' + worker.providerId + ' / ' + worker.model
              : '记忆整理：' + (providers.find(provider => provider.id === worker.providerId)?.name || worker.providerId) + ' / ' + worker.model}
          </button>
        )}
        {notice && <div role="alert">{notice} {!useChatStore.getState().streaming && <button type="button" className="underline" onClick={() => void reloadView()}>重新读取</button>}</div>}
        {loading && <p role="status">正在读取会话…</p>}
      </div>

      <MessageList
        setupButton={setupButton}
        setupHint={missingKey ? '当前模型还缺一把密钥。' : '要开始聊天，先接入你自己的模型服务。'}
        readOnly={readOnly}
      />
    </main>
  );
}
