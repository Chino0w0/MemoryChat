import { useEffect, useRef, useState, type FormEvent } from 'react';
import { Check, ChevronDown, Eye, EyeOff, Plus, RefreshCw, Search, X } from 'lucide-react';
import { api } from '../../api';
import { isOfficialDeepSeek } from '../../deepseek';
import {
  cleanCompletionsEndpoint,
  inferProtocolFromUrl,
  inferProviderNameFromUrl,
  normalizeBaseUrl,
  previewChatEndpoint,
  PROVIDER_PRESETS,
} from '../../providerUrls';
import { ProviderSavedRouteError } from '../../store/slices/providerSlice';
import { useChatStore } from '../../store/useChatStore';
import type { ModelProvider, ProviderPreset, ProviderProbeMode, ProviderProtocol } from '../../types';

const PRESETS: ProviderPreset[] = PROVIDER_PRESETS.map(p => ({ ...p, default_models: [...p.default_models] }));
const presetFor = (address: string) =>
  PRESETS.find(p => normalizeBaseUrl(p.base_url) === normalizeBaseUrl(address))
  ?? (isOfficialDeepSeek(address) ? PRESETS[0] : undefined);

const parseModelList = (raw: string) => [...new Set(raw.split(',').map(part => part.trim()).filter(Boolean))];
const fieldStyle = { background: 'var(--mc-bg)', borderColor: 'var(--mc-border)' };
const muted = { color: 'var(--mc-fg-muted)' };
const fieldClass = 'w-full h-9 px-3 rounded-lg border outline-none';
const smallButton = 'rounded-lg border px-2.5 py-1.5 font-medium cursor-pointer disabled:opacity-45 disabled:cursor-not-allowed inline-flex items-center gap-1';

interface Props {
  id: string;
  initialProvider?: ModelProvider;
  autoFocusKey?: boolean;
  open: boolean;
  initialChatBinding: boolean;
  onSaved: () => void;
}

export function ProviderForm({ id, initialProvider, autoFocusKey = false, open, initialChatBinding, onSaved }: Props) {
  const saveProvider = useChatStore(s => s.saveProvider);
  const currentProvider = useChatStore(s => s.providers.find(p => p.id === id));
  const selectedProviderId = useChatStore(s => s.selectedProviderId);
  const selectedModel = useChatStore(s => s.selectedModel);

  const urlInputRef = useRef<HTMLInputElement>(null);
  const keyInputRef = useRef<HTMLInputElement>(null);
  const manualModelRef = useRef<HTMLInputElement>(null);

  const initialMatched = presetFor(initialProvider?.base_url ?? '');
  const [preset, setPreset] = useState<ProviderPreset | undefined>(initialMatched);
  const [name, setName] = useState(initialProvider?.name ?? '');
  const [nameTouched, setNameTouched] = useState(Boolean(initialProvider?.name));
  const [baseUrl, setBaseUrl] = useState(initialProvider?.base_url ?? '');
  const [protocol, setProtocol] = useState<ProviderProtocol>(initialProvider?.protocol ?? initialMatched?.protocol ?? 'openai');
  const [protocolTouched, setProtocolTouched] = useState(Boolean(initialProvider?.protocol));
  const [modelsText, setModelsText] = useState((initialProvider?.models ?? []).join(', '));
  const [enabled, setEnabled] = useState(initialProvider?.is_enabled ?? true);
  const [useForChat, setUseForChat] = useState(initialChatBinding && enabled);
  const [apiKey, setApiKey] = useState('');
  const [showApiKey, setShowApiKey] = useState(false);
  const [clearKey, setClearKey] = useState(false);
  const [discoveredModels, setDiscoveredModels] = useState<string[]>([]);
  const [modelQuery, setModelQuery] = useState('');
  const [manualFallbackOpen, setManualFallbackOpen] = useState(false);
  const [autoCleanNotice, setAutoCleanNotice] = useState('');
  const [testing, setTesting] = useState<ProviderProbeMode | null>(null);
  const [saving, setSaving] = useState(false);
  const [statusMsg, setStatusMsg] = useState('');

  const probeId = useRef(0);
  const saveId = useRef(0);
  const lastProbe = useRef<ProviderProbeMode>();

  function resetProbe() {
    ++probeId.current;
    lastProbe.current = undefined;
    setTesting(null);
    setStatusMsg('');
    setDiscoveredModels([]);
    setModelQuery('');
  }

  function resetKey() {
    setApiKey('');
    setShowApiKey(false);
    setClearKey(false);
  }

  useEffect(() => {
    if (open && autoFocusKey) keyInputRef.current?.focus();
    if (!open) {
      resetKey();
      resetProbe();
      setSaving(false);
      setManualFallbackOpen(false);
      setAutoCleanNotice('');
    }
    return () => {
      ++probeId.current;
      ++saveId.current;
    };
  }, [open, autoFocusKey]);

  const isNew = !initialProvider;
  const activeModels = parseModelList(modelsText);
  const normalizedInput = normalizeBaseUrl(baseUrl);
  const sameAddress = Boolean(currentProvider && normalizeBaseUrl(currentProvider.base_url) === normalizedInput);
  const hasSavedKey = Boolean(currentProvider?.has_key && sameAddress && !clearKey);
  const canBind = enabled && !clearKey;
  const customAddress = Boolean(baseUrl.trim() && !presetFor(baseUrl));
  const showApplyTemplate = Boolean(isNew && preset && customAddress);
  const matchedOrSelectedPreset = presetFor(baseUrl) ?? preset;
  const previewChatModel = selectedProviderId === id && activeModels.includes(selectedModel) ? selectedModel : activeModels[0];
  const endpointPreview = previewChatEndpoint(baseUrl);
  const isDemoPlaceholder = activeModels.length === 1
    && activeModels[0] === 'memorychat-demo'
    && /^https?:\/\//i.test(baseUrl.trim());
  const suggestedRealName = !isNew && name.trim() === 'Local Demo' && /^https?:\/\//i.test(baseUrl.trim())
    ? inferProviderNameFromUrl(baseUrl)
    : '';

  const filteredDiscovered = modelQuery.trim()
    ? discoveredModels.filter(model => model.toLowerCase().includes(modelQuery.trim().toLowerCase()))
    : discoveredModels;

  function formatCleanNotice(reason?: 'scheme' | 'completions' | 'both'): string {
    if (reason === 'both') return '已自动补全协议并去掉末尾 /chat/completions';
    if (reason === 'completions') return '已自动去掉末尾 /chat/completions';
    if (reason === 'scheme') return '已自动补全协议前缀';
    return '';
  }

  function changeAddress(raw: string) {
    resetProbe();
    setShowApiKey(false);
    setAutoCleanNotice('');
    setBaseUrl(raw);
    if (!protocolTouched && raw.trim()) {
      setProtocol(inferProtocolFromUrl(raw));
    }
  }

  function handleUrlBlur() {
    const { cleaned, changed, reason } = cleanCompletionsEndpoint(baseUrl);
    if (changed) {
      setBaseUrl(cleaned);
      setAutoCleanNotice(formatCleanNotice(reason));
      if (!protocolTouched) setProtocol(inferProtocolFromUrl(cleaned));
    }
  }

  function applyPresetAddress(next: ProviderPreset) {
    resetProbe();
    setShowApiKey(false);
    setAutoCleanNotice('');
    setManualFallbackOpen(false);
    setPreset(next);
    setBaseUrl(next.base_url);
    setProtocol(next.protocol);
    if (!nameTouched) setName(next.name);
    if (next.requires_key) {
      keyInputRef.current?.focus();
    }
  }

  function selectQuickPreset(next: ProviderPreset) {
    setPreset(next);
    setProtocol(next.protocol);
    if (!customAddress) {
      applyPresetAddress(next);
    }
  }

  function changeModels(value: string) {
    if (lastProbe.current === 'chat') {
      ++probeId.current;
      lastProbe.current = undefined;
      setTesting(null);
      setStatusMsg('');
    }
    const nextModels = parseModelList(value);
    setModelsText(value);
    if (nextModels.length > 0) setManualFallbackOpen(false);
    if (id === selectedProviderId && selectedModel && nextModels.length > 0 && !nextModels.includes(selectedModel) && canBind) {
      setUseForChat(true);
    }
  }

  function toggleDiscoveredModel(model: string) {
    const selected = activeModels.includes(model);
    if (selected) {
      changeModels(activeModels.filter(m => m !== model).join(', '));
      return;
    }
    const next = isDemoPlaceholder ? [model] : [...activeModels, model];
    changeModels(next.join(', '));
  }

  function toggleClearKey() {
    resetProbe();
    resetKey();
    setClearKey(prev => !prev);
  }

  function missingDeepSeekKey(targetUrl: string): boolean {
    const targetSameAddress = Boolean(currentProvider && normalizeBaseUrl(currentProvider.base_url) === normalizeBaseUrl(targetUrl));
    const targetHasSaved = Boolean(currentProvider?.has_key && targetSameAddress && !clearKey);
    if (!isOfficialDeepSeek(targetUrl) || targetHasSaved || apiKey.trim()) return false;
    setStatusMsg('请先填写 DeepSeek API Key。');
    keyInputRef.current?.focus();
    return true;
  }

  function safeErrorText(err: unknown, rawKey: string): string {
    const message = err instanceof Error ? err.message : '未知错误';
    if (rawKey && message.includes(rawKey)) return '服务端返回了包含密钥的错误信息，已隐藏。';
    return message;
  }

  async function handleTest(mode: ProviderProbeMode) {
    const { cleaned, changed, reason } = cleanCompletionsEndpoint(baseUrl);
    if (changed) {
      setBaseUrl(cleaned);
      setAutoCleanNotice(formatCleanNotice(reason));
    }
    const targetUrl = cleaned.trim();
    if (!targetUrl || testing || saving || (mode === 'chat' && !activeModels.length) || missingDeepSeekKey(targetUrl)) return;

    const attempt = ++probeId.current;
    const key = apiKey.trim();
    const targetSameAddr = Boolean(currentProvider && normalizeBaseUrl(currentProvider.base_url) === normalizeBaseUrl(targetUrl));
    const targetHasSavedKey = Boolean(currentProvider?.has_key && targetSameAddr && !clearKey);

    lastProbe.current = mode;
    setTesting(mode);
    setStatusMsg(mode === 'models' ? '正在获取可用模型…' : '正在实测回复…');
    try {
      const res = await api.testProvider({
        ...(!key && targetHasSavedKey ? { provider_id: id } : {}),
        base_url: targetUrl,
        api_key: key,
        probe_mode: mode,
        ...(mode === 'chat' ? { model: activeModels[0] } : {}),
      });
      if (attempt !== probeId.current) return;
      if (res.ok !== true) throw new Error(mode === 'models' ? '获取模型未通过' : '未获得有效回复');
      if (mode === 'models') {
        const list = [...new Set(res.models)];
        setDiscoveredModels(list);
        setModelQuery('');
        if (!list.length) {
          setManualFallbackOpen(true);
          setStatusMsg('该地址未返回可用模型列表，请在上方手动填写模型 ID。');
          setTimeout(() => manualModelRef.current?.focus(), 0);
        } else {
          setStatusMsg(`已获取 ${list.length} 个模型，请在上方勾选启用；未验证模型能否生成回复。`);
        }
      } else {
        setStatusMsg('实测通过：模型能够生成回复。');
      }
    } catch (err) {
      if (attempt === probeId.current) {
        setStatusMsg(`${mode === 'models' ? '获取失败' : '实测失败'}：${safeErrorText(err, key)}`);
      }
    } finally {
      if (attempt === probeId.current) setTesting(null);
    }
  }

  async function handleSave(event: FormEvent) {
    event.preventDefault();
    if (saving) return;

    const { cleaned, changed, reason } = cleanCompletionsEndpoint(baseUrl);
    if (changed) {
      setBaseUrl(cleaned);
      setAutoCleanNotice(formatCleanNotice(reason));
    }
    const targetUrl = cleaned.trim();
    if (!targetUrl) {
      setStatusMsg('请先填写 API 地址。');
      urlInputRef.current?.focus();
      return;
    }
    if (enabled && !clearKey && missingDeepSeekKey(targetUrl)) return;

    const effectiveProtocol = protocolTouched ? protocol : inferProtocolFromUrl(targetUrl);
    const effectiveName = name.trim() || inferProviderNameFromUrl(targetUrl);
    const key = apiKey.trim();
    const targetSameAddr = Boolean(currentProvider && normalizeBaseUrl(currentProvider.base_url) === normalizeBaseUrl(targetUrl));
    const targetHasSavedKey = Boolean(currentProvider?.has_key && targetSameAddr && !clearKey);

    const attempt = ++saveId.current;
    setSaving(true);
    resetProbe();

    try {
      let models = activeModels;
      if (!models.length) {
        setStatusMsg('正在连接并自动拉取可用模型…');
        const res = await api.testProvider({
          ...(!key && targetHasSavedKey ? { provider_id: id } : {}),
          base_url: targetUrl,
          api_key: key,
          probe_mode: 'models',
        });
        if (attempt !== saveId.current) return;
        const list = res.ok === true ? [...new Set(res.models)] : [];
        if (!list.length) {
          setManualFallbackOpen(true);
          setStatusMsg('该地址未返回可用模型列表，请在上方手动填写一个模型 ID 后再保存。');
          setTimeout(() => manualModelRef.current?.focus(), 0);
          return;
        }
        const preferred = (presetFor(targetUrl) ?? preset)?.default_models ?? [];
        const sorted = [...list].sort((a, b) => Number(preferred.includes(b)) - Number(preferred.includes(a)));
        models = sorted.slice(0, 3);
        setDiscoveredModels(list);
        setModelsText(models.join(', '));
      }

      if (attempt !== saveId.current) return;
      const bindModel = selectedProviderId === id && models.includes(selectedModel) ? selectedModel : models[0];
      await saveProvider({
        id,
        name: effectiveName,
        base_url: targetUrl,
        models,
        protocol: effectiveProtocol,
        is_enabled: enabled,
        api_key: clearKey ? '' : key,
        ...(clearKey ? { api_key_action: 'clear' } : key ? { api_key_action: 'replace' } : targetSameAddr ? { api_key_action: 'keep' } : {}),
      }, useForChat && canBind ? bindModel : undefined);

      if (attempt !== saveId.current) return;
      resetKey();
      onSaved();
    } catch (err) {
      if (attempt !== saveId.current) return;
      if (err instanceof ProviderSavedRouteError) {
        resetKey();
        setStatusMsg(err.message);
        return;
      }
      const msg = safeErrorText(err, key);
      if (!activeModels.length) {
        setManualFallbackOpen(true);
        setStatusMsg(`未能自动获取模型：${msg}。请核对地址与密钥，或手动填写模型 ID 后保存。`);
        setTimeout(() => manualModelRef.current?.focus(), 0);
      } else {
        setStatusMsg(`保存失败：${msg}`);
      }
    } finally {
      if (attempt === saveId.current) setSaving(false);
    }
  }

  const keyPlaceholder = hasSavedKey
    ? `已配置密钥${currentProvider?.masked_key ? ` (${currentProvider.masked_key})` : ''}，留空保持不变`
    : protocol === 'ollama'
      ? '本地 Ollama 可留空'
      : '填入 API Key（本地模型可留空）';

  return (
    <form onSubmit={event => void handleSave(event)} className="min-w-0 min-h-0 flex-1 flex flex-col overflow-hidden text-xs" noValidate>
      <div className="min-h-0 flex-1 overflow-y-auto p-5 space-y-4">
        <fieldset disabled={saving} className="min-w-0 space-y-4">
          <div className="flex items-center justify-between gap-2">
            <div className="min-w-0">
              <div className="flex flex-wrap items-center gap-2">
                <span className="text-sm font-semibold truncate">{isNew ? '极速接入新模型' : `编辑：${name.trim() || initialProvider.name}`}</span>
                {suggestedRealName && (
                  <button
                    type="button"
                    onClick={() => { setName(suggestedRealName); setNameTouched(true); }}
                    className="text-[11px] px-2 py-0.5 rounded-full border cursor-pointer"
                    style={{ borderColor: 'var(--mc-border)', color: 'var(--mc-fg-muted)' }}
                  >
                    改名为 {suggestedRealName}
                  </button>
                )}
              </div>
              <p className="text-[11px] mt-0.5" style={muted}>
                {isNew ? '填好地址和密钥，可点「获取模型」挑选，或直接点「连接并保存」。' : '点「获取模型」可从该地址拉取并勾选真实模型；留空密钥保持不变。'}
              </p>
            </div>
            {!isNew && (
              <span className="text-[11px] px-2 py-0.5 rounded-full border shrink-0" style={{ borderColor: 'var(--mc-border)', color: 'var(--mc-fg-muted)' }}>
                {initialProvider.has_key ? `已存密钥${initialProvider.masked_key ? ` (${initialProvider.masked_key})` : ''}` : '无密钥'}
              </span>
            )}
          </div>

          {isNew && (
            <div className="space-y-1.5">
              <span style={muted}>常用平台快捷填入</span>
              <div role="group" aria-label="常用平台快捷填入" className="flex flex-wrap gap-1.5">
                {PRESETS.map(opt => {
                  const active = preset?.id === opt.id || normalizeBaseUrl(baseUrl) === normalizeBaseUrl(opt.base_url);
                  return (
                    <button
                      key={opt.id}
                      type="button"
                      aria-pressed={active}
                      onClick={() => selectQuickPreset(opt)}
                      className="h-7 px-3 rounded-full border font-medium cursor-pointer transition-colors"
                      style={active
                        ? { background: 'var(--mc-primary)', color: 'var(--mc-primary-fg)', borderColor: 'var(--mc-primary)' }
                        : { ...fieldStyle, color: 'var(--mc-fg)' }}
                    >
                      {opt.name}
                    </button>
                  );
                })}
              </div>
            </div>
          )}

          <div className="space-y-1.5">
            <div className="flex items-center justify-between gap-2">
              <label htmlFor="provider-base-url" style={muted}>API 地址 (Base URL)</label>
              {showApplyTemplate && preset && (
                <button type="button" onClick={() => applyPresetAddress(preset)} className="underline cursor-pointer">
                  套用模板地址
                </button>
              )}
            </div>
            <input
              ref={urlInputRef}
              id="provider-base-url"
              aria-label="API 地址"
              autoCorrect="off"
              autoCapitalize="none"
              spellCheck={false}
              enterKeyHint="next"
              value={baseUrl}
              onChange={event => changeAddress(event.target.value)}
              onBlur={handleUrlBlur}
              placeholder="https://api.deepseek.com 或任意中转站域名 /v1 地址"
              className={`${fieldClass} font-mono`}
              style={fieldStyle}
            />
            {endpointPreview && (
              <p className="text-[11px] font-mono truncate" style={muted} title={endpointPreview}>
                请求预览：{endpointPreview}
              </p>
            )}
            {autoCleanNotice && <p className="text-[11px]" role="status" style={muted}>{autoCleanNotice}</p>}
            {currentProvider && !sameAddress && <p className="text-[11px]">地址已更改，不会复用旧地址密钥。</p>}
          </div>

          <div className="space-y-1.5">
            <label htmlFor="provider-api-key" style={muted}>API 密钥 (API Key)</label>
            <div className="h-9 px-3 rounded-lg border flex items-center gap-2" style={fieldStyle}>
              <input
                ref={keyInputRef}
                id="provider-api-key"
                type={showApiKey ? 'text' : 'password'}
                aria-label="API 密钥"
                aria-describedby="provider-key-storage"
                autoComplete="off"
                autoCorrect="off"
                autoCapitalize="none"
                spellCheck={false}
                enterKeyHint="done"
                value={apiKey}
                onChange={event => { resetProbe(); setClearKey(false); setApiKey(event.target.value); }}
                placeholder={keyPlaceholder}
                className="flex-1 min-w-0 bg-transparent outline-none font-mono"
              />
              <button
                type="button"
                aria-label={showApiKey ? '隐藏密钥' : '显示密钥'}
                aria-pressed={showApiKey}
                onClick={() => setShowApiKey(v => !v)}
                className="cursor-pointer p-1"
                style={muted}
              >
                {showApiKey ? <EyeOff size={14} aria-hidden="true" /> : <Eye size={14} aria-hidden="true" />}
              </button>
            </div>
            <p id="provider-key-storage" className="text-[11px] leading-relaxed" style={muted}>
              保存后，密钥以明文存入后端 SQLite 数据库（默认 <code>backend/data/memorychat.db</code>），不写入浏览器存储。请保管好数据库及备份。
            </p>
          </div>

          <section aria-label="模型选择" className="rounded-xl border p-3 space-y-2.5" style={{ borderColor: 'var(--mc-border)', background: 'var(--mc-sidebar)' }}>
            <div className="flex flex-wrap items-center justify-between gap-2">
              <div className="flex items-center gap-2 min-w-0">
                <span className="font-semibold">模型选择</span>
                {activeModels.length > 0 && (
                  <span className="text-[11px]" style={muted}>已选 {activeModels.length} 个</span>
                )}
              </div>
              <div className="flex items-center gap-1.5">
                <button
                  type="button"
                  disabled={!baseUrl.trim() || Boolean(testing)}
                  onClick={() => void handleTest('models')}
                  className={smallButton}
                  style={fieldStyle}
                >
                  <RefreshCw size={12} aria-hidden="true" />
                  {testing === 'models' ? '获取中…' : '获取模型'}
                </button>
                <button
                  type="button"
                  disabled={!baseUrl.trim() || !activeModels.length || Boolean(testing)}
                  onClick={() => void handleTest('chat')}
                  className={smallButton}
                  style={fieldStyle}
                >
                  {testing === 'chat' ? '实测中…' : '实测回复'}
                </button>
              </div>
            </div>

            {activeModels.length > 0 ? (
              <div className="space-y-1.5">
                <div className="flex flex-wrap items-center gap-1.5" aria-label="已选用模型列表">
                  {activeModels.map(model => (
                    <span key={model} className="inline-flex items-center gap-1 px-2 py-0.5 rounded-md border font-mono text-[11px]" style={fieldStyle}>
                      {model}
                      <button
                        type="button"
                        aria-label={`移除模型 ${model}`}
                        onClick={() => changeModels(activeModels.filter(m => m !== model).join(', '))}
                        className="cursor-pointer"
                        style={muted}
                      >
                        <X size={11} aria-hidden="true" />
                      </button>
                    </span>
                  ))}
                  <button
                    type="button"
                    onClick={() => changeModels('')}
                    className="text-[11px] underline cursor-pointer ml-1"
                    style={muted}
                  >
                    清空
                  </button>
                </div>
                {isDemoPlaceholder && (
                  <p className="text-[11px] font-medium">
                    当前仍是示例占位模型，请点右上角「获取模型」拉取并勾选真实模型。
                  </p>
                )}
              </div>
            ) : (
              !discoveredModels.length && (
                <p className="text-[11px]" style={muted}>
                  尚未选择模型：点「获取模型」挑选，或直接点「连接并保存」自动拉取前 3 个。
                </p>
              )
            )}

            {discoveredModels.length > 0 && (
              <div className="space-y-2 pt-2 border-t" style={{ borderColor: 'var(--mc-border)' }}>
                <div className="flex flex-wrap items-center justify-between gap-2">
                  <span className="text-[11px]" style={muted}>已获取 {discoveredModels.length} 个模型（点击勾选启用）</span>
                  <button
                    type="button"
                    onClick={() => changeModels(discoveredModels.slice(0, 3).join(', '))}
                    className="text-[11px] underline cursor-pointer"
                  >
                    一键填入前 3 个
                  </button>
                </div>

                {discoveredModels.length > 6 && (
                  <div className="h-8 px-2.5 rounded-lg border flex items-center gap-1.5" style={fieldStyle}>
                    <Search size={12} aria-hidden="true" style={muted} />
                    <input
                      aria-label="搜索候选模型"
                      value={modelQuery}
                      onChange={event => setModelQuery(event.target.value)}
                      placeholder="搜索模型 ID，如 gpt-4o / claude / deepseek…"
                      className="flex-1 min-w-0 bg-transparent outline-none font-mono text-[11px]"
                    />
                    {modelQuery && (
                      <button type="button" aria-label="清空模型搜索" onClick={() => setModelQuery('')} className="cursor-pointer" style={muted}>
                        <X size={11} aria-hidden="true" />
                      </button>
                    )}
                  </div>
                )}

                <div className="flex flex-wrap gap-1.5 max-h-44 overflow-y-auto">
                  {filteredDiscovered.length === 0 ? (
                    <p className="text-[11px] py-2" style={muted}>没有匹配的模型</p>
                  ) : filteredDiscovered.map(model => {
                    const selected = activeModels.includes(model);
                    return (
                      <button
                        key={model}
                        type="button"
                        aria-pressed={selected}
                        className="inline-flex items-center gap-1 px-2 py-1 rounded-md border font-mono text-[11px] cursor-pointer transition-colors"
                        style={selected
                          ? { background: 'var(--mc-primary)', color: 'var(--mc-primary-fg)', borderColor: 'var(--mc-primary)' }
                          : fieldStyle}
                        onClick={() => toggleDiscoveredModel(model)}
                      >
                        {selected ? <Check size={11} aria-hidden="true" /> : <Plus size={11} aria-hidden="true" />}
                        {model}
                      </button>
                    );
                  })}
                </div>
              </div>
            )}
          </section>

          {manualFallbackOpen && (
            <div className="rounded-xl border p-3 space-y-2" style={{ borderColor: 'var(--mc-border)', background: 'var(--mc-sidebar)' }}>
              <label htmlFor="provider-manual-model" className="block font-medium">
                未能自动获取模型列表，请手动填写一个模型 ID
              </label>
              <div className="flex flex-wrap items-center gap-2">
                <input
                  ref={manualModelRef}
                  id="provider-manual-model"
                  aria-label="手动填写模型 ID"
                  autoCorrect="off"
                  autoCapitalize="none"
                  spellCheck={false}
                  value={modelsText}
                  onChange={event => changeModels(event.target.value)}
                  placeholder="例如 deepseek-chat、gpt-4o-mini"
                  className="flex-1 min-w-[180px] h-8 px-2.5 rounded-lg border font-mono outline-none"
                  style={fieldStyle}
                />
                {matchedOrSelectedPreset?.default_models[0] && (
                  <button
                    type="button"
                    onClick={() => changeModels(matchedOrSelectedPreset.default_models[0])}
                    className={`${smallButton} font-mono`}
                    style={fieldStyle}
                  >
                    填入 {matchedOrSelectedPreset.default_models[0]}
                  </button>
                )}
              </div>
            </div>
          )}

          <details className="mc-fold rounded-xl border px-3.5 py-2.5" style={{ borderColor: 'var(--mc-border)', background: 'var(--mc-sidebar)' }}>
            <summary className="text-xs font-medium">
              <span>高级选项（名称、协议、手动填 ID）</span>
              <span className="ml-auto text-[11px] font-normal" style={muted}>
                {name.trim() || '自动命名'} · {protocol}
              </span>
            </summary>

            <div className="pt-3 mt-2.5 border-t space-y-3" style={{ borderColor: 'var(--mc-border)' }}>
              <div className="grid grid-cols-1 sm:grid-cols-2 gap-3">
                <label className="block space-y-1">
                  <span style={muted}>服务商名称（留空自动命名）</span>
                  <input
                    aria-label="服务商名称"
                    value={name}
                    onChange={event => { setName(event.target.value); setNameTouched(Boolean(event.target.value.trim())); }}
                    placeholder="自动按平台或域名生成"
                    className="w-full h-8 px-2.5 rounded-lg border outline-none"
                    style={fieldStyle}
                  />
                </label>

                <label className="block space-y-1">
                  <span style={muted}>协议类型</span>
                  <div className="relative">
                    <select
                      aria-label="协议类型"
                      value={protocol}
                      onChange={event => { setProtocol(event.target.value as ProviderProtocol); setProtocolTouched(true); }}
                      className="mc-select w-full h-8 pl-2.5 pr-8 rounded-lg border outline-none cursor-pointer"
                      style={fieldStyle}
                    >
                      <option value="openai">OpenAI 兼容</option>
                      <option value="deepseek">DeepSeek</option>
                      <option value="gemini">Gemini</option>
                      <option value="ollama">Ollama</option>
                    </select>
                    <ChevronDown size={14} aria-hidden="true" className="pointer-events-none absolute right-2.5 top-1/2 -translate-y-1/2" style={muted} />
                  </div>
                </label>
              </div>

              <div className="space-y-1">
                <label htmlFor="provider-models-input" style={muted}>可用模型 ID（英文逗号分隔，可手动编辑）</label>
                <input
                  id="provider-models-input"
                  aria-label="可用模型 ID"
                  autoCorrect="off"
                  autoCapitalize="none"
                  spellCheck={false}
                  value={modelsText}
                  onChange={event => changeModels(event.target.value)}
                  placeholder="留空则在保存时自动拉取；也可手填如 deepseek-chat"
                  className="w-full h-8 px-2.5 rounded-lg border font-mono outline-none"
                  style={fieldStyle}
                />
              </div>

              <div className="flex flex-wrap items-center justify-between gap-2 pt-2 border-t" style={{ borderColor: 'var(--mc-border)' }}>
                <label className="flex items-center gap-2 cursor-pointer">
                  <input
                    type="checkbox"
                    checked={enabled}
                    onChange={event => {
                      setEnabled(event.target.checked);
                      if (!event.target.checked) setUseForChat(false);
                    }}
                  />
                  <span>启用此服务商</span>
                </label>

                {currentProvider?.has_key && (
                  <div className="flex flex-wrap items-center gap-2">
                    <button type="button" onClick={toggleClearKey} className="underline cursor-pointer">
                      {clearKey ? '撤销清除密钥' : '清除已存密钥'}
                    </button>
                    {clearKey && <small>保存后将清除已存密钥。</small>}
                  </div>
                )}
              </div>
            </div>
          </details>
        </fieldset>
      </div>

      <div className="mc-settings-actions shrink-0 border-t px-5 py-3 space-y-2" style={{ borderColor: 'var(--mc-border)' }}>
        {statusMsg && <p role="status" className="text-xs break-words leading-relaxed">{statusMsg}</p>}
        <div className="flex flex-wrap items-center justify-between gap-3">
          <label className="flex items-center gap-2 cursor-pointer min-w-0">
            <input
              type="checkbox"
              checked={useForChat && canBind}
              disabled={!canBind || saving}
              onChange={event => setUseForChat(event.target.checked)}
            />
            <span className="truncate">保存后用于当前对话{previewChatModel ? `：${previewChatModel}` : ''}</span>
          </label>
          <button
            type="submit"
            disabled={saving}
            className="h-9 px-4 rounded-lg font-medium cursor-pointer shrink-0 disabled:opacity-45"
            style={{ background: 'var(--mc-primary)', color: 'var(--mc-primary-fg)' }}
          >
            {saving
              ? (activeModels.length ? '正在保存…' : '正在连接…')
              : (activeModels.length ? '保存配置' : '连接并保存')}
          </button>
        </div>
      </div>
    </form>
  );
}
