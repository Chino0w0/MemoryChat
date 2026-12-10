export function normalizeBaseUrl(raw: string): string {
  const trimmed = raw.trim();
  try {
    const url = new URL(trimmed);
    if (url.protocol !== 'http:' && url.protocol !== 'https:') return trimmed;
    url.hostname = url.hostname.toLowerCase().replace(/\.+$/, '');
    url.pathname = url.pathname.replace(/\/{2,}/g, '/').replace(/\/+$/, '');
    return url.href.replace(/^(https?:\/\/[^/]+)\/(?=[?#]|$)/, '$1');
  } catch {
    return trimmed;
  }
}

export function cleanCompletionsEndpoint(raw: string): { cleaned: string; changed: boolean; reason?: 'scheme' | 'completions' | 'both' } {
  const trimmed = raw.trim();
  if (!trimmed) return { cleaned: '', changed: false };
  let next = trimmed;
  let addedScheme = false;
  if (!/^[a-zA-Z][a-zA-Z0-9+.-]*:\/\//.test(next) && /^[a-zA-Z0-9.-]+(?::\d+)?(?:\/.*)?$/.test(next)) {
    const isLocal = /^(localhost|127\.0\.0\.1|\[::1\])(?::|\/|$)/i.test(next);
    next = `${isLocal ? 'http' : 'https'}://${next}`;
    addedScheme = true;
  }
  const stripped = next.replace(/\/+chat\/+completions\/*(?=[?#]|$)/i, '');
  const strippedCompletions = stripped !== next;
  const reason = addedScheme && strippedCompletions
    ? 'both'
    : strippedCompletions
      ? 'completions'
      : addedScheme
        ? 'scheme'
        : undefined;
  return { cleaned: stripped, changed: stripped !== trimmed, reason };
}

export function previewChatEndpoint(raw: string): string {
  const { cleaned } = cleanCompletionsEndpoint(raw);
  if (!/^https?:\/\//i.test(cleaned)) return '';
  try {
    const url = new URL(cleaned);
    const path = url.pathname.replace(/\/{2,}/g, '/').replace(/\/+$/, '');
    const origin = url.origin;
    if (!path) {
      return `${origin}/v1/chat/completions（裸域名将自动兼容 /v1）`;
    }
    return `${origin}${path}/chat/completions`;
  } catch {
    return '';
  }
}

export function inferProtocolFromUrl(url: string): 'openai' | 'deepseek' | 'gemini' | 'ollama' {
  const value = url.toLowerCase();
  if (value.includes('deepseek')) return 'deepseek';
  if (value.includes('generativelanguage.googleapis.com') || value.includes('gemini')) return 'gemini';
  if (value.includes('11434') || value.includes('ollama')) return 'ollama';
  return 'openai';
}

export function inferProviderNameFromUrl(url: string): string {
  try {
    const host = new URL(url.trim()).hostname.toLowerCase();
    if (host.includes('deepseek')) return 'DeepSeek';
    if (host.includes('openai')) return 'OpenAI 兼容';
    if (host.includes('googleapis') || host.includes('gemini')) return 'Gemini';
    if (host.includes('siliconflow')) return '硅基流动';
    if (host.includes('ollama') || host.includes('11434')) return 'Ollama';
    return host.replace(/^api\./, '') || '自定义服务商';
  } catch {
    return '自定义服务商';
  }
}

export const PROVIDER_PRESETS = [
  { id: 'deepseek', name: 'DeepSeek', protocol: 'deepseek' as const, base_url: 'https://api.deepseek.com', default_models: ['deepseek-chat'], requires_key: true },
  { id: 'openai', name: 'OpenAI 兼容', protocol: 'openai' as const, base_url: 'https://api.openai.com/v1', default_models: ['gpt-4o-mini'], requires_key: true },
  { id: 'gemini', name: 'Gemini', protocol: 'gemini' as const, base_url: 'https://generativelanguage.googleapis.com/v1beta/openai', default_models: ['gemini-2.5-flash'], requires_key: true },
  { id: 'siliconflow', name: '硅基流动', protocol: 'openai' as const, base_url: 'https://api.siliconflow.cn/v1', default_models: ['deepseek-ai/DeepSeek-V3'], requires_key: true },
  { id: 'ollama', name: 'Ollama', protocol: 'ollama' as const, base_url: 'http://127.0.0.1:11434/v1', default_models: ['qwen2.5:7b'], requires_key: false },
] as const;
