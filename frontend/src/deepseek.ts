import { normalizeBaseUrl } from './providerUrls';

// 预设仅填公开信息；用户自己在设置中提供密钥。
export const DEEPSEEK_PRESET = {
  name: 'DeepSeek', base_url: 'https://api.deepseek.com', model: 'deepseek-chat',
} as const;

export function isOfficialDeepSeek(baseUrl: string): boolean {
  try {
    const url = new URL(normalizeBaseUrl(baseUrl));
    return url.origin === DEEPSEEK_PRESET.base_url && ['', '/v1'].includes(url.pathname.replace(/\/+$/, ''))
      && !url.username && !url.password && !url.search && !url.hash;
  } catch { return false; }
}
