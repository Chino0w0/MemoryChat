import type {
  ChatMessage,
  ChatStreamHandlers,
  ChatStreamParams,
  Conversation,
  ContextReference,
  EpisodeItem,
  GateTraceEvent,
  HealthResponse,
  MemoryItem,
  MessageAttachment,
  MemoryLayer,
  ModelProvider,
  NoteSection,
  NoteSuggestion,
  PresetInfo,
  ProviderPreset,
  ProviderTestPayload,
  ProviderTestResult,
  ProviderUpsertPayload,
  SessionSummary,
  SkillMeta,
  SpaceDocument,
  SpaceInfo,
  SpaceNotebook,
  ToolCallEvent,
} from './types';

// 区分服务端明确拒绝和连接丢失：后者无法证明服务端没有保存。
export class ChatRejected extends Error {
  constructor(message: string, readonly ids?: { user?: string; assistant?: string; turn?: string }) { super(message); }
}

export function isAbortError(err: unknown): boolean {
  if (!err || typeof err !== 'object') return false;
  return 'name' in err && (err as { name?: string }).name === 'AbortError';
}

function extractErrorMessage(errBody: unknown, fallback: string): string {
  if (errBody && typeof errBody === 'object' && 'detail' in errBody) {
    const detail = (errBody as { detail?: unknown }).detail;
    if (typeof detail === 'string' && detail.trim()) return detail;
    if (Array.isArray(detail)) {
      const joined = detail
        .map((item) =>
          item && typeof item === 'object' && 'msg' in item ? String((item as { msg: unknown }).msg) : '',
        )
        .filter(Boolean)
        .join('; ');
      if (joined) return joined;
    }
  }
  return fallback;
}

async function request<T>(url: string, init?: RequestInit): Promise<T> {
  const res = await fetch(url, {
    headers: { 'Content-Type': 'application/json', ...(init?.headers || {}) },
    ...init,
  });
  if (!res.ok) {
    const errBody = await res.json().catch(() => ({}));
    throw new Error(extractErrorMessage(errBody, `HTTP ${res.status}`));
  }
  return res.json() as Promise<T>;
}

async function requestText(url: string, init?: RequestInit): Promise<string> {
  const res = await fetch(url, { ...init });
  if (!res.ok) {
    const errBody = await res.json().catch(() => ({}));
    throw new Error(extractErrorMessage(errBody, `HTTP ${res.status}`));
  }
  return res.text();
}

function normalizeToolCall(raw: Record<string, unknown>, seq: number): ToolCallEvent {
  return {
    call_id: String(raw.call_id || raw.id || `tc_${seq}`),
    name: String(raw.name || raw.tool || 'tool'),
    status: String(raw.status || 'done'),
    arguments: raw.arguments as Record<string, unknown> | string | undefined,
    result: typeof raw.result === 'string' ? raw.result : undefined,
  };
}

function asRecord(value: unknown): Record<string, unknown> | undefined {
  return value && typeof value === 'object' && !Array.isArray(value) ? value as Record<string, unknown> : undefined;
}

async function postProvider<T>(url: '/api/providers' | '/api/providers/test', payload: ProviderUpsertPayload | ProviderTestPayload) {
  try {
    // 浏览器只把用户刚填的密钥交给同源后端，不跟随会重发请求体的重定向。
    return await request<T>(url, { method: 'POST', body: JSON.stringify(payload), mode: 'same-origin', redirect: 'error', cache: 'no-store' });
  } catch (err) {
    const key = payload.api_key.trim();
    if (key && err instanceof Error && err.message.includes(key)) throw new Error('服务端返回了包含密钥的错误信息，已隐藏。');
    throw err;
  }
}

export async function downloadBackup(): Promise<string> {
  let response: Response;
  try {
    response = await fetch('/api/backup/export', { cache: 'no-store' });
  } catch {
    throw new Error('备份下载失败，请检查网络连接后重试。');
  }
  if (!response.ok) throw new Error(`备份导出失败（HTTP ${response.status}）。`);

  const disposition = response.headers.get('Content-Disposition') || '';
  const encoded = disposition.match(/filename\*=UTF-8''([^;]+)/i)?.[1];
  const plain = disposition.match(/filename="([^"]+)"/i)?.[1] || disposition.match(/filename=([^;]+)/i)?.[1];
  const filename = encoded ? decodeURIComponent(encoded) : (plain || 'memorychat-backup.zip');
  const blob = await response.blob();
  const url = URL.createObjectURL(blob);
  try {
    const anchor = document.createElement('a');
    anchor.href = url;
    anchor.download = filename;
    anchor.click();
  } finally {
    URL.revokeObjectURL(url);
  }
  return filename;
}
export const api = {
  downloadBackup,
  getHealth: () => request<HealthResponse>('/api/health'),
  getProviders: () => request<ModelProvider[]>('/api/providers'),
  getProviderPresets: () => request<ProviderPreset[]>('/api/providers/presets'),
  saveProvider: (payload: ProviderUpsertPayload) =>
    postProvider<ModelProvider>('/api/providers', payload),
  testProvider: async (payload: ProviderTestPayload) => {
    const res = await postProvider<ProviderTestResult>('/api/providers/test', payload);
    const key = payload.api_key.trim();
    const models = payload.probe_mode === 'chat' && res.models === undefined ? [] : res.models;
    if (!Array.isArray(models) || models.some(m => typeof m !== 'string' || (key && m.includes(key)))) {
      throw new Error('服务商返回了无效的模型列表，已忽略。');
    }
    return { ok: res.ok, models };
  },
  deleteProvider: (id: string) => request<{ deleted: boolean }>(`/api/providers/${encodeURIComponent(id)}`, { method: 'DELETE' }),

  getConversations: (spaceId?: string) =>
    request<Conversation[]>(`/api/conversations${spaceId ? `?space_id=${encodeURIComponent(spaceId)}` : ''}`),
  createConversation: (payload: Partial<Conversation> = {}) =>
    request<Conversation>('/api/conversations', { method: 'POST', body: JSON.stringify(payload) }),
  patchConversation: (id: string, payload: Partial<Conversation>) =>
    request<Conversation>(`/api/conversations/${encodeURIComponent(id)}`, {
      method: 'PATCH',
      body: JSON.stringify(payload),
    }),
  deleteConversation: (id: string) =>
    request<{ deleted: boolean }>(`/api/conversations/${encodeURIComponent(id)}`, { method: 'DELETE' }),
  getMessages: (convId: string) =>
    request<ChatMessage[]>(`/api/conversations/${encodeURIComponent(convId)}/messages`),
  deleteMessage: (
    convId: string,
    messageId: string,
    options?: { includeFollowing?: boolean; keepAttachments?: boolean },
  ) => {
    const query = new URLSearchParams();
    if (options?.includeFollowing) query.set('include_following', 'true');
    if (options?.keepAttachments) query.set('keep_attachments', 'true');
    const suffix = query.toString() ? `?${query.toString()}` : '';
    return request<{ deleted_ids: string[]; preserved_attachment_ids: string[] }>(
      `/api/conversations/${encodeURIComponent(convId)}/messages/${encodeURIComponent(messageId)}${suffix}`,
      { method: 'DELETE' },
    );
  },
  uploadAttachment: (payload: { filename: string; mime_type: string; data_base64: string; width: number; height: number; conversation_id?: string }) =>
    request<MessageAttachment>('/api/attachments', { method: 'POST', body: JSON.stringify(payload) }),
  deleteAttachment: (attId: string) =>
    request<{ deleted: boolean }>(`/api/attachments/${encodeURIComponent(attId)}`, { method: 'DELETE' }),

  getSpaces: () => request<SpaceInfo[]>('/api/spaces'),
  createSpace: (payload: { name: string; description?: string; allow_cross_session_recall?: boolean }) =>
    request<SpaceInfo>('/api/spaces', { method: 'POST', body: JSON.stringify(payload) }),
  patchSpace: (spaceId: string, payload: Partial<SpaceInfo>) =>
    request<SpaceInfo>(`/api/spaces/${encodeURIComponent(spaceId)}`, { method: 'PATCH', body: JSON.stringify(payload) }),
  getPresets: (spaceId?: string) =>
    request<PresetInfo[]>(`/api/presets${spaceId ? `?space_id=${encodeURIComponent(spaceId)}` : ''}`),
  createPreset: (payload: { name: string; space_id: string; system_style?: string; default_memory_enabled?: boolean }) =>
    request<PresetInfo>('/api/presets', { method: 'POST', body: JSON.stringify(payload) }),

  patchPreset: (presetId: string, payload: Pick<Partial<PresetInfo>, 'name' | 'system_style' | 'default_memory_enabled'>) =>
    request<PresetInfo>(`/api/presets/${encodeURIComponent(presetId)}`, { method: 'PATCH', body: JSON.stringify(payload) }),
  deletePreset: (presetId: string) =>
    request<{ deleted: boolean }>(`/api/presets/${encodeURIComponent(presetId)}`, { method: 'DELETE' }),

  getSpaceNotes: (spaceId: string) =>
    request<SpaceNotebook>(`/api/spaces/${encodeURIComponent(spaceId)}/notes`),
  createNoteSection: (spaceId: string, payload: { heading?: string; content: string; is_pinned?: boolean }) =>
    request<NoteSection>(`/api/spaces/${encodeURIComponent(spaceId)}/notes`, { method: 'POST', body: JSON.stringify(payload) }),
  updateNoteSection: (spaceId: string, sectionId: string, payload: { heading?: string; content?: string; is_pinned?: boolean; sort_order?: number; expected_version?: number }) =>
    request<NoteSection>(`/api/spaces/${encodeURIComponent(spaceId)}/notes/${encodeURIComponent(sectionId)}`, { method: 'PATCH', body: JSON.stringify(payload) }),
  undoNoteSection: (spaceId: string, sectionId: string, expectedVersion?: number) =>
    request<NoteSection>(`/api/spaces/${encodeURIComponent(spaceId)}/notes/${encodeURIComponent(sectionId)}/undo`, {
      method: 'POST',
      body: JSON.stringify(expectedVersion === undefined ? {} : { expected_version: expectedVersion }),
    }),
  archiveNoteSection: (spaceId: string, sectionId: string) =>
    request<NoteSection>(`/api/spaces/${encodeURIComponent(spaceId)}/notes/${encodeURIComponent(sectionId)}`, { method: 'DELETE' }),
  exportNotes: (spaceId: string) =>
    requestText(`/api/spaces/${encodeURIComponent(spaceId)}/notes/export`),

  getSuggestions: (spaceId: string, status: 'pending' | 'accepted' | 'rejected' | 'stale' = 'pending') => {
    const suffix = status === 'pending' ? '' : `?status=${encodeURIComponent(status)}`;
    return request<NoteSuggestion[]>(`/api/spaces/${encodeURIComponent(spaceId)}/suggestions${suffix}`);
  },
  acceptSuggestion: (spaceId: string, suggestionId: string) =>
    request<{ suggestion: NoteSuggestion; section: NoteSection }>(`/api/spaces/${encodeURIComponent(spaceId)}/suggestions/${encodeURIComponent(suggestionId)}/accept`, { method: 'POST', body: '{}' }),
  rejectSuggestion: (spaceId: string, suggestionId: string) =>
    request<NoteSuggestion>(`/api/spaces/${encodeURIComponent(spaceId)}/suggestions/${encodeURIComponent(suggestionId)}/reject`, { method: 'POST', body: '{}' }),

  getEpisodes: (spaceId: string, options: { q?: string; conversationId?: string; limit?: number } = {}) => {
    const params = new URLSearchParams();
    if (options.q?.trim()) params.set('q', options.q.trim());
    if (options.conversationId) params.set('conversation_id', options.conversationId);
    if (options.limit !== undefined) params.set('limit', String(options.limit));
    const suffix = params.toString();
    return request<EpisodeItem[]>(`/api/spaces/${encodeURIComponent(spaceId)}/episodes${suffix ? `?${suffix}` : ''}`);
  },
  retryEpisode: (spaceId: string, episodeId: string) =>
    request<EpisodeItem>(`/api/spaces/${encodeURIComponent(spaceId)}/episodes/${encodeURIComponent(episodeId)}/retry`, { method: 'POST', body: '{}' }),
  retractEpisode: (spaceId: string, episodeId: string) =>
    request<{ deleted: boolean }>(`/api/spaces/${encodeURIComponent(spaceId)}/episodes/${encodeURIComponent(episodeId)}`, { method: 'DELETE' }),
  organizeSpace: (spaceId: string) =>
    request<{ queued: number }>(`/api/spaces/${encodeURIComponent(spaceId)}/organize`, { method: 'POST', body: '{}' }),

  getDocuments: (spaceId: string) =>
    request<SpaceDocument[]>(`/api/spaces/${encodeURIComponent(spaceId)}/documents`),
  importDocument: (spaceId: string, payload: { filename: string; content: string }) =>
    request<SpaceDocument>(`/api/spaces/${encodeURIComponent(spaceId)}/documents`, { method: 'POST', body: JSON.stringify(payload) }),
  setDocumentEnabled: (spaceId: string, docId: string, isEnabled: boolean) =>
    request<SpaceDocument>(`/api/spaces/${encodeURIComponent(spaceId)}/documents/${encodeURIComponent(docId)}`, { method: 'PATCH', body: JSON.stringify({ is_enabled: isEnabled }) }),
  deleteDocument: (spaceId: string, docId: string) =>
    request<{ deleted: boolean }>(`/api/spaces/${encodeURIComponent(spaceId)}/documents/${encodeURIComponent(docId)}`, { method: 'DELETE' }),

  // Method aliases keep the public API easy to consume for both section and notebook language.
  getNotes: (spaceId: string) => api.getSpaceNotes(spaceId),
  createNote: (spaceId: string, payload: { heading?: string; content: string; is_pinned?: boolean }) => api.createNoteSection(spaceId, payload),
  updateNote: (spaceId: string, sectionId: string, payload: { heading?: string; content?: string; is_pinned?: boolean; sort_order?: number; expected_version?: number }) => api.updateNoteSection(spaceId, sectionId, payload),
  undoNote: (spaceId: string, sectionId: string, expectedVersion?: number) => api.undoNoteSection(spaceId, sectionId, expectedVersion),
  deleteNote: (spaceId: string, sectionId: string) => api.archiveNoteSection(spaceId, sectionId),
  deleteEpisode: (spaceId: string, episodeId: string) => api.retractEpisode(spaceId, episodeId),
  toggleDocument: (spaceId: string, docId: string, isEnabled: boolean) => api.setDocumentEnabled(spaceId, docId, isEnabled),

  getMemories: () => request<MemoryItem[]>('/api/memories'),
  createMemory: (payload: { layer: MemoryLayer; category: string; content: string; is_pinned?: boolean }) =>
    request<MemoryItem>('/api/memories', { method: 'POST', body: JSON.stringify(payload) }),
  patchMemory: (id: string, payload: Partial<MemoryItem>) =>
    request<MemoryItem>(`/api/memories/${encodeURIComponent(id)}`, {
      method: 'PATCH',
      body: JSON.stringify(payload),
    }),
  deleteMemory: (id: string) =>
    request<MemoryItem>(`/api/memories/${encodeURIComponent(id)}`, { method: 'DELETE' }),
  undoMemory: (id: string) =>
    request<MemoryItem>(`/api/memories/${encodeURIComponent(id)}/undo`, { method: 'POST' }),

  getSummaries: () => request<SessionSummary[]>('/api/summaries'),
  getSkills: () => request<SkillMeta[]>('/api/skills'),

  async streamChat(
    params: ChatStreamParams,
    handlers: ChatStreamHandlers,
    signal?: AbortSignal,
  ): Promise<void> {
    if (signal?.aborted) {
      throw new DOMException('The operation was aborted.', 'AbortError');
    }

    const res = await fetch('/api/chat/stream', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(params),
      signal,
    });

    if (!res.ok || !res.body) {
      const errBody = await res.json().catch(() => ({}));
      throw new ChatRejected(extractErrorMessage(errBody, `Stream HTTP ${res.status}`));
    }

    const reader = res.body.getReader();
    const decoder = new TextDecoder();
    let buffer = '';
    let toolSeq = 0;
    let saved = false;
    let turnId: string | undefined, sourceId: string | undefined, assistantId: string | undefined;

    const onAbort = () => {
      void reader.cancel().catch(() => {});
    };
    signal?.addEventListener('abort', onAbort, { once: true });

    const dispatchFrame = (rawBlock: string) => {
      let eventName = 'message';
      const dataLines: string[] = [];
      for (const line of rawBlock.split('\n')) {
        if (line.startsWith('event:')) eventName = line.slice(6).trim();
        else if (line.startsWith('data:')) dataLines.push(line.slice(5).trim());
      }
      const dataText = dataLines.join('\n');
      if (!dataText) return;

      const parsed = JSON.parse(dataText) as Record<string, unknown>;
      // 一个 HTTP 流只代表一个轮次。带身份的迟到/错配帧不能借用当前气泡。
      const tid = typeof parsed.turn_id === 'string' ? parsed.turn_id : undefined;
      const uid = typeof parsed.source_message_id === 'string' ? parsed.source_message_id : undefined;
      const aid = typeof parsed.message_id === 'string' ? parsed.message_id : undefined;
      if ((turnId && tid && turnId !== tid) || (sourceId && uid && sourceId !== uid) || (assistantId && aid && assistantId !== aid)) return;
      turnId ??= tid; sourceId ??= uid; assistantId ??= aid;
      if (eventName === 'error') {
        throw new ChatRejected(typeof parsed.message === 'string' ? parsed.message : '对话生成失败', { user: uid, assistant: aid, turn: tid });
      } else if (eventName === 'memory_error') {
        handlers.onMemoryError({ stage: String(parsed.stage || ''), message: typeof parsed.message === 'string' ? parsed.message : '稍后再试' });
      } else if (eventName === 'summary_updated') {
        const summary = parsed.summary as Partial<SessionSummary> | undefined;
        handlers.onSummaryUpdated(summary && typeof summary.id === 'string' && summary.conversation_id === params.conversation_id &&
          typeof summary.summary_text === 'string' ? { ...summary, key_topics: summary.key_topics || [] } as SessionSummary : undefined);
      } else if (eventName === 'memory_context') {
        const items = Array.isArray(parsed.items) ? parsed.items as ContextReference[] : [];
        const info = {
          retrieval_mode: typeof parsed.retrieval_mode === 'string' ? parsed.retrieval_mode : undefined,
          retrieval_latency_ms: typeof parsed.retrieval_latency_ms === 'number' && Number.isFinite(parsed.retrieval_latency_ms) ? parsed.retrieval_latency_ms : undefined,
          space_id: typeof parsed.space_id === 'string' ? parsed.space_id : undefined,
        };
        if (info.retrieval_mode !== undefined || info.retrieval_latency_ms !== undefined || info.space_id !== undefined) handlers.onContext(items, info);
        else handlers.onContext(items);
      } else if (eventName === 'tool_call') {
        toolSeq += 1;
        handlers.onToolCall?.(normalizeToolCall(parsed, toolSeq));
      } else if (eventName === 'reasoning_delta') {
        handlers.onReasoningDelta?.(typeof parsed.delta === 'string' ? parsed.delta : '');
      } else if (eventName === 'text_delta') {
        handlers.onDelta(typeof parsed.delta === 'string' ? parsed.delta : '');
      } else if (eventName === 'memory_updated') {
        handlers.onMemoryUpdated(parsed as unknown as Parameters<ChatStreamHandlers['onMemoryUpdated']>[0]);
      } else if (eventName === 'gate_trace') {
        const trace = asRecord(parsed.gate_trace) || asRecord(parsed.trace) || parsed;
        handlers.onGateTrace?.(trace as unknown as GateTraceEvent);
      } else if (eventName === 'episode_updated') {
        const episode = asRecord(parsed.episode) || asRecord(parsed.updated_episode) || parsed;
        if (typeof episode.id === 'string') handlers.onEpisodeUpdated?.(episode as unknown as EpisodeItem);
      } else if (eventName === 'suggestion_created') {
        const suggestion = asRecord(parsed.suggestion) || asRecord(parsed.note_suggestion) || parsed;
        if (typeof suggestion.id === 'string') handlers.onSuggestionCreated?.(suggestion as unknown as NoteSuggestion);
      } else if (eventName === 'note_updated') {
        const note = asRecord(parsed.note) || asRecord(parsed.note_section) || asRecord(parsed.section) || parsed;
        if (typeof note.id === 'string') handlers.onNoteUpdated?.(note as unknown as NoteSection);
      } else if (eventName === 'done') {
        saved = true;
        handlers.onDone({
          message_id: typeof parsed.message_id === 'string' ? parsed.message_id : undefined,
          source_message_id: typeof parsed.source_message_id === 'string' ? parsed.source_message_id : undefined,
          turn_id: typeof parsed.turn_id === 'string' ? parsed.turn_id : undefined,
          model: typeof parsed.model === 'string' ? parsed.model : undefined,
        });
      }
    };

    try {
      while (true) {
        if (signal?.aborted) {
          throw new DOMException('The operation was aborted.', 'AbortError');
        }
        const { value, done } = await reader.read();
        if (signal?.aborted) {
          throw new DOMException('The operation was aborted.', 'AbortError');
        }
        if (done) break;

        buffer = (buffer + decoder.decode(value, { stream: true })).replace(/\r\n/g, '\n');

        let boundary = buffer.indexOf('\n\n');
        while (boundary !== -1) {
          const rawBlock = buffer.slice(0, boundary);
          buffer = buffer.slice(boundary + 2);
          if (rawBlock.trim()) {
            dispatchFrame(rawBlock);
          }
          boundary = buffer.indexOf('\n\n');
        }
      }

      buffer += decoder.decode().replace(/\r\n/g, '\n');
      if (buffer.trim() && !signal?.aborted) {
        dispatchFrame(buffer);
      }
      if (!saved) throw new Error('连接中断，未收到正文保存确认');
    } finally {
      void reader.cancel().catch(() => {});
      reader.releaseLock();
      signal?.removeEventListener('abort', onAbort);
    }
  },
};
