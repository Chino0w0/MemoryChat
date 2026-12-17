import type { StateCreator } from 'zustand';
import { api, ChatRejected, isAbortError } from '../../api';
import { ABOUT_ME_SPACE_ID, mergePersonas, resolveActivePersona } from '../../personas';
import { resolveActiveTone } from '../../tones';
import type { ChatMessage, Conversation, MessageAttachment, NoteSection, NoteSuggestion, PendingImageAttachment, ToolCallEvent } from '../../types';
import { revokePendingImages } from '../../utils/imageAttachment';
import { available, routeIssue } from '../modelRouting';
import type { ChatStore } from '../useChatStore';
import { describeError, narrow, type SpaceRuntime } from './spaceSlice';

function upsertToolCallList(existing: ToolCallEvent[] | undefined, incoming: ToolCallEvent): ToolCallEvent[] {
  const list = existing ? [...existing] : [];
  const idx = list.findIndex((t) => t.call_id === incoming.call_id);
  if (idx >= 0) {
    list[idx] = { ...list[idx], ...incoming };
    return list;
  }
  return [...list, incoming];
}

function upsertById<T extends { id: string }>(items: T[], incoming: T): T[] {
  return [incoming, ...items.filter(item => item.id !== incoming.id)];
}

export interface ConversationSlice {
  conversations: Conversation[];
  activeConvId: string | null;
  messages: ChatMessage[];
  activeSkills: string[];
  selectedProviderId: string;
  selectedModel: string;
  incognito: boolean;
  streaming: boolean;
  abortController: AbortController | null;
  setSelectedModel: (providerId: string, model: string) => Promise<void>;
  toggleIncognito: () => Promise<void>;
  toggleSkill: (skillName: string) => Promise<void>;
  selectConversation: (conv: Conversation) => Promise<void>;
  startNewConversation: () => Promise<void>;
  renameConversation: (convId: string, title: string) => Promise<void>;
  removeConversation: (convId: string) => Promise<void>;
  sendMessage: (
    content: string,
    accepted?: () => void,
    pendingImages?: PendingImageAttachment[],
    reuseAttachments?: MessageAttachment[],
  ) => Promise<void>;
  deleteMessage: (messageId: string) => Promise<void>;
  editAndResendMessage: (userMessageId: string, nextContent: string) => Promise<void>;
  regenerateFromAssistant: (assistantMessageId: string) => Promise<void>;
  retryMessage: (messageId: string) => Promise<void>;
  stopStreaming: () => void;
  undoAutoNoteUpdate: (note: NoteSection, messageId: string) => Promise<void>;
  reloadView: () => Promise<void>;
}

type Settings = Pick<Conversation, 'active_provider_id' | 'active_model' | 'memory_enabled' | 'active_skills'>;
type SettingsQueue = { confirmed: Partial<Settings>; patches: Partial<Settings>[]; tail: Promise<unknown> };

export function createConversationSlice(runtime: SpaceRuntime, set: Parameters<StateCreator<ChatStore>>[0], get: () => ChatStore) {
  let serial = 0;
  const queues = new Map<string, SettingsQueue>();
  const undoingNotes = new Set<string>();
  let mutatingMessages = false;
  // 发送前统一校验模型路由与人格排除维度，避免编辑重发时先删库后因校验失败中断。
  const prepareSendContext = (state: ChatStore) => {
    const spacesEnabled = state.health?.features?.spaces === true;
    const persona = resolveActivePersona(state.presets, state.activePersonaId, ABOUT_ME_SPACE_ID, state.builtinPersonaOverrides);
    const tone = resolveActiveTone(state.activeToneId, state.toneOverrides, state.customTones);
    const toneStyle = tone.prompt.trim() ? Array.from(tone.prompt.trim()).slice(0, 1500).join('') : '';
    const activeNotes = new Set(state.noteSections.filter(note => note.status === 'active').map(note => note.id));
    const configuredExclusions = state.excludedNoteIdsByPersona[persona.id] ?? [];
    const excludedNoteIds = spacesEnabled ? [...new Set(configuredExclusions)].filter(id => activeNotes.has(id)) : [];
    if (excludedNoteIds.length > 200) {
      state.setNotice('当前性格隐藏的维度超过 200 项上限，请先在「关于我.md」重新开启部分维度。');
      return null;
    }
    if (spacesEnabled && !state.incognito && configuredExclusions.length && !state.aboutMeNotesReady) {
      state.setNotice('「关于我.md」未读取完成，暂不能确认隐藏的维度。请稍后重试。');
      void state.refreshNotes().catch(() => {});
      return null;
    }
    const issue = routeIssue(state.providers, state.selectedProviderId, state.selectedModel, state.worker, state.incognito);
    if (issue) {
      set({ notice: issue, settingsOpen: true });
      return null;
    }
    return { spacesEnabled, persona, toneStyle, excludedNoteIds };
  };
  const syncRetractedMemory = () => {
    const currentState = get();
    if (currentState.health?.features?.spaces === true) {
      void currentState.refreshNotes().catch(() => {});
      void currentState.refreshEpisodes().catch(() => {});
    } else {
      void currentState.refreshMemories().catch(() => {});
    }
    if (currentState.drawerOpen) runtime.refreshHealth();
  };
  const newConversationBinding = (state: ChatStore) => {
    const persona = resolveActivePersona(state.presets, state.activePersonaId, ABOUT_ME_SPACE_ID, state.builtinPersonaOverrides);
    return {
      space_id: ABOUT_ME_SPACE_ID,
      preset_id: state.health?.features?.spaces === true && state.presets.some(p => p.id === persona.presetId && p.space_id === ABOUT_ME_SPACE_ID)
        ? persona.presetId ?? '' : '',
    };
  };

  const applySettings = (id: string | null, settings: Partial<Settings>) => set(s => ({
    ...(id === s.activeConvId ? {
      selectedProviderId: settings.active_provider_id ?? s.selectedProviderId,
      selectedModel: settings.active_model ?? s.selectedModel,
      incognito: settings.memory_enabled === undefined ? s.incognito : !settings.memory_enabled,
      activeSkills: settings.active_skills ?? s.activeSkills,
    } : {}),
    ...(id ? { conversations: s.conversations.map(c => c.id === id ? { ...c, ...settings } : c) } : {}),
  }));

  const patchSettings = async (patch: Partial<Settings>) => {
    const state = get(), id = state.activeConvId;
    if (!id) { applySettings(null, patch); return { ok: true } as const; }
    const saved = state.conversations.find(c => c.id === id);
    const previous: Settings = saved ?? {
      active_provider_id: state.selectedProviderId, active_model: state.selectedModel,
      memory_enabled: !state.incognito, active_skills: state.activeSkills,
    };
    const queue = queues.get(id) ?? { confirmed: {}, patches: [], tail: Promise.resolve() };
    // Keep a baseline for touched fields only, then replay newer optimistic writes on every result.
    for (const field of Object.keys(patch) as (keyof Settings)[]) {
      if (!(field in queue.confirmed)) Object.assign(queue.confirmed, { [field]: previous[field] });
    }
    queue.patches.push(patch);
    queues.set(id, queue);
    const task = queue.tail.then(async () => {
      let failure: { error: unknown } | undefined;
      try { await api.patchConversation(id, patch); Object.assign(queue.confirmed, patch); }
      catch (error) { failure = { error }; }
      queue.patches.shift();
      if (!queue.patches.length) queues.delete(id);
      applySettings(id, Object.assign({}, queue.confirmed, ...queue.patches));
      if (failure && get().activeConvId === id) runtime.fail('设置尚未保存：', failure.error);
      return failure ? { ok: false, error: failure.error } as const : { ok: true } as const;
    });
    queue.tail = task;
    applySettings(id, patch);
    return task;
  };

  const selectModel = async (id: string, model: string, skipIfConfirmed = false) => {
    const state = get();
    if (!available(state.providers, id, model)) return { ok: false, error: new Error('所选服务商或模型不可用。') } as const;
    const pendingRoute = state.activeConvId && queues.get(state.activeConvId)?.patches.some(patch => patch.active_provider_id !== undefined);
    if (skipIfConfirmed && !pendingRoute && id === state.selectedProviderId && model === state.selectedModel) return { ok: true } as const;
    return patchSettings({ active_provider_id: id, active_model: model });
  };

  const applySpaceEventCount = (spaceId: string, field: 'pending_suggestion_count' | 'note_count' | 'episode_count', delta: number) => {
    set(state => ({
      spaces: state.spaces.map(space => space.id === spaceId ? {
        ...space,
        [field]: Math.max(0, (space[field] ?? 0) + delta),
      } : space),
    }));
  };

  const slice: ConversationSlice = {
    conversations: [], activeConvId: null, messages: [], activeSkills: [], selectedProviderId: '',
    selectedModel: '', incognito: false, streaming: false, abortController: null,
    setSelectedModel: async (id, model) => { await selectModel(id, model); },
    toggleIncognito: async () => { await patchSettings({ memory_enabled: get().incognito }); },
    toggleSkill: async name => {
      const current = get().activeSkills;
      await patchSettings({ active_skills: current.includes(name) ? current.filter(s => s !== name) : [...current, name] });
    },
    selectConversation: async conv => {
      const epoch = runtime.exitView();
      const state = get();
      const personas = mergePersonas(state.presets, ABOUT_ME_SPACE_ID, state.builtinPersonaOverrides);
      const persona = personas.find(item => conv.preset_id ? item.presetId === conv.preset_id : state.health?.features?.spaces === true && conv.preset_id === '' && item.id === 'gentle-friend') ?? personas[0];
      set({ activeConvId: conv.id, incognito: !conv.memory_enabled, activeSkills: conv.active_skills || [],
        selectedProviderId: conv.active_provider_id, selectedModel: conv.active_model,
        activeSpaceId: conv.space_id || ABOUT_ME_SPACE_ID,
        activePresetId: conv.preset_id ?? '',
        activePersonaId: persona.id,
        ...(narrow() ? { sidebarOpen: false } : {}) });
      try {
        const messages = await api.getMessages(conv.id);
        if (runtime.view === epoch) set({ messages, loading: false });
      } catch (err) { if (epoch === runtime.view) set({ loading: false, loadFailed: true, notice: '读取聊天记录失败：' + describeError(err) }); }
    },
    reloadView: async () => {
      const conv = get().conversations.find(c => c.id === get().activeConvId);
      if (conv) await get().selectConversation(conv); else await get().bootstrap();
    },
    startNewConversation: async () => {
      const state = get(), epoch = runtime.exitView();
      set({ activeConvId: null, ...(narrow() ? { sidebarOpen: false } : {}) });
      try {
        const created = await api.createConversation({ title: '新对话', active_provider_id: state.selectedProviderId, active_model: state.selectedModel,
          memory_enabled: !state.incognito, active_skills: state.activeSkills, ...newConversationBinding(state) });
        set(s => ({ conversations: [created, ...s.conversations] }));
        if (epoch === runtime.view) set({ activeConvId: created.id, loading: false,
          activeSpaceId: ABOUT_ME_SPACE_ID,
          ...(created.preset_id !== undefined ? { activePresetId: created.preset_id } : {}) });
      } catch (err) { if (epoch === runtime.view) set({ loading: false, notice: '未能创建对话：' + describeError(err) }); }
    },
    renameConversation: async (id, title) => {
      if (!title.trim()) return;
      try { await api.patchConversation(id, { title: title.trim() });
        set(s => ({ conversations: s.conversations.map(c => c.id === id ? { ...c, title: title.trim() } : c) }));
      } catch (err) { runtime.fail('未能重命名：', err); }
    },
    removeConversation: async id => {
      try { await api.deleteConversation(id);
        if (get().activeConvId === id) { runtime.exitView(); set({ activeConvId: null, loading: false, activeSkills: [] }); }
        set(s => ({ conversations: s.conversations.filter(c => c.id !== id) }));
      } catch (err) { runtime.fail('未能删除会话：', err); }
    },
    stopStreaming: () => {
      get().abortController?.abort();
      set(s => ({ streaming: false, abortController: null, notice: '已停止接收。聊天记录以重新读取的结果为准。',
        messages: s.messages.map(m => m.streaming ? { ...m, streaming: false, reasoning_streaming: false, deliveryNote: '已停止接收' } : m) }));
    },
    undoAutoNoteUpdate: async (note, messageId) => {
      const state = get();
      if (state.health?.features?.spaces !== true || undoingNotes.has(note.id) ||
        !state.messages.find(m => m.id === messageId)?.note_updates?.some(item => item.note.id === note.id && item.note.version === note.version && !item.undone)) return;
      const markUndone = () => set(s => ({ messages: s.messages.map(m => m.id !== messageId ? m : {
        ...m, note_updates: m.note_updates?.map(item => item.note.id === note.id && item.note.version === note.version ? { ...item, undone: true } : item),
      }) }));
      undoingNotes.add(note.id);
      try {
        const sections = note.space_id === ABOUT_ME_SPACE_ID ? get().noteSections : (await api.getSpaceNotes(note.space_id)).sections;
        const live = sections.find(item => item.id === note.id && item.status === 'active');
        if (!live || live.version !== note.version || live.content !== note.content || (note.previous_content && !live.previous_content)) {
          get().setNotice('该小节已被你修改，请直接在「关于我.md」中编辑或删除。');
          markUndone();
          return;
        }
        if (!note.previous_content && note.version !== 1) {
          // A heading-only replacement can lack previous_content without being a new section.
          get().setNotice('这次更新没有可恢复的旧正文，请直接在笔记中编辑。');
          markUndone();
          return;
        }
        if (note.previous_content) await get().undoNoteSection(live);
        else if (note.space_id === ABOUT_ME_SPACE_ID) await get().archiveNoteSection(note.id);
        else await get().archiveNoteSection(note.id, note.space_id);
        markUndone();
      } catch (error) {
        runtime.fail('撤销失败：', error);
      } finally {
        undoingNotes.delete(note.id);
      }
    },
    deleteMessage: async messageId => {
      const state = get();
      const convId = state.activeConvId;
      if (!convId || state.streaming || state.loading || mutatingMessages) return;
      const target = state.messages.find(m => m.id === messageId);
      if (!target) return;
      if (target.id.startsWith('local-')) {
        set(s => ({ messages: s.messages.filter(m => m.id !== messageId) }));
        return;
      }
      mutatingMessages = true;
      try {
        const res = await api.deleteMessage(convId, messageId, { includeFollowing: false });
        const removed = new Set(res.deleted_ids);
        if (get().activeConvId === convId) {
          set(s => ({ messages: s.messages.filter(m => !removed.has(m.id)) }));
        }
        syncRetractedMemory();
      } catch (err) {
        runtime.fail('删除消息失败：', err);
      } finally {
        mutatingMessages = false;
      }
    },
    editAndResendMessage: async (userMessageId, nextContent) => {
      const state = get();
      const convId = state.activeConvId;
      if (!convId || state.streaming || state.loading || state.loadFailed || mutatingMessages) return;
      const idx = state.messages.findIndex(m => m.id === userMessageId && m.role === 'user');
      if (idx < 0) return;
      const target = state.messages[idx];
      const trimmed = nextContent.trim();
      const targetAttachments = target.attachments ?? [];
      if (!trimmed && targetAttachments.length === 0) return;
      if (!prepareSendContext(state)) return;
      if (target.id.startsWith('local-')) {
        set(s => ({ messages: s.messages.slice(0, idx) }));
        await get().sendMessage(trimmed, undefined, [], targetAttachments);
        return;
      }
      mutatingMessages = true;
      let preserved: MessageAttachment[] = [];
      let truncated = false;
      try {
        const res = await api.deleteMessage(convId, target.id, {
          includeFollowing: true,
          keepAttachments: targetAttachments.length > 0,
        });
        const removed = new Set(res.deleted_ids);
        if (get().activeConvId !== convId) return;
        set(s => ({ messages: s.messages.filter(m => !removed.has(m.id)) }));
        preserved = targetAttachments.filter(att => res.preserved_attachment_ids.includes(att.id));
        syncRetractedMemory();
        truncated = true;
      } catch (err) {
        runtime.fail('编辑重发失败：', err);
      } finally {
        mutatingMessages = false;
      }
      if (truncated && get().activeConvId === convId) {
        await get().sendMessage(trimmed, undefined, [], preserved);
      }
    },
    regenerateFromAssistant: async assistantMessageId => {
      const state = get();
      const idx = state.messages.findIndex(m => m.id === assistantMessageId && m.role === 'assistant');
      if (idx <= 0) return;
      for (let i = idx - 1; i >= 0; i -= 1) {
        if (state.messages[i].role === 'user') {
          await get().editAndResendMessage(state.messages[i].id, state.messages[i].content);
          return;
        }
      }
    },
    retryMessage: async messageId => {
      const target = get().messages.find(m => m.id === messageId);
      if (!target) return;
      if (target.role === 'assistant') await get().regenerateFromAssistant(target.id);
      else if (target.role === 'user') await get().editAndResendMessage(target.id, target.content);
    },
    sendMessage: async (raw, accepted, pendingImages = [], reuseAttachments = []) => {
      const state = get(), content = raw.trim();
      const images = pendingImages.slice(0, 4);
      const reused = reuseAttachments.slice(0, 4);
      if ((!content && images.length === 0 && reused.length === 0) || state.streaming || state.loading || state.loadFailed) return;
      const prepared = prepareSendContext(state);
      if (!prepared) return;
      const { spacesEnabled, persona, toneStyle, excludedNoteIds } = prepared;
      const controller = new AbortController(), epoch = runtime.view, seq = ++serial;
      let convId = state.activeConvId, saved = false;
      let userId = 'local-user-' + seq, asstId = 'local-asst-' + seq;
      const current = () => !controller.signal.aborted && epoch === runtime.view;
      const foreground = () => current() && get().abortController === controller;
      const update = (id: string, fn: (m: ChatMessage) => ChatMessage) => {
        if (!controller.signal.aborted && get().activeConvId === convId && (current() || saved)) {
          set(s => ({ messages: s.messages.map(m => m.id === id && m.conversation_id === convId ? fn(m) : m) }));
        }
      };
      const refresh = () => {
        if (!controller.signal.aborted) void get().refreshMemories().catch(err => {
          update(asstId, m => ({ ...m, deliveryNote: '记忆面板未刷新：' + describeError(err) }));
        });
      };
      set({ streaming: true, abortController: controller, notice: '' });
      try {
        if (!convId) {
          // 创建会话期间也可取消；标题不携带未提交的私人正文。
          const created = await api.createConversation({ title: '新对话', active_provider_id: state.selectedProviderId,
            active_model: state.selectedModel, memory_enabled: !state.incognito, active_skills: state.activeSkills,
            ...newConversationBinding(state) });
          set(s => ({ conversations: [created, ...s.conversations] }));
          if (!foreground()) return;
          convId = created.id;
          set({ activeConvId: convId, activeSpaceId: ABOUT_ME_SPACE_ID });
        }
        const id = convId;
        let uploadedAttachments = [] as Awaited<ReturnType<typeof api.uploadAttachment>>[];
        if (images.length > 0) {
          const settled = await Promise.allSettled(images.map(image => api.uploadAttachment({
            filename: image.filename, mime_type: image.mimeType, data_base64: image.dataBase64,
            width: image.width, height: image.height, conversation_id: id!,
          })));
          const succeeded = settled.flatMap(res => res.status === 'fulfilled' ? [res.value] : []);
          const failed = settled.find(res => res.status === 'rejected');
          if (failed || !foreground()) {
            for (const att of succeeded) void api.deleteAttachment(att.id).catch(() => {});
            if (failed && foreground()) set({ streaming: false, abortController: null, notice: '图片上传失败：' + describeError(failed.reason) });
            return;
          }
          uploadedAttachments = succeeded;
        }
        const allAttachments = [...reused, ...uploadedAttachments].slice(0, 4);
        accepted?.();
        revokePendingImages(images);
        set(s => ({ messages: [...s.messages,
          { id: userId, clientKey: userId, conversation_id: id, role: 'user', content, attachments: allAttachments,
            memory_refs: [], memory_events: [] },
          { id: asstId, clientKey: asstId, conversation_id: id, role: 'assistant', content: '', model_used: state.selectedModel,
            streaming: true, reasoning_streaming: false, memory_refs: [], memory_events: [], space_id: get().activeSpaceId },
        ] }));
        await api.streamChat({ conversation_id: id, content, provider_id: state.selectedProviderId, model: state.selectedModel,
          ...(allAttachments.length > 0 ? { attachment_ids: allAttachments.map(attachment => attachment.id) } : {}),
          memory_enabled: !state.incognito, active_skills: state.activeSkills, top_k: state.topK, threshold: state.threshold,
          ...(spacesEnabled ? {
            emit_synergy_events: true, auto_apply_notes: true, preset_id: persona.presetId ?? '',
            persona_style: Array.from(persona.style).slice(0, 1500).join(''), excluded_note_ids: excludedNoteIds,
          } : {}),
          ...(toneStyle ? { tone_style: toneStyle } : {}),
          ...(!state.incognito && state.worker.mode === 'fixed' ? { worker_provider_id: state.worker.providerId, worker_model: state.worker.model } : {}),
        }, {
          onReasoningDelta: delta => {
            if (!delta || saved || !foreground()) return;
            update(asstId, m => ({ ...m, reasoning: (m.reasoning ?? '') + delta, reasoning_streaming: true }));
          },
          onDelta: delta => {
            if (!saved && foreground()) update(asstId, m => ({ ...m, content: m.content + delta, reasoning_streaming: false }));
          },
          onContext: (items, info) => {
            if (!saved && foreground()) update(asstId, m => ({ ...m, memory_refs: items,
              retrieval_mode: info?.retrieval_mode, retrieval_latency_ms: info?.retrieval_latency_ms,
              space_id: info?.space_id || m.space_id }));
          },
          onToolCall: ev => { if (!saved && foreground()) update(asstId, m => ({ ...m, tool_calls: upsertToolCallList(m.tool_calls, ev) })); },
          onGateTrace: trace => { update(asstId, m => ({ ...m, gate_trace: trace })); },
          onEpisodeUpdated: episode => {
            if (!spacesEnabled || controller.signal.aborted || episode.space_id !== ABOUT_ME_SPACE_ID) return;
            set(s => ({ episodes: upsertById(s.episodes, episode) }));
          },
          onSuggestionCreated: (suggestion: NoteSuggestion) => {
            if (!spacesEnabled || controller.signal.aborted || suggestion.space_id !== ABOUT_ME_SPACE_ID) return;
            const existed = get().noteSuggestions.some(item => item.id === suggestion.id);
            set(s => ({ noteSuggestions: upsertById(s.noteSuggestions, suggestion) }));
            if (!existed) applySpaceEventCount(suggestion.space_id, 'pending_suggestion_count', 1);
          },
          onNoteUpdated: (note: NoteSection) => {
            if (!spacesEnabled || controller.signal.aborted) return;
            if (note.space_id === ABOUT_ME_SPACE_ID) {
              const live = get().noteSections.find(item => item.id === note.id);
              if (!live || note.version > live.version) {
                set(s => ({ noteSections: (live ? s.noteSections.map(item => item.id === note.id ? note : item) : [...s.noteSections, note])
                  .sort((a, b) => (a.sort_order ?? 0) - (b.sort_order ?? 0)), noteRevision: s.noteRevision + 1 }));
                if (!live) applySpaceEventCount(note.space_id, 'note_count', 1);
              }
            }
            update(asstId, m => {
              const notices = m.note_updates ?? [];
              if (notices.some(item => item.note.id === note.id && item.note.version >= note.version)) return m;
              return { ...m, note_updates: [...notices.filter(item => item.note.id !== note.id), { note, undone: false }] };
            });
          },
          onDone: payload => {
            if (saved || !foreground()) return;
            saved = true;
            update(asstId, m => ({ ...m, id: payload?.message_id || m.id, model_used: payload?.model || m.model_used, streaming: false, reasoning_streaming: false, turn_id: payload?.turn_id, delivery_status: 'complete' }));
            update(userId, m => ({ ...m, id: payload?.source_message_id || m.id, turn_id: payload?.turn_id, delivery_status: 'complete' }));
            asstId = payload?.message_id || asstId; userId = payload?.source_message_id || userId;
            set(s => ({ streaming: false, abortController: null, conversations: s.conversations.map(c =>
              c.id === id && !state.incognito && c.title === '新对话' ? { ...c, title: content ? content.slice(0, 20) : '图片对话' } : c) }));
            if (get().drawerOpen) runtime.refreshHealth();
          },
          onMemoryUpdated: ev => {
            update(userId, m => ({ ...m, memory_events: [...m.memory_events.filter(old => old.memory.id !== ev.memory.id), ev] }));
            refresh();
          },
          onSummaryUpdated: summary => {
            if (controller.signal.aborted) return;
            if (summary) set(s => ({ summaries: [summary, ...s.summaries.filter(item => item.id !== summary.id)] }));
            refresh();
          },
          onMemoryError: ev => update(asstId, m => ({ ...m, deliveryNote: (ev.stage === 'summary' ? '摘要未更新：' : '记忆未整理：') + ev.message })),
        }, controller.signal);
      } catch (err) {
        if (!controller.signal.aborted && !isAbortError(err)) {
          if (saved) update(asstId, m => ({ ...m, deliveryNote: '正文已保存，整理状态未确认：' + describeError(err) }));
          else if (foreground()) {
            const rejected = err instanceof ChatRejected;
            const notice = (rejected || !convId ? '发送失败：' : '保存状态未确认：') + describeError(err);
            set({ notice });
            update(asstId, m => ({ ...m, id: rejected && err.ids?.assistant || m.id, streaming: false, reasoning_streaming: false,
              turn_id: rejected ? err.ids?.turn : undefined, deliveryNote: rejected ? err.message : '未收到保存确认', delivery_status: rejected ? 'failed' : undefined }));
            update(userId, m => ({ ...m, id: rejected && err.ids?.user || m.id,
              turn_id: rejected ? err.ids?.turn : undefined, delivery_status: rejected ? 'failed' : undefined }));
          }
        }
      } finally {
        if (foreground()) set({ streaming: false, abortController: null });
      }
    },
  };
  return { slice, selectModel };
}
