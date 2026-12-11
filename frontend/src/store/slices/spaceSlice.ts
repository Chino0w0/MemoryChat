import type { StateCreator } from 'zustand';
import { api } from '../../api';
import {
  ABOUT_ME_SPACE_ID,
  getDefaultPersona,
  mergePersonas,
  parseAboutMeMarkdown,
  readBuiltinPersonaOverrides,
  writeBuiltinPersonaOverrides,
  type BuiltinPersonaOverrides,
} from '../../personas';
import {
  getDefaultTone,
  loadToneState,
  mergeTones,
  saveToneState,
  type ToneDraft,
  type ToneOverride,
  type TonePreset,
} from '../../tones';
import type {
  EpisodeItem,
  HealthResponse,
  NoteSection,
  NoteSuggestion,
  PresetInfo,
  SkillMeta,
  SpaceDocument,
  SpaceInfo,
} from '../../types';
import { readWorker } from '../modelRouting';
import type { ChatStore } from '../useChatStore';

type Set = Parameters<StateCreator<ChatStore>>[0];
export const describeError = (err: unknown) => err instanceof Error ? err.message : '未知错误';
export const narrow = () => typeof window !== 'undefined' && window.innerWidth < 768;

const EXCLUDED_NOTES_KEY = 'memorychat_excluded_notes_v1';
type PersonaExclusions = Record<string, string[]>;
type PersonaDraft = { name: string; style: string; excludedNoteIds: string[] };

function readExclusions(): PersonaExclusions {
  try {
    const parsed: unknown = JSON.parse(localStorage.getItem(EXCLUDED_NOTES_KEY) ?? '{}');
    if (!parsed || typeof parsed !== 'object' || Array.isArray(parsed)) return {};
    return Object.fromEntries(Object.entries(parsed).flatMap(([id, values]) => Array.isArray(values)
      ? [[id, [...new Set(values.filter((value): value is string => typeof value === 'string' && Boolean(value)))]]]
      : []));
  } catch { return {}; }
}

function writeExclusions(exclusions: PersonaExclusions) {
  try { localStorage.setItem(EXCLUDED_NOTES_KEY, JSON.stringify(exclusions)); } catch { /* in-memory settings still work */ }
}

export const DEFAULT_SPACES: SpaceInfo[] = [
  { id: 'coding', name: '编程', description: '代码、项目与工程约定', allow_cross_session_recall: true },
  { id: 'journal', name: '树洞', description: '私人日记与情绪记录', allow_cross_session_recall: false },
];

export function mergeSpaces(incoming: SpaceInfo[]): SpaceInfo[] {
  const merged = new Map(DEFAULT_SPACES.map(space => [space.id, { ...space }]));
  for (const space of incoming) merged.set(space.id, { ...merged.get(space.id), ...space });
  return [...merged.values()];
}

export function conversationInSpace(spaceId: string, conversationSpaceId: string | undefined): boolean {
  return conversationSpaceId === undefined || conversationSpaceId === spaceId;
}

export function createSpaceRuntime(set: Set, get: () => ChatStore) {
  let view = 0;
  let healthId = 0;
  const loadHealth = async () => {
    const request = ++healthId;
    try {
      const health = await api.getHealth();
      if (request === healthId) set({ health });
      return health;
    } catch (err) {
      if (request === healthId) set({ health: null });
      throw err;
    }
  };
  return {
    get view() { return view; },
    exitView: () => {
      const epoch = ++view;
      get().abortController?.abort();
      set({ streaming: false, abortController: null, loading: true, loadFailed: false, notice: '', messages: [] });
      return epoch;
    },
    fail: (prefix: string, err: unknown) => set({ notice: prefix + describeError(err) }),
    loadHealth,
    refreshHealth: () => { void loadHealth().catch(() => {}); },
  };
}

export type SpaceRuntime = ReturnType<typeof createSpaceRuntime>;
export type DrawerTab = 'notebook' | 'episodes' | 'documents';

export interface SpaceSlice {
  health: HealthResponse | null;
  skills: SkillMeta[];
  loading: boolean;
  loadFailed: boolean;
  notice: string;
  sidebarOpen: boolean;
  drawerOpen: boolean;
  drawerTab: DrawerTab;
  settingsOpen: boolean;
  spaces: SpaceInfo[];
  presets: PresetInfo[];
  activeSpaceId: string;
  activePresetId: string;
  activePersonaId: string;
  builtinPersonaOverrides: BuiltinPersonaOverrides;
  excludedNoteIdsByPersona: PersonaExclusions;
  activeToneId: string;
  toneOverrides: Record<string, ToneOverride>;
  customTones: TonePreset[];
  toneModalOpen: boolean;
  editingToneId: string | null;
  aboutMeReaderOpen: boolean;
  aboutMeNotesReady: boolean;
  aboutMeReaderEditing: boolean;
  personaModalOpen: boolean;
  editingPersonaId: string | null;
  highlightedNoteId: string | null;
  setAboutMeReaderOpen: (open: boolean, editing?: boolean) => void;
  setPersonaModalOpen: (open: boolean, personaId?: string) => void;
  setToneModalOpen: (open: boolean, toneId?: string) => void;
  setHighlightedNoteId: (id: string | null) => void;
  selectPersona: (personaId: string) => Promise<void>;
  createPersona: (draft: PersonaDraft) => Promise<void>;
  updatePersona: (personaId: string, draft: PersonaDraft) => Promise<void>;
  resetBuiltinPersona: (personaId: string) => Promise<void>;
  deletePersona: (personaId: string) => Promise<void>;
  selectTone: (toneId: string) => void;
  saveTone: (draft: ToneDraft, editingId?: string | null) => void;
  resetBuiltinTone: (toneId: string) => void;
  deleteCustomTone: (toneId: string) => void;
  toggleNoteVisibilityForPersona: (personaId: string, noteId: string) => void;
  saveAboutMeMarkdown: (markdown: string) => Promise<void>;
  spaceLoading: boolean;
  noteSections: NoteSection[];
  noteSuggestions: NoteSuggestion[];
  noteRevision: number;
  notebookMarkdown: string;
  episodes: EpisodeItem[];
  episodeQuery: string;
  documents: SpaceDocument[];
  bootstrap: () => Promise<void>;
  refreshSpaces: () => Promise<void>;
  refreshPresets: () => Promise<void>;
  setActiveSpace: (spaceId: string) => Promise<void>;
  createSpace: (name: string) => Promise<void>;
  setActivePreset: (presetId: string) => void;
  setNotice: (notice: string) => void;
  setSidebarOpen: (open: boolean) => void;
  setDrawerOpen: (open: boolean) => void;
  setDrawerTab: (tab: DrawerTab) => void;
  openDrawerTab: (tab: DrawerTab) => void;
  setSettingsOpen: (open: boolean) => void;
  refreshSpaceWorkspace: () => Promise<void>;
  refreshNotes: () => Promise<void>;
  refreshSuggestions: () => Promise<void>;
  refreshEpisodes: (query?: string) => Promise<void>;
  refreshDocuments: () => Promise<void>;
  addNoteSection: (content: string, heading?: string, isPinned?: boolean) => Promise<void>;
  updateNoteSection: (section: NoteSection, patch: { content?: string; heading?: string; is_pinned?: boolean; sort_order?: number }) => Promise<void>;
  undoNoteSection: (section: NoteSection) => Promise<void>;
  archiveNoteSection: (sectionId: string, scopedSpaceId?: string) => Promise<void>;
  exportNotebook: () => Promise<string>;
  acceptSuggestion: (suggestion: NoteSuggestion) => Promise<void>;
  rejectSuggestion: (suggestion: NoteSuggestion) => Promise<void>;
  organizeEpisodes: () => Promise<void>;
  retryEpisode: (episode: EpisodeItem) => Promise<void>;
  retractEpisode: (episode: EpisodeItem) => Promise<void>;
  importDocument: (filename: string, content: string) => Promise<void>;
  toggleDocument: (doc: SpaceDocument) => Promise<void>;
  removeDocument: (doc: SpaceDocument) => Promise<void>;
}

export function createSpaceSlice(runtime: SpaceRuntime, set: Set, get: () => ChatStore): SpaceSlice {
  const spacesEnabled = () => get().health?.features?.spaces === true;
  const spaceId = ABOUT_ME_SPACE_ID;
  let notesRequest = 0, episodesRequest = 0, workspaceRequest = 0;
  const personaPatches = new Map<string, Promise<void>>();

  const setExclusions = (excludedNoteIdsByPersona: PersonaExclusions) => {
    set({ excludedNoteIdsByPersona });
    writeExclusions(excludedNoteIdsByPersona);
  };

  const setBuiltinOverrides = (builtinPersonaOverrides: BuiltinPersonaOverrides) => {
    set({ builtinPersonaOverrides });
    writeBuiltinPersonaOverrides(builtinPersonaOverrides);
  };

  const persistTones = (next: { activeToneId: string; toneOverrides: Record<string, ToneOverride>; customTones: TonePreset[] }) => {
    set(next);
    saveToneState({ activeToneId: next.activeToneId, overrides: next.toneOverrides, customTones: next.customTones });
  };

  const selectPersona: SpaceSlice['selectPersona'] = async personaId => {
    const state = get();
    const persona = mergePersonas(state.presets, spaceId, state.builtinPersonaOverrides).find(item => item.id === personaId);
    if (!persona) return;
    const presetId = persona.presetId ?? '';
    const id = state.activeConvId;
    set({ activePersonaId: personaId, activePresetId: presetId });
    if (!id || !spacesEnabled()) return;
    // A coding preset cannot be bound to a legacy conversation in another space.
    const conversation = state.conversations.find(item => item.id === id);
    if (presetId && (conversation?.space_id ?? state.activeSpaceId) !== spaceId) return;
    const patch = (personaPatches.get(id) ?? Promise.resolve()).then(async () => {
      if (!spacesEnabled()) return;
      try {
        await api.patchConversation(id, { preset_id: presetId });
        set(s => ({ conversations: s.conversations.map(c => c.id === id ? { ...c, preset_id: presetId } : c) }));
      } catch { /* the explicit stream preset still takes precedence */ }
    });
    personaPatches.set(id, patch);
    await patch;
    if (personaPatches.get(id) === patch) personaPatches.delete(id);
  };

  const cleanPersonaDraft = ({ name, style }: PersonaDraft) => {
    if (!spacesEnabled()) throw new Error('当前后端未启用性格管理。');
    if (!name.trim() || !style.trim()) throw new Error('请填写名称与性格描述。');
    if (Array.from(style.trim()).length > 1500) throw new Error('性格描述不能超过 1500 个字符。');
    return { name: name.trim(), system_style: style.trim() };
  };

  const updateSpaceCounts = (spaceId: string, patch: Partial<SpaceInfo>) => {
    set(state => ({ spaces: state.spaces.map(space => space.id === spaceId ? { ...space, ...patch } : space) }));
  };

  const choosePreset = (spaceId: string, presets: PresetInfo[]) => {
    const current = get().activePresetId;
    if (presets.some(preset => preset.id === current && preset.space_id === spaceId)) return current;
    return presets.find(preset => preset.space_id === spaceId)?.id ?? '';
  };

  const selectFirstConversation = async (spaceId: string) => {
    const conversations = get().conversations.filter(conv => conversationInSpace(spaceId, conv.space_id));
    if (conversations.length) await get().selectConversation(conversations[0]);
    else {
      runtime.exitView();
      set({ activeConvId: null, loading: false, activeSkills: [] });
    }
  };

  const refreshSpaces = async () => {
    if (!spacesEnabled()) return;
    const spaces = await api.getSpaces();
    set({ spaces: mergeSpaces(spaces) });
  };

  const refreshPresets = async () => {
    if (!spacesEnabled()) return;
    const presets = await api.getPresets();
    set(state => ({
      presets,
      activePresetId: choosePreset(state.activeSpaceId || 'coding', presets),
    }));
  };

  const refreshNotes = async () => {
    if (!spacesEnabled()) return;
    const request = ++notesRequest;
    const snapshot = get().noteSections;
    const notebook = await api.getSpaceNotes(spaceId);
    if (request !== notesRequest || !spacesEnabled() || get().noteSections !== snapshot) return;
    set({
      noteSections: notebook.sections,
      aboutMeNotesReady: true,
      noteRevision: notebook.note_revision,
      notebookMarkdown: notebook.markdown,
    });
    updateSpaceCounts(spaceId, { note_revision: notebook.note_revision, note_count: notebook.sections.length });
  };

  const refreshSuggestions = async () => {
    if (!spacesEnabled()) return;
    const snapshot = get().noteSuggestions;
    const suggestions = await api.getSuggestions(spaceId, 'pending');
    if (!spacesEnabled() || get().noteSuggestions !== snapshot) return;
    set({ noteSuggestions: suggestions });
    updateSpaceCounts(spaceId, { pending_suggestion_count: suggestions.length });
  };

  const refreshEpisodes = async (query?: string) => {
    if (!spacesEnabled()) return;
    const request = ++episodesRequest;
    const effectiveQuery = query ?? get().episodeQuery;
    const episodes = await api.getEpisodes(spaceId, { q: effectiveQuery });
    if (request !== episodesRequest || !spacesEnabled()) return;
    set({ episodes, episodeQuery: effectiveQuery });
    updateSpaceCounts(spaceId, { episode_count: episodes.length });
  };

  const refreshDocuments = async () => {
    if (!spacesEnabled()) return;
    const snapshot = get().documents;
    const documents = await api.getDocuments(spaceId);
    if (!spacesEnabled() || get().documents !== snapshot) return;
    set({ documents });
    updateSpaceCounts(spaceId, { document_count: documents.length });
  };

  const refreshSpaceWorkspace = async () => {
    if (!spacesEnabled()) return;
    const request = ++workspaceRequest;
    set({ spaceLoading: true });
    const [notes, suggestions, episodes, documents] = await Promise.allSettled([
      refreshNotes(), refreshSuggestions(), refreshEpisodes(), refreshDocuments(),
    ]);
    if (request !== workspaceRequest) return;
    set({ spaceLoading: false });
    if (!spacesEnabled()) return;
    const failed = [notes, suggestions, episodes, documents].filter(result => result.status === 'rejected');
    if (failed.length) set({ notice: `部分空间数据未加载：${failed.map(result => describeError((result as PromiseRejectedResult).reason)).join('；')}` });
  };

  return {
    health: null,
    skills: [],
    loading: true,
    loadFailed: false,
    notice: '',
    sidebarOpen: !narrow(),
    drawerOpen: false,
    drawerTab: 'notebook',
    settingsOpen: false,
    spaces: mergeSpaces([]),
    presets: [],
    activeSpaceId: 'coding',
    activePresetId: '',
    activePersonaId: 'coding-assistant',
    builtinPersonaOverrides: readBuiltinPersonaOverrides(),
    excludedNoteIdsByPersona: readExclusions(),
    activeToneId: loadToneState().activeToneId,
    toneOverrides: loadToneState().overrides,
    customTones: loadToneState().customTones,
    toneModalOpen: false,
    editingToneId: null,
    aboutMeReaderOpen: false,
    aboutMeNotesReady: false,
    aboutMeReaderEditing: false,
    personaModalOpen: false,
    editingPersonaId: null,
    highlightedNoteId: null,
    spaceLoading: false,
    noteSections: [],
    noteSuggestions: [],
    noteRevision: 0,
    notebookMarkdown: '',
    episodes: [],
    episodeQuery: '',
    documents: [],

    refreshSpaces,
    refreshPresets,
    refreshNotes,
    refreshSuggestions,
    refreshEpisodes,
    refreshDocuments,
    refreshSpaceWorkspace,

    bootstrap: async () => {
      const epoch = runtime.exitView();
      ++workspaceRequest;
      ++notesRequest;
      const tones = loadToneState();
      set({
        worker: readWorker(),
        builtinPersonaOverrides: readBuiltinPersonaOverrides(),
        excludedNoteIdsByPersona: readExclusions(),
        activeToneId: tones.activeToneId,
        toneOverrides: tones.overrides,
        customTones: tones.customTones,
        health: null, aboutMeNotesReady: false, spaceLoading: false,
      });
      const [providers, conversations, memories, summaries, skills, health] = await Promise.allSettled([
        api.getProviders(), api.getConversations(), api.getMemories(), api.getSummaries(), api.getSkills(), runtime.loadHealth(),
      ]);
      if (epoch !== runtime.view) return;

      let spacesResult: PromiseSettledResult<SpaceInfo[]> | undefined;
      let presetsResult: PromiseSettledResult<PresetInfo[]> | undefined;
      const featuresEnabled = health.status === 'fulfilled' && health.value.features?.spaces === true;
      if (featuresEnabled) {
        [spacesResult, presetsResult] = await Promise.allSettled([api.getSpaces(), api.getPresets()]);
        if (epoch !== runtime.view) return;
      }

      const core = [providers, conversations].find(result => result.status === 'rejected');
      const unavailable: string[] = [];
      if (memories.status === 'rejected') unavailable.push('记忆');
      if (summaries.status === 'rejected') unavailable.push('摘要');
      if (skills.status === 'rejected') unavailable.push('技能');
      if (health.status === 'rejected') unavailable.push('服务状态');
      if (spacesResult?.status === 'rejected') unavailable.push('空间');
      if (presetsResult?.status === 'rejected') unavailable.push('预设');
      const warning = unavailable.length ? `部分数据未加载：${unavailable.join('、')}。可稍后重试。` : '';
      const first = providers.status === 'fulfilled' ? providers.value.find(p => p.is_enabled && p.models.length) : undefined;
      const nextSpaces = spacesResult?.status === 'fulfilled' ? mergeSpaces(spacesResult.value) : get().spaces;
      const nextPresets = presetsResult?.status === 'fulfilled' ? presetsResult.value : get().presets;
      const nextSpaceId = nextSpaces.some(space => space.id === get().activeSpaceId) ? get().activeSpaceId : nextSpaces[0]?.id ?? 'coding';

      set({
        ...(providers.status === 'fulfilled' ? { providers: providers.value, selectedProviderId: first?.id ?? '', selectedModel: first?.models[0] ?? '' } : {}),
        ...(conversations.status === 'fulfilled' ? { conversations: conversations.value } : {}),
        ...(memories.status === 'fulfilled' ? { memories: memories.value } : {}),
        ...(summaries.status === 'fulfilled' ? { summaries: summaries.value } : {}),
        ...(skills.status === 'fulfilled' ? { skills: skills.value } : {}),
        spaces: nextSpaces,
        presets: nextPresets,
        activeSpaceId: nextSpaceId,
        activePresetId: choosePreset(nextSpaceId, nextPresets),
      });

      if (featuresEnabled) void refreshNotes().catch(() => {});
      if (core?.status === 'rejected') {
        set({ activeConvId: null, loading: false, loadFailed: true, notice: '读取工作区失败：' + describeError(core.reason) });
        return;
      }
      if (conversations.status === 'fulfilled') {
        const firstConversation = conversations.value[0];
        if (firstConversation) {
          const selection = get().selectConversation(firstConversation);
          if (warning) set({ notice: warning });
          await selection;
          return;
        }
      }
      set({ activeConvId: null, loading: false, notice: warning });
    },

    setActiveSpace: async (spaceId) => {
      if (spaceId === get().activeSpaceId) return;
      const epoch = runtime.exitView();
      const nextPreset = choosePreset(spaceId, get().presets);
      set({ activeSpaceId: spaceId, activePresetId: nextPreset });
      if (spacesEnabled()) {
        try {
          const fetched = await api.getConversations(spaceId);
          if (epoch !== runtime.view) return;
          set(state => {
            const map = new Map(state.conversations.map(conv => [conv.id, conv]));
            for (const conv of fetched) map.set(conv.id, conv);
            return { conversations: [...map.values()] };
          });
        } catch (err) {
          if (epoch === runtime.view) runtime.fail('读取空间会话失败：', err);
        }
      }
      if (epoch !== runtime.view) return;
      await selectFirstConversation(spaceId);
      if (get().drawerOpen && spacesEnabled()) void refreshSpaceWorkspace();
    },

    createSpace: async (name) => {
      const trimmed = name.trim();
      if (!trimmed) return;
      if (!spacesEnabled()) throw new Error('当前后端未启用空间功能。');
      const created = await api.createSpace({ name: trimmed, description: '', allow_cross_session_recall: true });
      set(state => ({
        spaces: mergeSpaces([...state.spaces, created]),
        activeSpaceId: created.id,
        activePresetId: '',
      }));
      runtime.exitView();
      set({ activeConvId: null, loading: false, activeSkills: [] });
    },

    setActivePreset: presetId => set({ activePresetId: presetId }),

    selectPersona,
    setAboutMeReaderOpen: (aboutMeReaderOpen, editing = false) => {
      if (aboutMeReaderOpen && !spacesEnabled()) return;
      set({ aboutMeReaderOpen, aboutMeReaderEditing: aboutMeReaderOpen && editing,
        ...(!aboutMeReaderOpen ? { highlightedNoteId: null } : {}) });
      if (aboutMeReaderOpen && !editing) void refreshNotes().catch(() => {});
    },
    setPersonaModalOpen: (personaModalOpen, personaId) => {
      if (personaModalOpen && !spacesEnabled()) return;
      set({ personaModalOpen, editingPersonaId: personaModalOpen ? personaId ?? null : null });
    },
    setToneModalOpen: (toneModalOpen, toneId) => {
      set({ toneModalOpen, editingToneId: toneModalOpen ? toneId ?? null : null });
    },
    setHighlightedNoteId: highlightedNoteId => set({ highlightedNoteId }),
    createPersona: async draft => {
      const saved = await api.createPreset({ ...cleanPersonaDraft(draft), space_id: spaceId, default_memory_enabled: true });
      set(state => ({ presets: [...state.presets.filter(preset => preset.id !== saved.id), saved] }));
      setExclusions({ ...get().excludedNoteIdsByPersona, [saved.id]: [...new Set(draft.excludedNoteIds)] });
      if (get().activeConvId && get().messages.length > 0) {
        runtime.exitView();
        set({ activeConvId: null, loading: false, activeSkills: [], activePersonaId: saved.id, activePresetId: saved.id });
      } else {
        void selectPersona(saved.id);
      }
    },
    updatePersona: async (id, draft) => {
      const state = get();
      const persona = mergePersonas(state.presets, spaceId, state.builtinPersonaOverrides).find(item => item.id === id);
      if (!persona) return;
      const clean = cleanPersonaDraft(draft);
      if (persona.presetId) {
        const saved = await api.patchPreset(persona.presetId, clean);
        set(s => ({ presets: s.presets.map(preset => preset.id === saved.id ? saved : preset) }));
      } else {
        setBuiltinOverrides({ ...state.builtinPersonaOverrides, [id]: { name: clean.name, style: clean.system_style } });
      }
      setExclusions({ ...get().excludedNoteIdsByPersona, [id]: [...new Set(draft.excludedNoteIds)] });
    },
    resetBuiltinPersona: async id => {
      const def = getDefaultPersona(id);
      if (!def) return;
      const state = get();
      if (def.presetId && spacesEnabled()) {
        const saved = await api.patchPreset(def.presetId, { name: def.name, system_style: def.style });
        set(s => ({ presets: s.presets.map(preset => preset.id === saved.id ? saved : preset) }));
      }
      if (id in state.builtinPersonaOverrides) {
        const overrides = { ...state.builtinPersonaOverrides };
        delete overrides[id];
        setBuiltinOverrides(overrides);
      }
      const exclusions = { ...get().excludedNoteIdsByPersona };
      delete exclusions[id];
      setExclusions(exclusions);
    },
    deletePersona: async id => {
      if (!spacesEnabled()) return;
      const state = get();
      const persona = mergePersonas(state.presets, spaceId, state.builtinPersonaOverrides).find(item => item.id === id);
      if (!persona?.presetId || persona.isBuiltin) return;
      const presetId = persona.presetId;
      await api.deletePreset(presetId);
      const wasActive = get().activePersonaId === id;
      set(s => ({ presets: s.presets.filter(preset => preset.id !== presetId),
        conversations: s.conversations.map(c => c.preset_id === presetId ? { ...c, preset_id: '' } : c) }));
      const exclusions = { ...get().excludedNoteIdsByPersona };
      delete exclusions[id];
      setExclusions(exclusions);
      if (wasActive) void selectPersona('coding-assistant');
    },
    selectTone: toneId => {
      const state = get();
      const valid = mergeTones(state.toneOverrides, state.customTones).some(tone => tone.id === toneId);
      if (!valid) return;
      persistTones({ activeToneId: toneId, toneOverrides: state.toneOverrides, customTones: state.customTones });
    },
    saveTone: (draft, editingId) => {
      const name = draft.name.trim();
      const summary = draft.summary.trim();
      const prompt = draft.prompt.trim();
      if (!name) throw new Error('请填写语气名称。');
      if (Array.from(name).length > 40) throw new Error('语气名称不能超过 40 个字符。');
      if (Array.from(prompt).length > 1500) throw new Error('语气提示词不能超过 1500 个字符。');
      if (editingId !== 'original' && !prompt) throw new Error('请填写语气提示词。');
      const state = get();
      const builtin = editingId ? getDefaultTone(editingId) : undefined;
      if (builtin && editingId) {
        persistTones({
          activeToneId: state.activeToneId,
          toneOverrides: {
            ...state.toneOverrides,
            [editingId]: { name, summary: summary || builtin.summary, prompt },
          },
          customTones: state.customTones,
        });
        return;
      }
      if (editingId) {
        const customTones = state.customTones.map(item => item.id === editingId
          ? { ...item, name, summary: summary || '自定义语气', prompt }
          : item);
        persistTones({ activeToneId: state.activeToneId, toneOverrides: state.toneOverrides, customTones });
        return;
      }
      const created: TonePreset = {
        id: `tone_${Date.now().toString(36)}_${Math.random().toString(36).slice(2, 6)}`,
        name,
        summary: summary || '自定义语气',
        prompt,
        isBuiltin: false,
      };
      persistTones({
        activeToneId: created.id,
        toneOverrides: state.toneOverrides,
        customTones: [...state.customTones, created],
      });
    },
    resetBuiltinTone: toneId => {
      if (!getDefaultTone(toneId)) return;
      const state = get();
      const toneOverrides = { ...state.toneOverrides };
      delete toneOverrides[toneId];
      persistTones({ activeToneId: state.activeToneId, toneOverrides, customTones: state.customTones });
    },
    deleteCustomTone: toneId => {
      if (getDefaultTone(toneId)) return;
      const state = get();
      const customTones = state.customTones.filter(item => item.id !== toneId);
      const activeToneId = state.activeToneId === toneId ? 'original' : state.activeToneId;
      persistTones({ activeToneId, toneOverrides: state.toneOverrides, customTones });
    },
    toggleNoteVisibilityForPersona: (personaId, noteId) => {
      const state = get();
      if (!spacesEnabled() || !state.noteSections.some(note => note.id === noteId && note.status === 'active')) return;
      const hidden = state.excludedNoteIdsByPersona[personaId] ?? [];
      setExclusions({ ...state.excludedNoteIdsByPersona,
        [personaId]: hidden.includes(noteId) ? hidden.filter(id => id !== noteId) : [...hidden, noteId] });
    },
    setNotice: notice => set({ notice }),
    setSidebarOpen: sidebarOpen => set({ sidebarOpen, ...(sidebarOpen && narrow() ? { drawerOpen: false } : {}) }),
    setDrawerTab: drawerTab => set({ drawerTab }),
    openDrawerTab: drawerTab => {
      set({ drawerOpen: true, drawerTab, ...(narrow() ? { sidebarOpen: false } : {}) });
      runtime.refreshHealth();
      void get().refreshMemories().catch(err => runtime.fail('记忆面板未刷新：', err));
      if (get().health?.features?.spaces === true) void get().refreshSpaceWorkspace();
    },
    setDrawerOpen: drawerOpen => {
      set({ drawerOpen, ...(drawerOpen && narrow() ? { sidebarOpen: false } : {}) });
      if (drawerOpen) {
        runtime.refreshHealth();
        void get().refreshMemories().catch(err => runtime.fail('记忆面板未刷新：', err));
        if (get().health?.features?.spaces === true) {
          void get().refreshSpaceWorkspace();
        }
      }
    },
    setSettingsOpen: settingsOpen => set({ settingsOpen }),

    addNoteSection: async (content, heading = '个人约定', isPinned = true) => {
      const trimmed = content.trim();
      if (!trimmed || !spacesEnabled()) return;
      const note = await api.createNoteSection(spaceId, { heading, content: trimmed, is_pinned: isPinned });
      set(state => ({
        noteSections: [...state.noteSections, note],
        noteRevision: state.noteRevision + 1,
      }));
    },

    saveAboutMeMarkdown: async markdown => {
      if (!spacesEnabled()) throw new Error('当前后端未启用关于我.md。');
      const sections = parseAboutMeMarkdown(markdown);
      const snapshot = get().noteSections.filter(note => note.status === 'active');
      const unmatched = new Set(snapshot);
      const order: string[] = [];
      for (const section of sections) {
        const sameHeading = [...unmatched].filter(note => note.heading === section.heading);
        const existing = sameHeading.find(note => note.content === section.content) ?? sameHeading[0];
        if (existing) {
          unmatched.delete(existing);
          order.push(existing.id);
          if (existing.content !== section.content) await get().updateNoteSection(existing, { content: section.content });
        } else {
          const created = await api.createNoteSection(spaceId, { ...section, is_pinned: true });
          order.push(created.id);
          set(s => ({ noteSections: [...s.noteSections, created], noteRevision: s.noteRevision + 1 }));
        }
      }
      for (const note of unmatched) {
        const live = get().noteSections.find(item => item.id === note.id);
        if (!live || live.version !== note.version) throw new Error(`「${note.heading}」已变更，未删除；请重新读取最新正本。`);
        await get().archiveNoteSection(note.id);
      }
      const current = get().noteSections.filter(note => note.status === 'active');
      if (order.length === current.length && order.some((id, index) => id !== current[index].id)) {
        for (const [index, id] of order.entries()) {
          const live = get().noteSections.find(note => note.id === id);
          if (live && live.sort_order !== index) await get().updateNoteSection(live, { sort_order: index });
        }
        set(s => ({ noteSections: [...s.noteSections].sort((a, b) => (a.sort_order ?? 0) - (b.sort_order ?? 0)) }));
      }
    },

    updateNoteSection: async (section, patch) => {
      if (!spacesEnabled()) return;
      const updated = await api.updateNoteSection(spaceId, section.id, { ...patch, expected_version: section.version });
      set(state => ({
        noteSections: state.noteSections.map(item => item.id === updated.id ? updated : item),
        noteRevision: state.noteRevision + 1,
      }));
      updateSpaceCounts(spaceId, { note_revision: get().noteRevision });
    },

    undoNoteSection: async (section) => {
      if (!spacesEnabled()) return;
      const restored = await api.undoNoteSection(section.space_id, section.id, section.version);
      if (section.space_id !== spaceId) return;
      set(state => ({
        noteSections: state.noteSections.map(item => item.id === restored.id ? restored : item),
        noteRevision: state.noteRevision + 1,
      }));
    },

    archiveNoteSection: async (sectionId, scopedSpaceId = spaceId) => {
      if (!spacesEnabled()) return;
      const archived = await api.archiveNoteSection(scopedSpaceId, sectionId);
      if (scopedSpaceId !== spaceId) return;
      set(state => ({
        noteSections: state.noteSections.filter(item => item.id !== sectionId && item.id !== archived.id),
        noteRevision: state.noteRevision + 1,
      }));
      updateSpaceCounts(spaceId, {
        note_count: Math.max(0, (get().spaces.find(space => space.id === spaceId)?.note_count ?? 1) - 1),
      });
    },

    exportNotebook: async () => {
      if (!spacesEnabled()) return get().notebookMarkdown;
      return api.exportNotes(spaceId);
    },

    acceptSuggestion: async (suggestion) => {
      if (!spacesEnabled()) return;
      const result = await api.acceptSuggestion(spaceId, suggestion.id);
      set(state => ({
        noteSuggestions: state.noteSuggestions.filter(item => item.id !== suggestion.id),
        noteSections: [...state.noteSections.filter(item => item.id !== result.section.id), result.section]
          .sort((a, b) => (a.sort_order ?? 0) - (b.sort_order ?? 0)),
        noteRevision: state.noteRevision + 1,
      }));
      updateSpaceCounts(spaceId, {
        pending_suggestion_count: Math.max(0, (get().spaces.find(space => space.id === spaceId)?.pending_suggestion_count ?? 1) - 1),
      });
    },

    rejectSuggestion: async (suggestion) => {
      if (!spacesEnabled()) return;
      await api.rejectSuggestion(spaceId, suggestion.id);
      set(state => ({ noteSuggestions: state.noteSuggestions.filter(item => item.id !== suggestion.id) }));
      updateSpaceCounts(spaceId, {
        pending_suggestion_count: Math.max(0, (get().spaces.find(space => space.id === spaceId)?.pending_suggestion_count ?? 1) - 1),
      });
    },

    organizeEpisodes: async () => {
      if (!spacesEnabled()) return;
      const result = await api.organizeSpace(spaceId);
      set({ notice: result.queued ? `已加入整理队列（${result.queued} 轮）。` : '当前没有可整理的轮次。' });
      await refreshEpisodes();
    },

    retryEpisode: async (episode) => {
      if (!spacesEnabled()) return;
      const updated = await api.retryEpisode(spaceId, episode.id);
      set(state => ({ episodes: state.episodes.map(item => item.id === updated.id ? updated : item) }));
    },

    retractEpisode: async (episode) => {
      if (!spacesEnabled()) return;
      await api.retractEpisode(spaceId, episode.id);
      set(state => ({ episodes: state.episodes.filter(item => item.id !== episode.id) }));
      updateSpaceCounts(spaceId, {
        episode_count: Math.max(0, (get().spaces.find(space => space.id === spaceId)?.episode_count ?? 1) - 1),
      });
    },

    importDocument: async (filename, content) => {
      if (!spacesEnabled()) return;
      const document = await api.importDocument(spaceId, { filename, content });
      set(state => ({ documents: [document, ...state.documents] }));
      updateSpaceCounts(spaceId, {
        document_count: (get().spaces.find(space => space.id === spaceId)?.document_count ?? 0) + 1,
      });
    },

    toggleDocument: async (doc) => {
      if (!spacesEnabled()) return;
      const updated = await api.setDocumentEnabled(spaceId, doc.id, !doc.is_enabled);
      set(state => ({ documents: state.documents.map(item => item.id === updated.id ? updated : item) }));
    },

    removeDocument: async (doc) => {
      if (!spacesEnabled()) return;
      await api.deleteDocument(spaceId, doc.id);
      set(state => ({ documents: state.documents.filter(item => item.id !== doc.id) }));
      updateSpaceCounts(spaceId, {
        document_count: Math.max(0, (get().spaces.find(space => space.id === spaceId)?.document_count ?? 1) - 1),
      });
    },
  };
}



