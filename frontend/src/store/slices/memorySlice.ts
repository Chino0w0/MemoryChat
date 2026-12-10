import type { StateCreator } from 'zustand';
import { api } from '../../api';
import type { MemoryItem, MemoryLayer, SessionSummary } from '../../types';
import type { ChatStore } from '../useChatStore';

export interface MemorySlice {
  memories: MemoryItem[];
  summaries: SessionSummary[];
  topK: number;
  threshold: number;
  refreshMemories: () => Promise<void>;
  setTopK: (val: number) => void;
  setThreshold: (val: number) => void;
  addMemory: (layer: MemoryLayer, content: string) => Promise<void>;
  updateMemoryContent: (memId: string, content: string) => Promise<void>;
  toggleMemoryEnable: (mem: MemoryItem) => Promise<void>;
  toggleMemoryPin: (mem: MemoryItem) => Promise<void>;
  archiveMemory: (memId: string) => Promise<void>;
  undoMessageMemory: (memId: string, msgId: string) => Promise<void>;
}

export const createMemorySlice: StateCreator<ChatStore, [], [], MemorySlice> = (set, get) => {
  let refreshId = 0;
  return {
    memories: [], summaries: [], topK: 5, threshold: 0.25,
    setTopK: topK => set({ topK }), setThreshold: threshold => set({ threshold }),
    refreshMemories: async () => {
      const seq = ++refreshId;
      const [memories, summaries] = await Promise.all([api.getMemories(), api.getSummaries()]);
      if (seq === refreshId) set({ memories, summaries });
    },
    addMemory: async (layer, content) => {
      await api.createMemory({ layer, category: 'general', content, is_pinned: layer === 'profile' });
      await get().refreshMemories();
    },

    updateMemoryContent: async (memId, content) => {
      const trimmed = content.trim();
      if (!trimmed) return;
      const updated = await api.patchMemory(memId, { content: trimmed });
      set((s) => ({
        memories: s.memories.map((m) =>
          m.id === memId ? { ...m, ...updated, content: updated?.content || trimmed } : m,
        ),
      }));
      await get().refreshMemories();
    },

    toggleMemoryEnable: async (mem) => {
      const nextEnabled = mem.recall_origin === 'unreviewed' || !mem.is_enabled;
      await api.patchMemory(mem.id, { is_enabled: nextEnabled });
      await get().refreshMemories();
    },

    toggleMemoryPin: async (mem) => {
      const nextPinned = !mem.is_pinned;
      await api.patchMemory(mem.id, { is_pinned: nextPinned });
      await get().refreshMemories();
    },

    archiveMemory: async (memId) => {
      await api.deleteMemory(memId);
      await get().refreshMemories();
    },

    undoMessageMemory: async (memId, msgId) => {
      await api.undoMemory(memId);
      set((s) => ({
        messages: s.messages.map((m) =>
          m.id === msgId
            ? {
                ...m,
                memory_events: m.memory_events.map((ev) =>
                  ev.memory.id === memId ? { ...ev, undone: true } : ev,
                ),
              }
            : m,
        ),
      }));
      await get().refreshMemories();
    },
  };
};
