import { create } from 'zustand';
import { createConversationSlice, type ConversationSlice } from './slices/conversationSlice';
import { createMemorySlice, type MemorySlice } from './slices/memorySlice';
import { createProviderSlice, type ProviderSlice } from './slices/providerSlice';
import { createSpaceRuntime, createSpaceSlice, type SpaceSlice } from './slices/spaceSlice';

export type ChatStore = SpaceSlice & ProviderSlice & ConversationSlice & MemorySlice;

export const useChatStore = create<ChatStore>((set, get, store) => {
  const runtime = createSpaceRuntime(set, get);
  const { slice, selectModel } = createConversationSlice(runtime, set, get);
  return {
    ...createSpaceSlice(runtime, set, get),
    ...createProviderSlice(runtime, selectModel, set, get),
    ...slice,
    ...createMemorySlice(set, get, store),
  };
});
