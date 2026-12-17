import { useCallback, useEffect, useMemo, useRef, useState, type ReactNode } from 'react';
import { ArrowDown } from 'lucide-react';
import type { NoteSection } from '../../types';
import { useChatStore } from '../../store/useChatStore';
import { ChatComposer } from './ChatComposer';
import { ImageLightbox, type LightboxImage } from './ImageLightbox';
import { MessageRow } from './MessageRow';

const NEAR_BOTTOM_PX = 80;

type LightboxState = { images: LightboxImage[]; activeIndex: number } | null;

export function MessageList({ setupButton, setupHint, readOnly }: { setupButton?: ReactNode; setupHint?: string; readOnly: boolean }) {
  const [copiedMsgId, setCopiedMsgId] = useState<string | null>(null);
  const [lightbox, setLightbox] = useState<LightboxState>(null);
  const [showScrollDown, setShowScrollDown] = useState(false);
  const scrollAreaRef = useRef<HTMLDivElement | null>(null);
  const isNearBottomRef = useRef(true);
  const prevConvIdRef = useRef<string | null>(null);
  const prevLastUserKeyRef = useRef<string | null>(null);
  const {
    activeConvId,
    messages,
    streaming,
    loading,
    undoMessageMemory,
    undoAutoNoteUpdate,
    deleteMessage,
    editAndResendMessage,
    regenerateFromAssistant,
    retryMessage,
    setNotice,
    setAboutMeReaderOpen,
    setHighlightedNoteId,
  } = useChatStore();

  useEffect(() => {
    if (messages.length === 0) {
      isNearBottomRef.current = true;
      prevLastUserKeyRef.current = null;
      setShowScrollDown(false);
      return;
    }
    const element = scrollAreaRef.current;
    const convChanged = prevConvIdRef.current !== activeConvId;
    prevConvIdRef.current = activeConvId;

    // 发送时用户与助手占位气泡会同批次追加，故追踪最后一条用户消息 key 来判断是否开启了新一轮。
    let lastUserKey: string | null = null;
    for (let i = messages.length - 1; i >= 0; i -= 1) {
      if (messages[i].role === 'user') {
        lastUserKey = messages[i].clientKey || messages[i].id;
        break;
      }
    }
    const newUserTurn = lastUserKey !== null && lastUserKey !== prevLastUserKeyRef.current;
    prevLastUserKeyRef.current = lastUserKey;

    if (!element) return;
    if (convChanged || newUserTurn) {
      isNearBottomRef.current = true;
      setShowScrollDown(false);
      element.scrollTop = element.scrollHeight;
    } else if (isNearBottomRef.current) {
      element.scrollTop = element.scrollHeight;
    }
  }, [activeConvId, messages]);

  const handleScroll = useCallback(() => {
    const element = scrollAreaRef.current;
    if (!element) return;
    const distance = element.scrollHeight - element.scrollTop - element.clientHeight;
    const near = distance <= NEAR_BOTTOM_PX;
    isNearBottomRef.current = near;
    setShowScrollDown(prev => (prev === !near ? prev : !near));
  }, []);

  const scrollToBottom = useCallback(() => {
    const element = scrollAreaRef.current;
    if (!element) return;
    isNearBottomRef.current = true;
    setShowScrollDown(false);
    if (typeof element.scrollTo === 'function') {
      element.scrollTo({ top: element.scrollHeight, behavior: 'smooth' });
    } else {
      element.scrollTop = element.scrollHeight;
    }
  }, []);

  const handleCopyMessage = useCallback(async (messageId: string, text: string) => {
    try {
      await navigator.clipboard?.writeText(text);
      setCopiedMsgId(messageId);
      window.setTimeout(() => setCopiedMsgId(current => (current === messageId ? null : current)), 1800);
    } catch {
      setCopiedMsgId(null);
    }
  }, []);

  const openImages = useCallback((images: LightboxImage[], activeIndex: number) => {
    setLightbox({ images, activeIndex });
  }, []);

  const handleUndoMemory = useCallback((memoryId: string, messageId: string) => {
    void undoMessageMemory(memoryId, messageId).catch(error =>
      setNotice('撤销失败：' + (error instanceof Error ? error.message : '未知错误')),
    );
  }, [undoMessageMemory, setNotice]);

  const handleUndoAutoNote = useCallback((note: NoteSection, messageId: string) => {
    void undoAutoNoteUpdate(note, messageId);
  }, [undoAutoNoteUpdate]);

  const handleOpenAboutMeNote = useCallback((noteId: string) => {
    setHighlightedNoteId(noteId);
    setAboutMeReaderOpen(true);
  }, [setHighlightedNoteId, setAboutMeReaderOpen]);

  const handleDelete = useCallback((messageId: string) => {
    void deleteMessage(messageId);
  }, [deleteMessage]);

  const handleEditResend = useCallback((messageId: string, nextContent: string) => {
    void editAndResendMessage(messageId, nextContent);
  }, [editAndResendMessage]);

  const handleRegenerate = useCallback((messageId: string) => {
    void regenerateFromAssistant(messageId);
  }, [regenerateFromAssistant]);

  const handleRetry = useCallback((messageId: string) => {
    void retryMessage(messageId);
  }, [retryMessage]);

  const hasPrecedingUser = useMemo(() => {
    let seenUser = false;
    return messages.map(message => {
      const can = seenUser;
      if (message.role === 'user') seenUser = true;
      return can;
    });
  }, [messages]);

  if (messages.length === 0) {
    return (
      <div className="flex-1 flex flex-col items-center justify-center px-4 pb-12">
        <div className="w-full max-w-[720px] text-center">
          <h1 className="text-2xl font-semibold tracking-tight mb-7">有什么可以帮你？</h1>
          {setupButton && (
            <div className="mc-first-setup">
              <p>{setupHint}</p>
              {setupButton}
            </div>
          )}
          <ChatComposer placement="centered" readOnly={readOnly} />
        </div>
      </div>
    );
  }

  const actionsDisabled = streaming || loading;

  return (
    <>
      <div className="relative flex-1 min-h-0 flex flex-col">
        <div ref={scrollAreaRef} onScroll={handleScroll} className="flex-1 overflow-y-auto px-4">
          <div className="max-w-[740px] mx-auto py-6 space-y-7">
            {messages.map((message, index) => (
              <MessageRow
                key={message.clientKey || message.id}
                message={message}
                copied={copiedMsgId === message.id}
                readOnly={readOnly}
                actionsDisabled={actionsDisabled}
                canRegenerate={hasPrecedingUser[index]}
                onCopy={handleCopyMessage}
                onOpenImages={openImages}
                onUndoMemory={handleUndoMemory}
                onUndoAutoNote={handleUndoAutoNote}
                onOpenAboutMeNote={handleOpenAboutMeNote}
                onDelete={handleDelete}
                onEditResend={handleEditResend}
                onRegenerate={handleRegenerate}
                onRetry={handleRetry}
              />
            ))}
          </div>
        </div>
        {showScrollDown && (
          <button
            type="button"
            onClick={scrollToBottom}
            aria-label="回到底部"
            className="absolute bottom-3 left-1/2 -translate-x-1/2 z-10 inline-flex items-center gap-1.5 rounded-full border px-3 py-1.5 text-xs font-medium shadow-md cursor-pointer transition-opacity hover:opacity-90"
            style={{ background: 'var(--mc-elevated)', borderColor: 'var(--mc-border)', color: 'var(--mc-fg)' }}
          >
            <ArrowDown size={13} strokeWidth={1.75} aria-hidden="true" />
            <span>回到底部</span>
          </button>
        )}
      </div>
      <div className="px-4 pb-4 pt-2 shrink-0"><div className="max-w-[740px] mx-auto"><ChatComposer placement="docked" readOnly={readOnly} /></div></div>
      {lightbox && <ImageLightbox images={lightbox.images} activeIndex={lightbox.activeIndex} onClose={() => setLightbox(null)} onNavigate={activeIndex => setLightbox(state => state ? { ...state, activeIndex } : state)} />}
    </>
  );
}
