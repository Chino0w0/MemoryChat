import { useEffect, useRef, useState, type ReactNode } from 'react';
import { Check, Copy, Layers, RotateCcw, Wrench } from 'lucide-react';
import { MarkdownRenderer } from '../MarkdownRenderer';
import { ContextSources } from '../ContextSources';
import { ABOUT_ME_SPACE_ID } from '../../personas';
import { useChatStore } from '../../store/useChatStore';
import { ChatComposer } from './ChatComposer';
import { ImageLightbox, type LightboxImage } from './ImageLightbox';
import { SynergyTraceBadge } from './SynergyTraceBadge';

const deliveryLabel = { failed: '本轮对话失败', cancelled: '本轮已取消', pending: '本轮尚未完成' };

type LightboxState = { images: LightboxImage[]; activeIndex: number } | null;

export function MessageList({ setupButton, setupHint, readOnly }: { setupButton?: ReactNode; setupHint?: string; readOnly: boolean }) {
  const [copiedMsgId, setCopiedMsgId] = useState<string | null>(null);
  const [lightbox, setLightbox] = useState<LightboxState>(null);
  const scrollAreaRef = useRef<HTMLDivElement | null>(null);
  const { messages, undoMessageMemory, undoAutoNoteUpdate, setNotice, setAboutMeReaderOpen, setHighlightedNoteId } = useChatStore();

  useEffect(() => {
    const element = scrollAreaRef.current;
    if (element) element.scrollTop = element.scrollHeight;
  }, [messages]);

  const handleCopyMessage = async (messageId: string, text: string) => {
    try {
      await navigator.clipboard?.writeText(text);
      setCopiedMsgId(messageId);
      window.setTimeout(() => setCopiedMsgId(current => current === messageId ? null : current), 1800);
    } catch {
      setCopiedMsgId(null);
    }
  };

  const openImages = (images: LightboxImage[], activeIndex: number) => setLightbox({ images, activeIndex });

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

  return (
    <>
      <div ref={scrollAreaRef} className="flex-1 overflow-y-auto px-4">
        <div className="max-w-[740px] mx-auto py-6 space-y-7">
          {messages.map(message => message.role === 'user' ? (() => {
            const attachments = message.attachments ?? [];
            const lightboxImages = attachments.map(image => ({ url: image.url, alt: image.filename, filename: image.filename }));
            return (
              <div key={message.clientKey || message.id} className="flex flex-col items-end gap-1.5">
                {attachments.length > 0 && (
                  attachments.length === 1 ? (
                    <button type="button" aria-label={`预览图片 ${attachments[0].filename}`} title={attachments[0].filename} onClick={() => openImages(lightboxImages, 0)} className="block max-w-[280px] max-h-[280px] overflow-hidden rounded-2xl border cursor-zoom-in transition-opacity hover:opacity-95" style={{ borderColor: 'var(--mc-border)' }}>
                      <img src={attachments[0].url} alt={attachments[0].filename} className="max-w-[280px] max-h-[280px] rounded-2xl object-cover block" loading="lazy" decoding="async" />
                    </button>
                  ) : (
                    <div className="grid grid-cols-2 gap-1.5 max-w-[300px]">
                      {attachments.slice(0, 4).map((attachment, index) => (
                        <button type="button" key={attachment.id} aria-label={`预览图片 ${attachment.filename}`} title={attachment.filename} onClick={() => openImages(lightboxImages, index)} className="block overflow-hidden rounded-xl border cursor-zoom-in transition-opacity hover:opacity-95" style={{ borderColor: 'var(--mc-border)' }}>
                          <img src={attachment.url} alt={attachment.filename} className="h-32 w-full rounded-xl object-cover block" loading="lazy" decoding="async" />
                        </button>
                      ))}
                    </div>
                  )
                )}
                {message.content.trim() && <div className="max-w-[76%] rounded-3xl px-4 py-2.5 text-[14px] leading-relaxed whitespace-pre-wrap break-words" style={{ background: 'var(--mc-surface)' }}>{message.content}</div>}
                {message.delivery_status && message.delivery_status !== 'complete' && <p className="mc-delivery">{deliveryLabel[message.delivery_status]}</p>}
                {message.memory_events?.map(event => event.undone ? null : (
                  <div key={event.memory.id} className="flex items-center gap-2 text-xs px-2" style={{ color: 'var(--mc-fg-muted)' }}>
                    <span>{event.action === 'UPDATE' ? '已更新记忆：' : '已记录记忆：'}{event.memory.content}</span>
                    <button type="button" onClick={() => void undoMessageMemory(event.memory.id, message.id).catch(error => setNotice('撤销失败：' + (error instanceof Error ? error.message : '未知错误')))} aria-label="撤销此条记忆" className="inline-flex shrink-0 whitespace-nowrap items-center gap-1 underline cursor-pointer hover:opacity-80"><RotateCcw size={11} strokeWidth={1.75} aria-hidden="true" />撤销</button>
                  </div>
                ))}
              </div>
            );
          })() : (
            <div key={message.clientKey || message.id} className="group flex items-start gap-3.5">
              <div className="w-7 h-7 rounded-full border flex items-center justify-center shrink-0 mt-0.5" style={{ background: 'var(--mc-surface)', borderColor: 'var(--mc-border)' }}><Layers size={13} strokeWidth={1.75} aria-hidden="true" /></div>
              <div className="flex-1 min-w-0 space-y-2">
                <ContextSources items={message.memory_refs} />
                <SynergyTraceBadge message={message} />
                {message.tool_calls && message.tool_calls.length > 0 && <div className="flex flex-wrap gap-1.5">{message.tool_calls.map(toolCall => <div key={toolCall.call_id} className="inline-flex items-center gap-1.5 px-2.5 py-1 rounded-lg border text-xs" style={{ background: 'var(--mc-surface)', borderColor: 'var(--mc-border)', color: 'var(--mc-fg-muted)' }}><Wrench size={12} strokeWidth={1.75} aria-hidden="true" /><span className="font-mono">{toolCall.name}</span><span className="text-[11px]">{toolCall.status === 'running' ? '执行中...' : toolCall.status === 'error' ? '执行失败' : '已完成'}</span></div>)}</div>}
                <MarkdownRenderer content={message.content} streaming={message.streaming} onImageClick={image => openImages([{ url: image.url, alt: image.alt, filename: image.filename }], 0)} />
                {message.note_updates?.filter(item => !item.undone).map(({ note }) => <div key={note.id} className="flex flex-wrap items-center gap-x-2 gap-y-1 rounded-lg border px-2.5 py-1.5 text-xs" style={{ borderColor: 'var(--mc-border)', color: 'var(--mc-fg-muted)' }}><span>✦ 已自动更新 {note.space_id === ABOUT_ME_SPACE_ID ? '关于我.md' : '旧空间笔记'} · 「{note.heading}」</span>{note.space_id === ABOUT_ME_SPACE_ID ? <button type="button" onClick={() => { setHighlightedNoteId(note.id); setAboutMeReaderOpen(true); }} className="underline">看看改了什么</button> : <details><summary className="cursor-pointer underline">看看改了什么</summary><p className="whitespace-pre-wrap">{note.content}</p></details>}<button type="button" onClick={() => void undoAutoNoteUpdate(note, message.id)} className="underline">撤销</button></div>)}
                {!message.deliveryNote && Object.entries(message.postprocess_errors || {}).map(([stage, text]) => <p key={stage} role="status" className="mc-delivery">{text} 聊天正文已保存。</p>)}
                {message.deliveryNote && <p role="status" className="mc-delivery">{message.deliveryNote}</p>}
                {message.delivery_status && message.delivery_status !== 'complete' && <p className="mc-delivery">{deliveryLabel[message.delivery_status]}</p>}
                {!message.streaming && message.content && <div className="flex items-center gap-3 pt-0.5 text-xs" style={{ color: 'var(--mc-fg-muted)' }}>{message.model_used && <span>{message.model_used}</span>}<button type="button" onClick={() => void handleCopyMessage(message.id, message.content)} aria-label="复制回复内容" title="复制回复" className="opacity-0 group-hover:opacity-100 focus:opacity-100 inline-flex items-center gap-1 py-0.5 px-1.5 rounded cursor-pointer transition-opacity hover:opacity-85">{copiedMsgId === message.id ? <><Check size={12} strokeWidth={1.75} aria-hidden="true" /><span>已复制</span></> : <><Copy size={12} strokeWidth={1.75} aria-hidden="true" /><span>复制</span></>}</button></div>}
              </div>
            </div>
          ))}
        </div>
      </div>
      <div className="px-4 pb-4 pt-2 shrink-0"><div className="max-w-[740px] mx-auto"><ChatComposer placement="docked" readOnly={readOnly} /></div></div>
      {lightbox && <ImageLightbox images={lightbox.images} activeIndex={lightbox.activeIndex} onClose={() => setLightbox(null)} onNavigate={activeIndex => setLightbox(state => state ? { ...state, activeIndex } : state)} />}
    </>
  );
}
