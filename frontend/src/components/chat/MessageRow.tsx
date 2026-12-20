import { memo, useCallback, useEffect, useRef, useState } from 'react';
import { Check, Copy, Layers, Pencil, RefreshCw, RotateCcw, Trash2, Wrench } from 'lucide-react';
import { ABOUT_ME_SPACE_ID } from '../../personas';
import type { ChatMessage, NoteSection } from '../../types';
import { ContextSources } from '../ContextSources';
import { MarkdownRenderer } from '../MarkdownRenderer';
import type { LightboxImage } from './ImageLightbox';
import { SynergyTraceBadge } from './SynergyTraceBadge';

const deliveryLabel = { failed: '本轮对话失败', cancelled: '本轮已取消', pending: '本轮尚未完成' };

function ReasoningCard({ reasoning, streaming, hasContent }: { reasoning: string; streaming: boolean; hasContent: boolean }) {
  const [open, setOpen] = useState(() => streaming && !hasContent);
  const manualToggleRef = useRef(false);

  useEffect(() => {
    if (manualToggleRef.current) return;
    if (streaming && !hasContent) setOpen(true);
    else if (hasContent) setOpen(false);
  }, [streaming, hasContent]);

  const charCount = Array.from(reasoning.trim()).length;
  const label = streaming ? '思考中…' : `已思考（${charCount} 字）`;

  return (
    <details
      className="mc-reasoning"
      open={open}
      onToggle={event => setOpen(event.currentTarget.open)}
    >
      <summary
        className="mc-reasoning-summary"
        onClick={() => { manualToggleRef.current = true; }}
      >
        <span className={streaming ? 'animate-pulse' : undefined}>{label}</span>
      </summary>
      {reasoning && <div className="mc-reasoning-body">{reasoning}</div>}
    </details>
  );
}

function DeleteConfirmControls({
  confirming,
  onAsk,
  onConfirm,
  onCancel,
}: {
  confirming: boolean;
  onAsk: () => void;
  onConfirm: () => void;
  onCancel: () => void;
}) {
  if (!confirming) {
    return (
      <button
        type="button"
        onClick={onAsk}
        aria-label="删除消息"
        title="删除消息"
        className="inline-flex items-center gap-1 py-0.5 px-1.5 rounded cursor-pointer transition-opacity hover:opacity-85"
      >
        <Trash2 size={12} strokeWidth={1.75} aria-hidden="true" />
        <span>删除</span>
      </button>
    );
  }
  return (
    <span
      className="inline-flex items-center gap-1"
      onKeyDown={event => { if (event.key === 'Escape') onCancel(); }}
    >
      <button
        type="button"
        aria-label="确认删除消息"
        onClick={onConfirm}
        className="px-1.5 py-0.5 rounded text-[11px] font-medium cursor-pointer"
        style={{ background: 'var(--mc-primary)', color: 'var(--mc-primary-fg)' }}
      >
        确认
      </button>
      <button
        type="button"
        aria-label="取消删除消息"
        onClick={onCancel}
        className="px-1.5 py-0.5 rounded border text-[11px] cursor-pointer"
        style={{ borderColor: 'var(--mc-border)', color: 'var(--mc-fg-muted)' }}
      >
        取消
      </button>
    </span>
  );
}

export interface MessageRowProps {
  message: ChatMessage;
  copied: boolean;
  readOnly: boolean;
  actionsDisabled: boolean;
  canRegenerate: boolean;
  onCopy: (messageId: string, text: string) => void;
  onOpenImages: (images: LightboxImage[], activeIndex: number) => void;
  onUndoMemory: (memoryId: string, messageId: string) => void;
  onUndoAutoNote: (note: NoteSection, messageId: string) => void;
  onOpenAboutMeNote: (noteId: string) => void;
  onDelete: (messageId: string) => void;
  onEditResend: (messageId: string, nextContent: string) => void;
  onRegenerate: (messageId: string) => void;
  onRetry: (messageId: string) => void;
}

export const MessageRow = memo(function MessageRow({
  message,
  copied,
  readOnly,
  actionsDisabled,
  canRegenerate,
  onCopy,
  onOpenImages,
  onUndoMemory,
  onUndoAutoNote,
  onOpenAboutMeNote,
  onDelete,
  onEditResend,
  onRegenerate,
  onRetry,
}: MessageRowProps) {
  const [editing, setEditing] = useState(false);
  const [draft, setDraft] = useState('');
  const [confirmDelete, setConfirmDelete] = useState(false);

  useEffect(() => {
    setConfirmDelete(false);
    setEditing(false);
  }, [message.id, actionsDisabled]);

  const handleMarkdownImageClick = useCallback(
    (image: { url: string; alt: string; filename?: string }) =>
      onOpenImages([{ url: image.url, alt: image.alt, filename: image.filename }], 0),
    [onOpenImages],
  );

  if (message.role === 'user') {
    const attachments = message.attachments ?? [];
    const lightboxImages = attachments.map(image => ({ url: image.url, alt: image.filename, filename: image.filename }));
    const hasDeliveryIssue = (message.delivery_status && message.delivery_status !== 'complete') || Boolean(message.deliveryNote);
    const canSubmitEdit = draft.trim().length > 0 || attachments.length > 0;
    const submitEdit = () => {
      if (!canSubmitEdit || actionsDisabled) return;
      const next = draft;
      setEditing(false);
      onEditResend(message.id, next);
    };

    return (
      <div className="group flex flex-col items-end gap-1.5">
        {attachments.length > 0 && (
          attachments.length === 1 ? (
            <button
              type="button"
              aria-label={`预览图片 ${attachments[0].filename}`}
              title={attachments[0].filename}
              onClick={() => onOpenImages(lightboxImages, 0)}
              className="block max-w-[280px] max-h-[280px] overflow-hidden rounded-2xl border cursor-zoom-in transition-opacity hover:opacity-95"
              style={{ borderColor: 'var(--mc-border)' }}
            >
              <img src={attachments[0].url} alt={attachments[0].filename} className="max-w-[280px] max-h-[280px] rounded-2xl object-cover block" loading="lazy" decoding="async" />
            </button>
          ) : (
            <div className="grid grid-cols-2 gap-1.5 max-w-[300px]">
              {attachments.slice(0, 4).map((attachment, index) => (
                <button
                  type="button"
                  key={attachment.id}
                  aria-label={`预览图片 ${attachment.filename}`}
                  title={attachment.filename}
                  onClick={() => onOpenImages(lightboxImages, index)}
                  className="block overflow-hidden rounded-xl border cursor-zoom-in transition-opacity hover:opacity-95"
                  style={{ borderColor: 'var(--mc-border)' }}
                >
                  <img src={attachment.url} alt={attachment.filename} className="h-32 w-full rounded-xl object-cover block" loading="lazy" decoding="async" />
                </button>
              ))}
            </div>
          )
        )}

        {editing ? (
          <div className="w-full max-w-[76%] rounded-2xl border p-3 space-y-2" style={{ background: 'var(--mc-elevated)', borderColor: 'var(--mc-border)' }}>
            <textarea
              aria-label="编辑消息内容"
              value={draft}
              onChange={event => setDraft(event.target.value)}
              onKeyDown={event => {
                if (event.key === 'Escape') {
                  event.preventDefault();
                  setEditing(false);
                } else if (event.key === 'Enter' && (event.ctrlKey || event.metaKey)) {
                  event.preventDefault();
                  submitEdit();
                }
              }}
              rows={Math.min(8, Math.max(2, draft.split('\n').length))}
              autoFocus
              className="w-full resize-y bg-transparent text-[14px] leading-relaxed outline-none"
              style={{ color: 'var(--mc-fg)' }}
            />
            <div className="flex items-center justify-end gap-2 text-xs">
              <button
                type="button"
                onClick={() => setEditing(false)}
                className="px-2.5 py-1 rounded-lg border cursor-pointer"
                style={{ borderColor: 'var(--mc-border)', color: 'var(--mc-fg-muted)' }}
              >
                取消
              </button>
              <button
                type="button"
                disabled={!canSubmitEdit || actionsDisabled}
                onClick={submitEdit}
                className="px-2.5 py-1 rounded-lg font-medium cursor-pointer disabled:opacity-40 disabled:cursor-not-allowed"
                style={{ background: 'var(--mc-primary)', color: 'var(--mc-primary-fg)' }}
              >
                保存并重发
              </button>
            </div>
          </div>
        ) : (
          message.content.trim() && (
            <div className="max-w-[76%] rounded-3xl px-4 py-2.5 text-[14px] leading-relaxed whitespace-pre-wrap break-words" style={{ background: 'var(--mc-surface)' }}>
              {message.content}
            </div>
          )
        )}

        {message.delivery_status && message.delivery_status !== 'complete' && (
          <p className="mc-delivery">{deliveryLabel[message.delivery_status]}</p>
        )}

        {!readOnly && !actionsDisabled && !editing && (
          <div
            className={`flex items-center gap-1.5 text-xs transition-opacity ${
              confirmDelete || hasDeliveryIssue ? 'opacity-100' : 'opacity-0 group-hover:opacity-100 focus-within:opacity-100'
            }`}
            style={{ color: 'var(--mc-fg-muted)' }}
          >
            {hasDeliveryIssue && (
              <button
                type="button"
                onClick={() => onRetry(message.id)}
                aria-label="重试发送"
                className="inline-flex items-center gap-1 py-0.5 px-2 rounded-md border cursor-pointer"
                style={{ borderColor: 'var(--mc-border)', color: 'var(--mc-fg)' }}
              >
                <RefreshCw size={11} strokeWidth={1.75} aria-hidden="true" />
                <span>重试</span>
              </button>
            )}
            <button
              type="button"
              onClick={() => { setConfirmDelete(false); setDraft(message.content); setEditing(true); }}
              aria-label="编辑消息"
              title="编辑并重发"
              className="inline-flex items-center gap-1 py-0.5 px-1.5 rounded cursor-pointer transition-opacity hover:opacity-85"
            >
              <Pencil size={12} strokeWidth={1.75} aria-hidden="true" />
              <span>编辑</span>
            </button>
            <DeleteConfirmControls
              confirming={confirmDelete}
              onAsk={() => setConfirmDelete(true)}
              onConfirm={() => { setConfirmDelete(false); onDelete(message.id); }}
              onCancel={() => setConfirmDelete(false)}
            />
          </div>
        )}

        {message.memory_events?.map(event => event.undone ? null : (
          <div key={event.memory.id} className="flex items-center gap-2 text-xs px-2" style={{ color: 'var(--mc-fg-muted)' }}>
            <span>{event.action === 'UPDATE' ? '已更新记忆：' : '已记录记忆：'}{event.memory.content}</span>
            <button
              type="button"
              onClick={() => onUndoMemory(event.memory.id, message.id)}
              aria-label="撤销此条记忆"
              className="inline-flex shrink-0 whitespace-nowrap items-center gap-1 underline cursor-pointer hover:opacity-80"
            >
              <RotateCcw size={11} strokeWidth={1.75} aria-hidden="true" />
              撤销
            </button>
          </div>
        ))}
      </div>
    );
  }

  const hasContent = Boolean(message.content);
  const showReasoning = Boolean(message.reasoning || message.reasoning_streaming);
  const showMarkdown = hasContent || (Boolean(message.streaming) && !message.reasoning_streaming);
  const failedOrIncomplete =
    message.delivery_status === 'failed' ||
    message.delivery_status === 'cancelled' ||
    message.delivery_status === 'pending' ||
    Boolean(message.deliveryNote && (!hasContent || message.deliveryNote === '已停止接收' || message.deliveryNote === '未收到保存确认'));
  const showActionBar = !message.streaming && (hasContent || failedOrIncomplete || showReasoning);
  const actionsAlwaysVisible = copied || confirmDelete || failedOrIncomplete;

  return (
    <div className="group flex items-start gap-3.5">
      <div className="w-7 h-7 rounded-full border flex items-center justify-center shrink-0 mt-0.5" style={{ background: 'var(--mc-surface)', borderColor: 'var(--mc-border)' }}>
        <Layers size={13} strokeWidth={1.75} aria-hidden="true" />
      </div>
      <div className="flex-1 min-w-0 space-y-2">
        <ContextSources items={message.memory_refs} />
        <SynergyTraceBadge message={message} />
        {message.tool_calls && message.tool_calls.length > 0 && (
          <div className="flex flex-wrap gap-1.5">
            {message.tool_calls.map(toolCall => (
              <div key={toolCall.call_id} className="inline-flex items-center gap-1.5 px-2.5 py-1 rounded-lg border text-xs" style={{ background: 'var(--mc-surface)', borderColor: 'var(--mc-border)', color: 'var(--mc-fg-muted)' }}>
                <Wrench size={12} strokeWidth={1.75} aria-hidden="true" />
                <span className="font-mono">{toolCall.name}</span>
                <span className="text-[11px]">{toolCall.status === 'running' ? '执行中...' : toolCall.status === 'error' ? '执行失败' : '已完成'}</span>
              </div>
            ))}
          </div>
        )}
        {showReasoning && (
          <ReasoningCard
            reasoning={message.reasoning ?? ''}
            streaming={Boolean(message.reasoning_streaming)}
            hasContent={hasContent}
          />
        )}
        {showMarkdown && (
          <MarkdownRenderer content={message.content} streaming={message.streaming} onImageClick={handleMarkdownImageClick} />
        )}
        {message.note_updates?.filter(item => !item.undone).map(({ note }) => {
          const sourceQuote = note.source_quote?.trim();
          return (
          <div key={note.id} className="flex flex-wrap items-center gap-x-2 gap-y-1 rounded-lg border px-2.5 py-1.5 text-xs" style={{ borderColor: 'var(--mc-border)', color: 'var(--mc-fg-muted)' }}>
            <span>✦ 已自动更新 {note.space_id === ABOUT_ME_SPACE_ID ? '关于我.md' : '旧空间笔记'} · 「{note.heading}」</span>
            {note.space_id === ABOUT_ME_SPACE_ID ? (
              <button type="button" onClick={() => onOpenAboutMeNote(note.id)} className="underline">看看改了什么</button>
            ) : (
              <details>
                <summary className="cursor-pointer underline">看看改了什么</summary>
                <p className="whitespace-pre-wrap">{note.content}</p>
              </details>
            )}
            <button type="button" onClick={() => onUndoAutoNote(note, message.id)} className="underline">撤销</button>
            {sourceQuote && <p className="basis-full text-[11px] leading-relaxed break-words line-clamp-2" title={sourceQuote}>原话：“{sourceQuote}”</p>}
          </div>
          );
        })}
        {!message.deliveryNote && Object.entries(message.postprocess_errors || {}).map(([stage, text]) => (
          <p key={stage} role="status" className="mc-delivery">{text} 聊天正文已保存。</p>
        ))}
        {message.deliveryNote && <p role="status" className="mc-delivery">{message.deliveryNote}</p>}
        {message.delivery_status && message.delivery_status !== 'complete' && (
          <p className="mc-delivery">{deliveryLabel[message.delivery_status]}</p>
        )}
        {!message.streaming && failedOrIncomplete && !readOnly && canRegenerate && (
          <div className="pt-0.5">
            <button
              type="button"
              disabled={actionsDisabled}
              onClick={() => onRetry(message.id)}
              aria-label="重试生成"
              className="inline-flex items-center gap-1.5 rounded-lg border px-2.5 py-1 text-xs font-medium cursor-pointer disabled:opacity-40 disabled:cursor-not-allowed"
              style={{ background: 'var(--mc-elevated)', borderColor: 'var(--mc-border)', color: 'var(--mc-fg)' }}
            >
              <RefreshCw size={12} strokeWidth={1.75} aria-hidden="true" />
              <span>重试</span>
            </button>
          </div>
        )}
        {showActionBar && (
          <div className="flex flex-wrap items-center gap-2 pt-0.5 text-xs" style={{ color: 'var(--mc-fg-muted)' }}>
            {message.model_used && hasContent && <span>{message.model_used}</span>}
            <div className={`inline-flex items-center gap-1 transition-opacity ${actionsAlwaysVisible ? 'opacity-100' : 'opacity-0 group-hover:opacity-100 focus-within:opacity-100'}`}>
              {hasContent && (
                <button
                  type="button"
                  onClick={() => onCopy(message.id, message.content)}
                  aria-label="复制回复内容"
                  title="复制回复"
                  className="inline-flex items-center gap-1 py-0.5 px-1.5 rounded cursor-pointer transition-opacity hover:opacity-85"
                >
                  {copied ? (
                    <><Check size={12} strokeWidth={1.75} aria-hidden="true" /><span>已复制</span></>
                  ) : (
                    <><Copy size={12} strokeWidth={1.75} aria-hidden="true" /><span>复制</span></>
                  )}
                </button>
              )}
              {!readOnly && !actionsDisabled && canRegenerate && !failedOrIncomplete && (
                <button
                  type="button"
                  onClick={() => onRegenerate(message.id)}
                  aria-label="重新生成回复"
                  title="重新生成"
                  className="inline-flex items-center gap-1 py-0.5 px-1.5 rounded cursor-pointer transition-opacity hover:opacity-85"
                >
                  <RefreshCw size={12} strokeWidth={1.75} aria-hidden="true" />
                  <span>重新生成</span>
                </button>
              )}
              {!readOnly && !actionsDisabled && (
                <DeleteConfirmControls
                  confirming={confirmDelete}
                  onAsk={() => setConfirmDelete(true)}
                  onConfirm={() => { setConfirmDelete(false); onDelete(message.id); }}
                  onCancel={() => setConfirmDelete(false)}
                />
              )}
            </div>
          </div>
        )}
      </div>
    </div>
  );
});
