import { useEffect, useLayoutEffect, useRef, useState } from 'react';
import { ArrowUp, Blocks, EyeOff, FileText, ImagePlus, Layers, MessageSquareText, Mic, MicOff, Pencil, Plus, Square, X } from 'lucide-react';
import { ABOUT_ME_SPACE_ID, resolveActivePersona } from '../../personas';
import { mergeTones, resolveActiveTone } from '../../tones';
import { available, routeIssue } from '../../store/modelRouting';
import { useChatStore } from '../../store/useChatStore';
import { MAX_IMAGES_PER_MESSAGE, prepareImageFile, revokePendingImages } from '../../utils/imageAttachment';
import type { PendingImageAttachment } from '../../types';
import { filterSlashCommands, type SlashCommand } from '../../slashCommands';

interface BrowserSpeechRecognitionResult {
  0: { transcript: string };
  isFinal?: boolean;
}

interface BrowserSpeechRecognitionEvent {
  results: ArrayLike<BrowserSpeechRecognitionResult>;
}

interface BrowserSpeechRecognitionInstance {
  lang: string;
  continuous: boolean;
  interimResults: boolean;
  onresult: ((event: BrowserSpeechRecognitionEvent) => void) | null;
  onerror: (() => void) | null;
  onend: (() => void) | null;
  start: () => void;
  stop: () => void;
}

type SpeechRecognitionCtor = new () => BrowserSpeechRecognitionInstance;

function getSpeechRecognitionCtor(): SpeechRecognitionCtor | null {
  if (typeof window === 'undefined') return null;
  const win = window as unknown as {
    SpeechRecognition?: SpeechRecognitionCtor;
    webkitSpeechRecognition?: SpeechRecognitionCtor;
  };
  return win.SpeechRecognition || win.webkitSpeechRecognition || null;
}

export function ChatComposer({ placement, readOnly }: { placement: 'centered' | 'docked'; readOnly: boolean }) {
  const [input, setInput] = useState('');
  const [skillsMenuOpen, setSkillsMenuOpen] = useState(false);
  const [toneMenuOpen, setToneMenuOpen] = useState(false);
  const [plusMenuOpen, setPlusMenuOpen] = useState(false);
  const [pendingImages, setPendingImages] = useState<PendingImageAttachment[]>([]);
  const [dragActive, setDragActive] = useState(false);
  const [listening, setListening] = useState(false);
  const [isComposing, setIsComposing] = useState(false);
  const [dismissedDraft, setDismissedDraft] = useState<string | null>(null);
  const [slashIndex, setSlashIndex] = useState(0);
  const textareaRef = useRef<HTMLTextAreaElement | null>(null);
  const skillsPopoverRef = useRef<HTMLDivElement | null>(null);
  const tonePopoverRef = useRef<HTMLDivElement | null>(null);
  const toneButtonRef = useRef<HTMLButtonElement | null>(null);
  const plusPopoverRef = useRef<HTMLDivElement | null>(null);
  const plusButtonRef = useRef<HTMLButtonElement | null>(null);
  const fileInputRef = useRef<HTMLInputElement | null>(null);
  const pendingImagesRef = useRef<PendingImageAttachment[]>([]);
  const recognitionRef = useRef<BrowserSpeechRecognitionInstance | null>(null);
  const slashListRef = useRef<HTMLDivElement | null>(null);

  const {
    incognito, streaming, providers, selectedProviderId, selectedModel, worker, drawerOpen,
    memories, skills, activeSkills, loading, loadFailed, health, presets, activePersonaId, builtinPersonaOverrides,
    noteSections, excludedNoteIdsByPersona, activeToneId, toneOverrides, customTones,
    setNotice, setDrawerOpen, setSettingsOpen, openDrawerTab, selectTone, setToneModalOpen,
    toggleIncognito, toggleSkill, sendMessage, stopStreaming,
  } = useChatStore();

  const speechSupported = getSpeechRecognitionCtor() !== null;
  const spacesEnabled = health?.features?.spaces === true;
  const persona = resolveActivePersona(presets, activePersonaId, ABOUT_ME_SPACE_ID, builtinPersonaOverrides);
  const tones = mergeTones(toneOverrides, customTones);
  const activeTone = resolveActiveTone(activeToneId, toneOverrides, customTones);
  const hiddenNotes = new Set(excludedNoteIdsByPersona[persona.id] ?? []);
  const enabledMemCount = spacesEnabled
    ? noteSections.filter(note => note.status === 'active' && !hiddenNotes.has(note.id)).length
    : memories.filter(memory => memory.is_enabled && memory.recall_origin !== 'unreviewed').length;
  const popoverPositionClass = placement === 'docked' ? 'bottom-full mb-2 left-0' : 'top-full mt-2 left-0';
  const canSend = Boolean(input.trim() || pendingImages.length > 0);
  // 仅在输入框开头的无空格斜杠草稿中显示快捷指令。
  const slashMatches = !isComposing && /^\/\S*$/.test(input) && dismissedDraft !== input ? filterSlashCommands(input) : [];
  const slashMenuVisible = slashMatches.length > 0;

  useEffect(() => {
    setSlashIndex(0);
  }, [input, isComposing, dismissedDraft, slashMatches.length]);

  useLayoutEffect(() => {
    const element = textareaRef.current;
    if (!element) return;
    element.style.height = 'auto';
    element.style.height = `${Math.min(Math.max(element.scrollHeight, 48), 192)}px`;
  }, [input]);

  useEffect(() => {
    if (!skillsMenuOpen) return;
    const onPointerDown = (event: PointerEvent) => {
      const target = event.target as Node | null;
      if (skillsPopoverRef.current && target && !skillsPopoverRef.current.contains(target)) setSkillsMenuOpen(false);
    };
    const onKeyDown = (event: KeyboardEvent) => {
      if (event.key === 'Escape') setSkillsMenuOpen(false);
    };
    document.addEventListener('pointerdown', onPointerDown);
    document.addEventListener('keydown', onKeyDown);
    return () => {
      document.removeEventListener('pointerdown', onPointerDown);
      document.removeEventListener('keydown', onKeyDown);
    };
  }, [skillsMenuOpen]);

  useEffect(() => {
    if (!toneMenuOpen) return;
    const onPointerDown = (event: PointerEvent) => {
      const target = event.target as Node | null;
      if (tonePopoverRef.current && target && !tonePopoverRef.current.contains(target)) {
        setToneMenuOpen(false);
        toneButtonRef.current?.focus();
      }
    };
    const onKeyDown = (event: KeyboardEvent) => {
      if (event.key === 'Escape') {
        setToneMenuOpen(false);
        toneButtonRef.current?.focus();
      }
    };
    document.addEventListener('pointerdown', onPointerDown);
    document.addEventListener('keydown', onKeyDown);
    return () => {
      document.removeEventListener('pointerdown', onPointerDown);
      document.removeEventListener('keydown', onKeyDown);
    };
  }, [toneMenuOpen]);

  useEffect(() => {
    pendingImagesRef.current = pendingImages;
  }, [pendingImages]);

  useEffect(() => {
    if (!plusMenuOpen) return;
    const onPointerDown = (event: PointerEvent) => {
      const target = event.target as Node | null;
      if (plusPopoverRef.current && target && !plusPopoverRef.current.contains(target)) { setPlusMenuOpen(false); plusButtonRef.current?.focus(); }
    };
    const onKeyDown = (event: KeyboardEvent) => {
      if (event.key === 'Escape') {
        setPlusMenuOpen(false);
        plusButtonRef.current?.focus();
      }
    };
    document.addEventListener('pointerdown', onPointerDown);
    document.addEventListener('keydown', onKeyDown);
    return () => {
      document.removeEventListener('pointerdown', onPointerDown);
      document.removeEventListener('keydown', onKeyDown);
    };
  }, [plusMenuOpen]);

  useEffect(() => () => revokePendingImages(pendingImagesRef.current), []);

  useEffect(() => () => {
    const recognition = recognitionRef.current;
    if (recognition) {
      recognition.onresult = null;
      recognition.onerror = null;
      recognition.onend = null;
      recognition.stop();
    }
  }, []);

  const toggleVoiceDraft = () => {
    const Ctor = getSpeechRecognitionCtor();
    if (!Ctor) return;
    if (listening && recognitionRef.current) {
      recognitionRef.current.stop();
      setListening(false);
      return;
    }
    try {
      const recognition = new Ctor();
      recognition.lang = 'zh-CN';
      recognition.continuous = false;
      recognition.interimResults = false;
      recognition.onresult = (event) => {
        const parts: string[] = [];
        for (let index = 0; index < event.results.length; index += 1) {
          const transcript = event.results[index]?.[0]?.transcript;
          if (transcript) parts.push(transcript);
        }
        const text = parts.join('').trim();
        if (text) setInput(previous => previous ? `${previous} ${text}` : text);
      };
      recognition.onerror = () => setListening(false);
      recognition.onend = () => setListening(false);
      recognitionRef.current = recognition;
      setListening(true);
      recognition.start();
    } catch {
      setListening(false);
    }
  };

  const addImageFiles = async (files: File[]) => {
    if (readOnly || files.length === 0) return;
    const availableSlots = MAX_IMAGES_PER_MESSAGE - pendingImages.length;
    const selected = files.slice(0, Math.max(0, availableSlots));
    if (files.length > availableSlots) setNotice('单条消息最多支持附带 4 张图片。');
    if (selected.length === 0) return;
    const prepared: PendingImageAttachment[] = [];
    for (const file of selected) {
      try { prepared.push(await prepareImageFile(file)); }
      catch (error) { setNotice(error instanceof Error ? error.message : '图片处理失败。'); }
    }
    if (prepared.length > 0) setPendingImages(current => [...current, ...prepared].slice(0, MAX_IMAGES_PER_MESSAGE));
  };

  const submitCurrent = async () => {
    const text = input.trim();
    if (!canSend || streaming || loading || loadFailed || readOnly) return;
    const issue = routeIssue(providers, selectedProviderId, selectedModel, worker, incognito);
    if (issue) {
      setNotice(issue);
      setSettingsOpen(true);
      return;
    }
    setSkillsMenuOpen(false);
    setToneMenuOpen(false);
    await sendMessage(text, () => {
      setInput(previous => previous.trim() === text ? '' : previous);
      setPendingImages([]);
    }, pendingImages);
  };

  return (
    <div
      className="relative w-full rounded-3xl border px-3.5 pt-3 pb-2.5 shadow-xs transition-colors text-left"
      onPaste={(event) => {
        const files = Array.from(event.clipboardData.items).map(item => item.kind === 'file' ? item.getAsFile() : null).filter((file): file is File => Boolean(file && file.type.startsWith('image/')));
        if (files.length > 0) { event.preventDefault(); void addImageFiles(files); }
      }}
      onDragOver={(event) => { if (Array.from(event.dataTransfer.items).some(item => item.kind === 'file')) { event.preventDefault(); setDragActive(true); } }}
      onDragLeave={(event) => { if (event.currentTarget === event.target) setDragActive(false); }}
      onDrop={(event) => { event.preventDefault(); setDragActive(false); void addImageFiles(Array.from(event.dataTransfer.files)); }}
      style={{ background: 'var(--mc-surface)', borderColor: 'var(--mc-border)', borderStyle: incognito ? 'dashed' : 'solid' }}
    >
      {activeSkills.length > 0 && (
        <div className="flex flex-wrap items-center gap-1.5 pb-2">
          {activeSkills.map(skillName => (
            <span key={skillName} className="inline-flex items-center gap-1 px-2 py-0.5 rounded-md border text-[11px] font-medium" style={{ background: 'var(--mc-bg)', borderColor: 'var(--mc-border)' }}>
              <Blocks size={11} strokeWidth={1.75} aria-hidden="true" />
              <span>{skillName}</span>
              <button type="button" aria-label={`移除技能 ${skillName}`} onClick={() => void toggleSkill(skillName)} className="cursor-pointer hover:opacity-80" style={{ color: 'var(--mc-fg-muted)' }}>
                <X size={11} strokeWidth={1.75} aria-hidden="true" />
              </button>
            </span>
          ))}
        </div>
      )}

      {pendingImages.length > 0 && (
        <div className="flex gap-2 overflow-x-auto pb-2" aria-label="待发送图片">
          {pendingImages.map(image => (
            <div key={image.localId} className="relative shrink-0">
              <img src={image.previewUrl} alt={image.filename} className="w-16 h-16 rounded-xl border object-cover" style={{ borderColor: 'var(--mc-border)' }} />
              <button type="button" aria-label={`移除图片 ${image.filename}`} onClick={() => {
                revokePendingImages([image]);
                setPendingImages(current => current.filter(item => item.localId !== image.localId));
              }} className="absolute right-0.5 top-0.5 w-5 h-5 rounded-full flex items-center justify-center bg-black/70 text-white cursor-pointer">
                <X size={12} strokeWidth={2} aria-hidden="true" />
              </button>
            </div>
          ))}
        </div>
      )}

      {dragActive && <div className="absolute inset-0 z-20 rounded-3xl border-2 border-dashed flex items-center justify-center text-sm font-medium" style={{ borderColor: 'var(--mc-primary)', background: 'color-mix(in srgb, var(--mc-bg) 88%, transparent)', color: 'var(--mc-primary)' }}>松开即可添加图片（最多 4 张）</div>}

      {slashMenuVisible && (
        <div ref={slashListRef} role="listbox" aria-label="快捷指令" className={`absolute ${placement === 'docked' ? 'bottom-full mb-2' : 'top-full mt-2'} left-0 right-0 z-30 rounded-2xl border p-1.5 shadow-xl`} style={{ background: 'var(--mc-elevated)', borderColor: 'var(--mc-border)' }}>
          {slashMatches.map((command: SlashCommand, index) => (
            <button key={command.id} type="button" role="option" aria-selected={index === slashIndex} aria-label={`${command.trigger} ${command.label}`} className="w-full rounded-xl px-3 py-2 text-left cursor-pointer" style={{ background: index === slashIndex ? 'var(--mc-surface)' : 'transparent', color: 'var(--mc-fg)' }} onMouseDown={event => event.preventDefault()} onClick={() => { setInput(command.template); setDismissedDraft(null); textareaRef.current?.focus(); }}>
              <span className="block text-sm font-medium">{command.trigger} · {command.label}</span>
              <span className="block text-xs mt-0.5" style={{ color: 'var(--mc-fg-muted)' }}>{command.description}</span>
            </button>
          ))}
        </div>
      )}

      <textarea
        ref={textareaRef}
        rows={2}
        value={input}
        onChange={(event) => {
          const next = event.target.value;
          setInput(next);
          if (next !== dismissedDraft) setDismissedDraft(null);
        }}
        onCompositionStart={() => setIsComposing(true)}
        onCompositionEnd={() => setIsComposing(false)}
        onKeyDown={(event) => {
          const composing = isComposing || event.nativeEvent.isComposing;
          // 快捷指令选择优先于普通回车发送，选中后只填充模板不自动发送。
          if (!composing && slashMenuVisible && (event.key === 'ArrowDown' || event.key === 'ArrowUp')) {
            event.preventDefault();
            setSlashIndex(current => (current + (event.key === 'ArrowDown' ? 1 : -1) + slashMatches.length) % slashMatches.length);
            return;
          }
          if (!composing && slashMenuVisible && (event.key === 'Enter' || event.key === 'Tab')) {
            event.preventDefault();
            const command = slashMatches[slashIndex];
            if (command) {
              setInput(command.template);
              setDismissedDraft(null);
              textareaRef.current?.focus();
            }
            return;
          }
          if (event.key === 'Escape' && slashMenuVisible) {
            event.preventDefault();
            setDismissedDraft(input);
            return;
          }
          if (event.key === 'Enter' && !event.shiftKey && !composing) {
            event.preventDefault();
            void submitCurrent();
          }
        }}
        placeholder={incognito ? '发送消息（记忆已关闭）…' : '发送消息...'}
        aria-label="消息输入框"
        className="w-full bg-transparent outline-none text-[14px] leading-relaxed resize-none"
      />

      <div className="flex items-center justify-between pt-2 gap-2">
        <div className="flex items-center gap-1.5 flex-wrap">
          <div ref={plusPopoverRef} className="relative">
            <button ref={plusButtonRef} type="button" aria-label="添加图片或参考资料" aria-haspopup="menu" aria-expanded={plusMenuOpen} title="添加图片或参考资料" onClick={() => setPlusMenuOpen(open => !open)} className="w-8 h-8 rounded-full flex items-center justify-center cursor-pointer transition-colors" style={{ background: plusMenuOpen ? 'var(--mc-bg)' : 'transparent', color: 'var(--mc-fg-muted)' }}>
              <Plus size={18} strokeWidth={1.9} aria-hidden="true" />
            </button>
            {plusMenuOpen && <div role="menu" aria-label="添加图片或参考资料" className={`absolute ${popoverPositionClass} w-64 rounded-2xl border p-1.5 shadow-xl z-30`} style={{ background: 'var(--mc-elevated)', borderColor: 'var(--mc-border)' }}>
              <button type="button" role="menuitem" onClick={() => { setPlusMenuOpen(false); fileInputRef.current?.click(); }} className="w-full flex items-center gap-3 rounded-xl px-3 py-2.5 text-left cursor-pointer hover:bg-[var(--mc-surface)]">
                <ImagePlus size={18} aria-hidden="true" /><span><span className="block text-sm font-medium">上传图片</span><span className="block text-[11px]" style={{ color: 'var(--mc-fg-muted)' }}>PNG / JPG / WebP / GIF，最多 4 张</span></span>
              </button>
              <button type="button" role="menuitem" onClick={() => { setPlusMenuOpen(false); openDrawerTab('documents'); }} className="w-full flex items-center gap-3 rounded-xl px-3 py-2.5 text-left cursor-pointer hover:bg-[var(--mc-surface)]">
                <FileText size={18} aria-hidden="true" /><span><span className="block text-sm font-medium">添加参考资料</span><span className="block text-[11px]" style={{ color: 'var(--mc-fg-muted)' }}>导入 .md / .txt 文档</span></span>
              </button>
            </div>}
            <input ref={fileInputRef} type="file" accept="image/png,image/jpeg,image/webp,image/gif" multiple className="hidden" onChange={(event) => { void addImageFiles(Array.from(event.target.files ?? [])); event.currentTarget.value = ''; }} />
          </div>

          <div ref={skillsPopoverRef} className="relative">
            <button
              type="button"
              aria-label="挂载技能"
              aria-expanded={skillsMenuOpen}
              title="挂载会话技能 (Skills)"
              onClick={() => setSkillsMenuOpen(open => !open)}
              className="h-8 px-2 rounded-lg border flex items-center gap-1.5 text-xs font-medium cursor-pointer transition-colors"
              style={{
                background: activeSkills.length > 0 || skillsMenuOpen ? 'var(--mc-bg)' : 'transparent',
                borderColor: activeSkills.length > 0 || skillsMenuOpen ? 'var(--mc-border)' : 'transparent',
                color: activeSkills.length > 0 ? 'var(--mc-fg)' : 'var(--mc-fg-muted)',
              }}
            >
              <Blocks size={15} strokeWidth={1.75} aria-hidden="true" />
              <span className="hidden sm:inline">技能</span>
              {activeSkills.length > 0 && <span className="font-mono text-[11px]">{activeSkills.length}</span>}
            </button>

            {skillsMenuOpen && (
              <div role="dialog" aria-label="技能选择列表" className={`absolute ${popoverPositionClass} w-72 rounded-xl border p-2 shadow-xl z-30`} style={{ background: 'var(--mc-elevated)', borderColor: 'var(--mc-border)' }}>
                <div className="px-2 py-1 text-[11px] font-semibold border-b mb-1" style={{ borderColor: 'var(--mc-border)', color: 'var(--mc-fg-muted)' }}>
                  会话技能 (Skills)
                </div>
                {skills.length === 0 ? (
                  <div className="px-2 py-4 text-center text-xs" style={{ color: 'var(--mc-fg-muted)' }}>暂无可用技能</div>
                ) : (
                  <div className="max-h-52 overflow-y-auto space-y-1">
                    {skills.map(skill => {
                      const checked = activeSkills.includes(skill.name);
                      return (
                        <label key={skill.name} className="flex items-start gap-2.5 px-2 py-1.5 rounded-lg cursor-pointer text-xs transition-colors" style={{ background: checked ? 'var(--mc-surface)' : 'transparent' }}>
                          <input type="checkbox" checked={checked} onChange={() => void toggleSkill(skill.name)} aria-label={`启用技能 ${skill.name}`} className="mt-0.5 rounded cursor-pointer" />
                          <div className="min-w-0 flex-1">
                            <div className="font-medium truncate">{skill.name}</div>
                            {skill.description && <div className="text-[11px] leading-snug line-clamp-2" style={{ color: 'var(--mc-fg-muted)' }}>{skill.description}</div>}
                          </div>
                        </label>
                      );
                    })}
                  </div>
                )}
              </div>
            )}
          </div>

          <div ref={tonePopoverRef} className="relative">
            <button
              ref={toneButtonRef}
              type="button"
              aria-label="选择说话语气"
              aria-haspopup="menu"
              aria-expanded={toneMenuOpen}
              title={`当前说话语气：${activeTone.name}（点击切换或编辑语气提示词）`}
              onClick={() => setToneMenuOpen(open => !open)}
              onKeyDown={(event) => {
                if (event.key === 'ArrowDown') {
                  event.preventDefault();
                  setToneMenuOpen(true);
                  window.requestAnimationFrame(() => {
                    tonePopoverRef.current?.querySelector<HTMLButtonElement>('[role="menuitemradio"]')?.focus();
                  });
                }
              }}
              className="h-7 px-2.5 rounded-full border inline-flex items-center gap-1.5 text-[11px] font-medium cursor-pointer transition-colors"
              style={{
                background: activeTone.id !== 'original' || toneMenuOpen ? 'var(--mc-bg)' : 'transparent',
                borderColor: activeTone.id !== 'original' || toneMenuOpen ? 'var(--mc-border)' : 'transparent',
                color: activeTone.id !== 'original' ? 'var(--mc-fg)' : 'var(--mc-fg-muted)',
              }}
            >
              <MessageSquareText size={13} strokeWidth={1.75} aria-hidden="true" />
              <span>语气 · {activeTone.name}</span>
            </button>

            {toneMenuOpen && (
              <div
                role="menu"
                aria-label="说话语气预设"
                onKeyDown={(event) => {
                  if (!['ArrowDown', 'ArrowUp', 'Home', 'End'].includes(event.key)) return;
                  const items = Array.from(event.currentTarget.querySelectorAll<HTMLButtonElement>('[role="menuitemradio"]'));
                  if (!items.length) return;
                  const current = items.indexOf(document.activeElement as HTMLButtonElement);
                  const next = event.key === 'Home' ? 0
                    : event.key === 'End' ? items.length - 1
                    : current < 0 ? 0
                    : (current + (event.key === 'ArrowUp' ? -1 : 1) + items.length) % items.length;
                  event.preventDefault();
                  items[next].focus({ preventScroll: true });
                }}
                className={`absolute ${popoverPositionClass} w-76 rounded-2xl border p-1.5 shadow-xl z-30`}
                style={{ background: 'var(--mc-elevated)', borderColor: 'var(--mc-border)' }}
              >
                <div className="px-2.5 py-1 text-[11px] font-semibold" style={{ color: 'var(--mc-fg-muted)' }}>
                  说话语气（可勾选，点右侧铅笔改提示词）
                </div>
                <div role="group" aria-label="内置与自定义语气" className="max-h-80 overflow-y-auto space-y-0.5 py-0.5">
                  {tones.map(tone => {
                    const selected = tone.id === activeTone.id;
                    return (
                      <div
                        key={tone.id}
                        className="flex items-center gap-1 rounded-xl px-1 py-0.5 transition-colors"
                        style={{ background: selected ? 'var(--mc-surface)' : 'transparent' }}
                      >
                        <button
                          type="button"
                          role="menuitemradio"
                          aria-checked={selected}
                          onClick={() => {
                            selectTone(tone.id);
                            setToneMenuOpen(false);
                            toneButtonRef.current?.focus();
                          }}
                          className="flex-1 min-w-0 flex items-start gap-2 rounded-lg px-2 py-1.5 text-left cursor-pointer"
                        >
                          <span aria-hidden="true" className="w-4 shrink-0 text-xs font-semibold pt-0.5" style={{ color: 'var(--mc-fg)' }}>
                            {selected ? '✓' : ''}
                          </span>
                          <span className="min-w-0 flex-1">
                            <span className="block text-xs font-medium truncate">{tone.name}</span>
                            <span className="block text-[11px] leading-snug truncate" style={{ color: 'var(--mc-fg-muted)' }}>{tone.summary}</span>
                          </span>
                        </button>
                        <button
                          type="button"
                          aria-label={`编辑语气 ${tone.name}`}
                          title="编辑语气提示词"
                          onClick={() => {
                            setToneMenuOpen(false);
                            setToneModalOpen(true, tone.id);
                          }}
                          className="p-1.5 rounded-lg shrink-0 opacity-65 hover:opacity-100 cursor-pointer"
                          style={{ color: 'var(--mc-fg-muted)' }}
                        >
                          <Pencil size={12} aria-hidden="true" />
                        </button>
                      </div>
                    );
                  })}
                </div>
                <hr aria-hidden="true" className="my-1 border-0 border-t" style={{ borderColor: 'var(--mc-border)' }} />
                <button
                  type="button"
                  role="menuitem"
                  onClick={() => {
                    setToneMenuOpen(false);
                    setToneModalOpen(true);
                  }}
                  className="w-full rounded-xl px-3 py-2 text-left text-xs font-medium cursor-pointer hover:bg-[var(--mc-surface)]"
                >
                  + 新建语气预设
                </button>
              </div>
            )}
          </div>

          <button
            type="button"
            onClick={() => setDrawerOpen(!drawerOpen)}
            aria-label="记忆感知状态"
            title={incognito ? '本轮不读取或整理记忆，聊天仍会保存' : '个人记忆感知已开启，点击管理记忆库'}
            className="h-7 px-2.5 rounded-full border inline-flex items-center gap-1.5 text-[11px] cursor-pointer transition-colors"
            style={{ background: 'var(--mc-bg)', borderColor: 'var(--mc-border)', color: incognito ? 'var(--mc-fg-muted)' : 'var(--mc-fg)' }}
          >
            {incognito ? <><EyeOff size={12} strokeWidth={1.75} aria-hidden="true" /><span>记忆已关闭</span></> : <><Layers size={12} strokeWidth={1.75} aria-hidden="true" /><span>记忆感知 · {enabledMemCount}</span></>}
          </button>
        </div>

        <div className="flex items-center gap-1.5 shrink-0">
          <button
            type="button"
            disabled={!speechSupported}
            onClick={toggleVoiceDraft}
            aria-label={listening ? '停止语音输入' : '语音输入'}
            aria-pressed={speechSupported ? listening : undefined}
            title={!speechSupported ? '当前浏览器不支持 Web Speech 语音输入' : listening ? '正在语音识别，点击停止' : '语音输入转文字草稿'}
            className="w-8 h-8 rounded-lg flex items-center justify-center transition-colors cursor-pointer disabled:opacity-40 disabled:cursor-not-allowed"
            style={{ background: listening ? 'var(--mc-bg)' : 'transparent', color: listening ? 'var(--mc-fg)' : 'var(--mc-fg-muted)' }}
          >
            {listening ? <MicOff size={16} strokeWidth={1.75} aria-hidden="true" /> : <Mic size={16} strokeWidth={1.75} aria-hidden="true" />}
          </button>

          {streaming ? (
            <button type="button" onClick={stopStreaming} aria-label="停止生成" title="停止生成" className="w-8 h-8 rounded-full flex items-center justify-center cursor-pointer transition-opacity hover:opacity-85" style={{ background: 'var(--mc-primary)', color: 'var(--mc-primary-fg)' }}>
              <Square size={12} fill="currentColor" strokeWidth={1.75} aria-hidden="true" />
            </button>
          ) : (
            <button
              type="button"
              onClick={() => void submitCurrent()}
              disabled={!canSend || loading || loadFailed || readOnly || !available(providers, selectedProviderId, selectedModel)}
              aria-label="发送消息"
              title="发送消息"
              className="w-8 h-8 rounded-full flex items-center justify-center cursor-pointer transition-opacity disabled:opacity-35"
              style={{ background: 'var(--mc-primary)', color: 'var(--mc-primary-fg)' }}
            >
              <ArrowUp size={16} strokeWidth={2} aria-hidden="true" />
            </button>
          )}
        </div>
      </div>
    </div>
  );
}
