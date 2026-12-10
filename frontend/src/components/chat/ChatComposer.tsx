import { useEffect, useLayoutEffect, useRef, useState } from 'react';
import { ArrowUp, Blocks, EyeOff, Layers, Mic, MicOff, Paperclip, Square, X } from 'lucide-react';
import { resolveActivePersona } from '../../personas';
import { available, routeIssue } from '../../store/modelRouting';
import { useChatStore } from '../../store/useChatStore';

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
  const [listening, setListening] = useState(false);
  const textareaRef = useRef<HTMLTextAreaElement | null>(null);
  const skillsPopoverRef = useRef<HTMLDivElement | null>(null);
  const recognitionRef = useRef<BrowserSpeechRecognitionInstance | null>(null);

  const {
    incognito, streaming, providers, selectedProviderId, selectedModel, worker, drawerOpen,
    memories, skills, activeSkills, loading, loadFailed, health, presets, activePersonaId,
    noteSections, excludedNoteIdsByPersona, setNotice, setDrawerOpen, setSettingsOpen,
    toggleIncognito, toggleSkill, sendMessage, stopStreaming,
  } = useChatStore();

  const speechSupported = getSpeechRecognitionCtor() !== null;
  const spacesEnabled = health?.features?.spaces === true;
  const persona = resolveActivePersona(presets, activePersonaId);
  const hiddenNotes = new Set(excludedNoteIdsByPersona[persona.id] ?? []);
  const enabledMemCount = spacesEnabled
    ? noteSections.filter(note => note.status === 'active' && !hiddenNotes.has(note.id)).length
    : memories.filter(memory => memory.is_enabled && memory.recall_origin !== 'unreviewed').length;
  const popoverPositionClass = placement === 'docked' ? 'bottom-full mb-2 left-0' : 'top-full mt-2 left-0';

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

  const submitCurrent = async () => {
    const text = input.trim();
    if (!text || streaming || loading || loadFailed || readOnly) return;
    const issue = routeIssue(providers, selectedProviderId, selectedModel, worker, incognito);
    if (issue) {
      setNotice(issue);
      setSettingsOpen(true);
      return;
    }
    setSkillsMenuOpen(false);
    await sendMessage(text, () => setInput(previous => previous.trim() === text ? '' : previous));
  };

  return (
    <div
      className="w-full rounded-3xl border px-3.5 pt-3 pb-2.5 shadow-xs transition-colors text-left"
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

      <textarea
        ref={textareaRef}
        rows={2}
        value={input}
        onChange={(event) => setInput(event.target.value)}
        onKeyDown={(event) => {
          if (event.key === 'Enter' && !event.shiftKey && !event.nativeEvent.isComposing) {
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
          <button type="button" disabled aria-label="附件扩展槽" title="附件（二期扩展槽）" className="w-8 h-8 rounded-lg flex items-center justify-center opacity-45 cursor-not-allowed" style={{ color: 'var(--mc-fg-muted)' }}>
            <Paperclip size={16} strokeWidth={1.75} aria-hidden="true" />
          </button>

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
              disabled={!input.trim() || loading || loadFailed || readOnly || !available(providers, selectedProviderId, selectedModel)}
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
