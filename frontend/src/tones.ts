export type TonePreset = { id: string; name: string; summary: string; prompt: string; isBuiltin: boolean };
export type ToneOverride = { name: string; summary: string; prompt: string };
export type ToneDraft = { name: string; summary: string; prompt: string };
export type ToneState = { activeToneId: string; overrides: Record<string, ToneOverride>; customTones: TonePreset[] };

export const TONES_KEY = 'memorychat_tones_v1';
export const DEFAULT_TONES: TonePreset[] = [
  { id: 'original', name: '原味', summary: '保留模型原生回复风格，不附加语气限制', prompt: '', isBuiltin: true },
  {
    id: 'human',
    name: '活人口语',
    summary: '像熟人微信聊天，彻底干掉 AI 腔与小作文',
    prompt: '像熟人发微信一样随口回消息，彻底去掉 AI 味和 DeepSeek 模板腔：1）严禁使用「不是X，是Y」「不是…而是…」「与其说…不如说…」「本质上/归根结底/顺带一提」等对比金句与套话；2）严禁使用破折号「——」、严禁生造概念词（如“交付前疲劳”“反馈回路”“认知负荷”）；3）严禁分点列清单、严禁加粗小标题（**…**）和“几点看法”；4）日常闲聊控制在 2～4 句、150 字以内，用平实大白话自然收尾，绝不在末尾加“如果你愿意/我可以帮你”之类客服追问。',
    isBuiltin: true,
  },
  {
    id: 'concise',
    name: '极简直给',
    summary: '零寒暄零废话，1～3 句直接给结论或动作',
    prompt: '极简高效风格：第一句直接给结论、原因或唯一最值当的动作，整段控制在 120 字以内。删掉全部寒暄、情绪复述、概念包装、破折号「——」与「不是X，是Y」排比；不列大纲小标题，绝不写“综上所述”“需要我帮你继续拆吗”。',
    isBuiltin: true,
  },
  {
    id: 'banter',
    name: '松弛损友',
    summary: '轻松带点真实吐槽，像老友聊天不说教',
    prompt: '像认识多年的损友发微信：嘴松、有烟火气、带点真实小吐槽，但不端架子也不说教。严禁分点列清单、严禁加粗小标题、严禁破折号「——」、严禁「不是X，是Y」金句和“多巴胺/真空区”这类装懂词；像正常人聊天一样 3～5 句说完（180 字内），说完就停，绝不端出“几个管用的招”或结尾客服追问。',
    isBuiltin: true,
  },
  {
    id: 'warm',
    name: '温和贴心',
    summary: '轻声短句接住情绪，不讲道理不列步骤',
    prompt: '像坐在旁边递杯热茶的朋友，用 2～4 句简短平实的口语轻轻接住对方情绪（150 字内）。严禁说教、严禁分析“原因在于/不是X是Y”、严禁用破折号「——」抒情、严禁输出“第一步/第二步”疗愈清单或“加油你最棒”鸡汤，也不要急着替对方规划明天。',
    isBuiltin: true,
  },
  {
    id: 'sharp',
    name: '犀利短评',
    summary: '直戳要害不找补，短促克制有判断',
    prompt: '短促克制、一针见血：直接给一个硬判断加一句最实在的理由，控制在 150 字以内。删掉客套缓冲、圆滑找补、破折号「——」、「不是X，是Y」对比排比与任何分点小作文；只针对事情本身不攻击人，不加结尾客套追问。',
    isBuiltin: true,
  },
];

function safeState(value: unknown): ToneState {
  if (!value || typeof value !== 'object' || Array.isArray(value)) return { activeToneId: 'original', overrides: {}, customTones: [] };
  const item = value as Record<string, unknown>;
  const overrides: Record<string, ToneOverride> = {};
  if (item.overrides && typeof item.overrides === 'object' && !Array.isArray(item.overrides)) {
    for (const [id, raw] of Object.entries(item.overrides)) {
      if (!raw || typeof raw !== 'object' || Array.isArray(raw)) continue;
      const data = raw as Record<string, unknown>;
      if (typeof data.name === 'string' && typeof data.summary === 'string' && typeof data.prompt === 'string') overrides[id] = { name: data.name, summary: data.summary, prompt: data.prompt };
    }
  }
  const customTones = Array.isArray(item.customTones) ? item.customTones.filter((tone): tone is TonePreset => Boolean(tone) && typeof tone === 'object' && !Array.isArray(tone) && typeof (tone as TonePreset).id === 'string' && typeof (tone as TonePreset).name === 'string' && typeof (tone as TonePreset).summary === 'string' && typeof (tone as TonePreset).prompt === 'string').map(tone => ({ ...tone, isBuiltin: false })) : [];
  return { activeToneId: typeof item.activeToneId === 'string' ? item.activeToneId : 'original', overrides, customTones };
}

export function loadToneState(): ToneState {
  if (typeof window === 'undefined') return { activeToneId: 'original', overrides: {}, customTones: [] };
  try { return safeState(JSON.parse(window.localStorage.getItem(TONES_KEY) ?? 'null')); } catch { return { activeToneId: 'original', overrides: {}, customTones: [] }; }
}
export function saveToneState(state: ToneState): void {
  try { window.localStorage.setItem(TONES_KEY, JSON.stringify(state)); } catch { /* in-memory state still works */ }
}
export function mergeTones(overrides: Record<string, ToneOverride> = {}, customTones: TonePreset[] = []): TonePreset[] {
  const builtins = DEFAULT_TONES.map(tone => ({ ...tone, ...(overrides[tone.id] ?? {}) }));
  return [...builtins, ...customTones.filter(tone => !DEFAULT_TONES.some(item => item.id === tone.id)).map(tone => ({ ...tone, isBuiltin: false }))];
}
export function resolveActiveTone(activeToneId: string, overrides: Record<string, ToneOverride> = {}, customTones: TonePreset[] = []): TonePreset {
  const tones = mergeTones(overrides, customTones);
  return tones.find(tone => tone.id === activeToneId) ?? tones[0];
}
export function getDefaultTone(id: string): TonePreset | undefined {
  const tone = DEFAULT_TONES.find(item => item.id === id);
  return tone ? { ...tone } : undefined;
}
