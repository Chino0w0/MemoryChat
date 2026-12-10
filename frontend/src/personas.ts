import type { PresetInfo } from './types';

export const ABOUT_ME_SPACE_ID = 'coding';

export type PersonaProfile = {
  id: string;
  presetId?: string;
  name: string;
  tagline: string;
  style: string;
  viewpoint: string;
  isBuiltin: boolean;
};

const DEFAULT_PERSONAS: PersonaProfile[] = [
  {
    id: 'coding-assistant', presetId: 'coding-assistant', name: '理性编程搭档',
    tagline: '讲逻辑，也讲可执行的下一步',
    style: '像理性、务实的编程搭档：先厘清目标与约束，再给出清晰、可验证的建议。',
    viewpoint: '我会从你允许我读的维度里了解你的工作方式，帮你把问题拆成可以动手的步骤。', isBuiltin: true,
  },
  {
    id: 'gentle-friend', name: '温柔树洞朋友', tagline: '先听见你，再一起想办法',
    style: '像温柔、尊重边界的朋友：先倾听和回应情绪，不急着评价或给建议，再询问对方想聊什么。',
    viewpoint: '我会留意什么让你放松、什么让你为难。你没开放的维度，我不会主动阅读。', isBuiltin: true,
  },
  {
    id: 'code-review', presetId: 'code-review', name: '毒舌参谋', tagline: '直说盲点，不攻击人',
    style: '像直率、有一点幽默的参谋：指出盲点、权衡与风险，批评做法而非人格，并给出可行替代方案。',
    viewpoint: '我会用你开放的偏好来判断哪些取舍适合你，也会诚实提醒你哪里可能在绕远路。', isBuiltin: true,
  },
];

export const PERSONA_INSPIRATIONS = [
  { name: '哲学观察者', style: '用好奇和提问拆解默认假设，帮我看见不同解释，但不要急着下结论。' },
  { name: '严厉教练', style: '直接反馈，和我约定具体目标与检验标准；对事严格，对人尊重。' },
  { name: '轻松损友', style: '用轻松幽默的语气陪我聊；可以善意吐槽，但不要贬低我。' },
];

export function mergePersonas(presets: PresetInfo[], spaceId = ABOUT_ME_SPACE_ID): PersonaProfile[] {
  const scoped = presets.filter(preset => preset.space_id === spaceId);
  const defaults = DEFAULT_PERSONAS.map(persona => {
    const stored = scoped.find(preset => preset.id === persona.presetId);
    return { ...persona, style: stored?.system_style?.trim() || persona.style };
  });
  return [...defaults, ...scoped.filter(preset => !defaults.some(persona => persona.id === preset.id)).map(preset => ({
    id: preset.id, presetId: preset.id, name: preset.name,
    tagline: preset.system_style?.trim() || '自定义性格', style: preset.system_style?.trim() || '',
    viewpoint: preset.system_style?.trim() || '我只会读取你为这个性格开放的维度。', isBuiltin: preset.is_builtin === true,
  }))];
}

export function resolveActivePersona(presets: PresetInfo[], activePersonaId: string, spaceId = ABOUT_ME_SPACE_ID): PersonaProfile {
  const personas = mergePersonas(presets, spaceId);
  return personas.find(persona => persona.id === activePersonaId) ?? personas[0];
}

export function parseAboutMeMarkdown(raw: string): { heading: string; content: string }[] {
  const sections: { heading: string; content: string }[] = [];
  let heading: string | undefined;
  let lines: string[] = [];
  let fence: string | undefined;
  const flush = () => {
    const content = lines.join('\n').trim();
    if (heading !== undefined) {
      if (!content) throw new Error(`「${heading}」没有正文；若要删除该维度，请一并移除标题。`);
      sections.push({ heading, content });
    } else if (content) {
      throw new Error('请先用「## 维度名」标记每个维度的标题。');
    }
    lines = [];
  };
  for (const line of raw.split(/\r?\n/)) {
    const marker = /^ {0,3}(`{3,}|~{3,})(.*)$/.exec(line);
    if (fence) {
      lines.push(line);
      if (marker && marker[1][0] === fence[0] && marker[1].length >= fence.length && !marker[2].trim()) fence = undefined;
      continue;
    }
    if (marker) fence = marker[1];
    const title = !fence && /^ {0,3}##[ \t]+(\S.*)$/.exec(line);
    if (title) {
      flush();
      heading = title[1].trim();
    } else if (heading === undefined && !lines.length && /^\s*#\s+/.test(line)) {
      // 页面总标题不属于维度正文。
      continue;
    } else lines.push(line);
  }
  if (fence) throw new Error('有尚未结束的 Markdown 代码块。');
  flush();
  return sections;
}
