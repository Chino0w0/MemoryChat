export interface SlashCommand {
  id: string; trigger: string; label: string; description: string; template: string;
}

export const slashCommands: SlashCommand[] = [
  { id: 'review', trigger: '/复盘', label: '三段式复盘', description: '按结论—证据—下一步结构复盘', template: '按「结论—证据—下一步」帮我复盘下面这件事：\n' },
  { id: 'audit', trigger: '/审查', label: '代码审查', description: '从正确性、边界、性能、安全审代码', template: '请从正确性、边界条件、性能与安全性四个角度审查这段代码：\n' },
  { id: 'breakdown', trigger: '/拆解', label: '任务拆解', description: '拆成可执行步骤并标依赖与风险', template: '请把下面的目标拆解成可执行的小步骤，并标出依赖和风险：\n' },
  { id: 'compare', trigger: '/对比', label: '方案对比', description: '用表格对比优缺点与建议选择', template: '请用表格对比下面几个方案的优缺点、适用场景与建议选择：\n' },
  { id: 'vent', trigger: '/树洞', label: '情绪树洞', description: '先接住情绪，暂时别急着给建议', template: '我想先吐个槽，你先听我说、帮我接住情绪，暂时别急着给建议：\n' },
  { id: 'summary', trigger: '/总结', label: '要点提炼', description: '浓缩为 3–5 条要点和待办项', template: '请把下面内容浓缩成 3–5 条核心要点和待办项：\n' },
];

export function filterSlashCommands(rawInput: string): SlashCommand[] {
  const query = rawInput.replace(/^\//, '').toLocaleLowerCase();
  if (!query) return slashCommands;
  return slashCommands.filter(command => [command.trigger, command.label, command.description]
    .some(value => value.toLocaleLowerCase().includes(query)));
}
