import { render, screen } from '@testing-library/react';
import { describe, expect, it } from 'vitest';
import { MarkdownRenderer, parseBlocks } from '../components/MarkdownRenderer';

describe('MarkdownRenderer 流式安全与 GFM 渲染', () => {
  it.each([
    '### ',
    '## ',
    '# ',
    '###### ',
    '- ',
    '* ',
    '1. ',
    '> ',
    '```',
    '```ts\nconst x = 1',
    '| 列1 | 列2 |\n|---|',
    '正文\n### \n下一行',
  ])('流式残缺片段 %j 不会陷入死循环', snippet => {
    const blocks = parseBlocks(snippet);
    expect(blocks.length).toBeGreaterThan(0);
    render(<MarkdownRenderer content={snippet} streaming />);
  });

  it('正确渲染 GFM 表格、分割线、斜体与删除线', () => {
    const md = [
      '## 架构取舍',
      '',
      '| 维度 | 方案 A | 方案 B |',
      '|---|---|---|',
      '| 速度 | **快** | *一般* |',
      '| 风险 | ~~高~~ | `低` |',
      '',
      '---',
      '',
      '##### 结论',
    ].join('\n');

    const { container } = render(<MarkdownRenderer content={md} />);
    expect(screen.getByRole('table')).toBeVisible();
    expect(screen.getByRole('columnheader', { name: '维度' })).toBeVisible();
    expect(screen.getByRole('cell', { name: '快' })).toBeVisible();
    expect(container.querySelector('hr')).toBeInTheDocument();
    expect(container.querySelector('em')).toHaveTextContent('一般');
    expect(container.querySelector('del')).toHaveTextContent('高');
    expect(screen.getByRole('heading', { name: '结论' })).toBeVisible();
  });
});
