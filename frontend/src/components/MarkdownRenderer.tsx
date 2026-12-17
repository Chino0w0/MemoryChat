import { memo, useState, type ReactNode } from 'react';
import { Check, Copy } from 'lucide-react';

type BlockNode =
  | { kind: 'code'; language: string; code: string }
  | { kind: 'heading'; level: 1 | 2 | 3 | 4 | 5 | 6; text: string }
  | { kind: 'hr' }
  | { kind: 'table'; headers: string[]; rows: string[][] }
  | { kind: 'blockquote'; lines: string[] }
  | { kind: 'ul'; items: string[] }
  | { kind: 'ol'; items: string[] }
  | { kind: 'paragraph'; lines: string[] };

const INLINE_TOKEN_RE = /(!\[[^\]]*\]\([^)\s]+\)|`[^`\n]+`|\*\*[^*\n]+\*\*|~~[^~\n]+~~|\*[^*\n]+\*|\[[^\]]+\]\([^)\s]+\))/g;
const FENCE_OPEN_RE = /^```([a-zA-Z0-9_+#.-]*)\s*$/;
const HEADING_RE = /^(#{1,6})\s+(\S.*)$/;
const HR_RE = /^\s*(?:---+|\*\*\*+|___+)\s*$/;
const TABLE_SEP_RE = /^\s*\|?\s*:?-{3,}:?\s*(?:\|\s*:?-{3,}:?\s*)+\|?\s*$/;

function isSafeHttpUrl(url: string): boolean {
  return /^https?:\/\//i.test(url.trim());
}

export function isSafeImageUrl(url: string): boolean {
  const value = url.trim();
  return /^https?:\/\//i.test(value) || /^\/api\/attachments\/att_[0-9a-f]{16}$/.test(value);
}

function splitTableRow(line: string): string[] {
  const trimmed = line.trim().replace(/^\|/, '').replace(/\|$/, '');
  return trimmed.split('|').map(cell => cell.trim());
}

function isTableStart(lines: string[], index: number): boolean {
  if (index + 1 >= lines.length) return false;
  const header = lines[index];
  const separator = lines[index + 1];
  return header.includes('|') && TABLE_SEP_RE.test(separator);
}

function isBlockStart(lines: string[], index: number): boolean {
  const line = lines[index];
  return (
    line.trim() === '' ||
    FENCE_OPEN_RE.test(line.trim()) ||
    HEADING_RE.test(line) ||
    HR_RE.test(line) ||
    isTableStart(lines, index) ||
    /^>\s?/.test(line) ||
    /^\s*[-*]\s+/.test(line) ||
    /^\s*\d+\.\s+/.test(line)
  );
}

function renderInline(text: string, keyPrefix: string, onImageClick?: (img: { url: string; alt: string; filename?: string }) => void): ReactNode[] {
  const parts = text.split(INLINE_TOKEN_RE);
  const nodes: ReactNode[] = [];

  parts.forEach((part, idx) => {
    if (!part) return;
    const key = `${keyPrefix}-${idx}`;

    const imageMatch = /^!\[([^\]]*)\]\(([^)\s]+)\)$/.exec(part);
    if (imageMatch) {
      const [, alt, url] = imageMatch;
      if (isSafeImageUrl(url)) {
        nodes.push(
          <button key={key} type="button" className="block max-w-full overflow-hidden rounded-xl text-left cursor-zoom-in" onClick={() => onImageClick?.({ url, alt, filename: alt || undefined })}>
            <img src={url} alt={alt} loading="lazy" decoding="async" className="max-h-[420px] max-w-full rounded-xl object-contain" />
          </button>,
        );
      } else nodes.push(part);
      return;
    }

    if (part.startsWith('`') && part.endsWith('`') && part.length >= 2) {
      nodes.push(
        <code
          key={key}
          className="px-1.5 py-0.5 rounded-md border font-mono text-[13px]"
          style={{ background: 'var(--mc-surface)', borderColor: 'var(--mc-border)' }}
        >
          {part.slice(1, -1)}
        </code>,
      );
      return;
    }

    if (part.startsWith('**') && part.endsWith('**') && part.length >= 4) {
      nodes.push(
        <strong key={key} className="font-semibold">
          {part.slice(2, -2)}
        </strong>,
      );
      return;
    }

    if (part.startsWith('~~') && part.endsWith('~~') && part.length >= 4) {
      nodes.push(
        <del key={key} className="opacity-75">
          {part.slice(2, -2)}
        </del>,
      );
      return;
    }

    if (part.startsWith('*') && part.endsWith('*') && part.length >= 3 && !part.startsWith('**')) {
      nodes.push(
        <em key={key} className="italic">
          {part.slice(1, -1)}
        </em>,
      );
      return;
    }

    const linkMatch = /^\[([^\]]+)\]\(([^)\s]+)\)$/.exec(part);
    if (linkMatch) {
      const [, label, href] = linkMatch;
      if (isSafeHttpUrl(href)) {
        nodes.push(
          <a
            key={key}
            href={href}
            target="_blank"
            rel="noopener noreferrer"
            className="underline underline-offset-2 hover:opacity-80"
          >
            {label}
          </a>,
        );
      } else {
        nodes.push(part);
      }
      return;
    }

    nodes.push(part);
  });

  return nodes;
}

export function parseBlocks(markdown: string): BlockNode[] {
  const lines = markdown.replace(/\r\n/g, '\n').split('\n');
  const blocks: BlockNode[] = [];
  let i = 0;

  while (i < lines.length) {
    const start = i;
    const line = lines[i];

    // Blank line separator
    if (!line.trim()) {
      i += 1;
      continue;
    }

    // Fenced code block
    const fenceMatch = FENCE_OPEN_RE.exec(line.trim());
    if (fenceMatch) {
      const language = fenceMatch[1] || 'text';
      const codeLines: string[] = [];
      i += 1;
      while (i < lines.length && !/^```\s*$/.test(lines[i].trim())) {
        codeLines.push(lines[i]);
        i += 1;
      }
      if (i < lines.length && /^```\s*$/.test(lines[i].trim())) {
        i += 1;
      }
      blocks.push({ kind: 'code', language, code: codeLines.join('\n') });
      continue;
    }

    // Horizontal rule
    if (HR_RE.test(line)) {
      blocks.push({ kind: 'hr' });
      i += 1;
      continue;
    }

    // Heading
    const headingMatch = HEADING_RE.exec(line);
    if (headingMatch) {
      const level = Math.min(headingMatch[1].length, 6) as 1 | 2 | 3 | 4 | 5 | 6;
      blocks.push({ kind: 'heading', level, text: headingMatch[2].trim() });
      i += 1;
      continue;
    }

    // GFM Table
    if (isTableStart(lines, i)) {
      const headers = splitTableRow(lines[i]);
      const rows: string[][] = [];
      i += 2;
      while (i < lines.length && lines[i].trim() !== '' && lines[i].includes('|') && !FENCE_OPEN_RE.test(lines[i].trim())) {
        rows.push(splitTableRow(lines[i]));
        i += 1;
      }
      blocks.push({ kind: 'table', headers, rows });
      continue;
    }

    // Blockquote
    if (/^>\s?/.test(line)) {
      const quoteLines: string[] = [];
      while (i < lines.length && /^>\s?/.test(lines[i])) {
        quoteLines.push(lines[i].replace(/^>\s?/, ''));
        i += 1;
      }
      blocks.push({ kind: 'blockquote', lines: quoteLines });
      continue;
    }

    // Unordered list
    if (/^\s*[-*]\s+/.test(line)) {
      const items: string[] = [];
      while (i < lines.length && /^\s*[-*]\s+/.test(lines[i])) {
        items.push(lines[i].replace(/^\s*[-*]\s+/, ''));
        i += 1;
      }
      blocks.push({ kind: 'ul', items });
      continue;
    }

    // Ordered list
    if (/^\s*\d+\.\s+/.test(line)) {
      const items: string[] = [];
      while (i < lines.length && /^\s*\d+\.\s+/.test(lines[i])) {
        items.push(lines[i].replace(/^\s*\d+\.\s+/, ''));
        i += 1;
      }
      blocks.push({ kind: 'ol', items });
      continue;
    }

    // Standard paragraph (guaranteed progress guard prevents infinite loop on partial streaming lines)
    const paraLines: string[] = [];
    while (i < lines.length && !isBlockStart(lines, i)) {
      paraLines.push(lines[i]);
      i += 1;
    }
    if (i === start) {
      paraLines.push(lines[i]);
      i += 1;
    }
    blocks.push({ kind: 'paragraph', lines: paraLines });
  }

  return blocks;
}

function CodeBlockCard({ language, code }: { language: string; code: string }) {
  const [copied, setCopied] = useState(false);

  const handleCopy = async () => {
    try {
      await navigator.clipboard?.writeText(code);
      setCopied(true);
      window.setTimeout(() => setCopied(false), 1800);
    } catch {
      setCopied(false);
    }
  };

  return (
    <div
      className="rounded-xl border overflow-hidden my-2.5"
      style={{ background: 'var(--mc-surface)', borderColor: 'var(--mc-border)' }}
    >
      <div
        className="flex items-center justify-between px-3.5 py-1.5 border-b text-xs"
        style={{ borderColor: 'var(--mc-border)', color: 'var(--mc-fg-muted)' }}
      >
        <span className="font-mono lowercase">{language || 'text'}</span>
        <button
          type="button"
          onClick={handleCopy}
          aria-label="复制代码"
          className="inline-flex items-center gap-1 px-1.5 py-0.5 rounded hover:opacity-80 cursor-pointer"
        >
          {copied ? (
            <>
              <Check size={12} strokeWidth={1.75} aria-hidden="true" />
              <span>已复制</span>
            </>
          ) : (
            <>
              <Copy size={12} strokeWidth={1.75} aria-hidden="true" />
              <span>复制</span>
            </>
          )}
        </button>
      </div>
      <pre className="p-3.5 overflow-x-auto text-[13px] leading-relaxed font-mono m-0">
        <code>{code}</code>
      </pre>
    </div>
  );
}

interface MarkdownRendererProps {
  content: string;
  streaming?: boolean;
  onImageClick?: (img: { url: string; alt: string; filename?: string }) => void;
}

/**
 * Pure React element Markdown & fenced code block renderer.
 * Every text fragment is mounted as a safe React text node with zero raw HTML injection.
 */
export const MarkdownRenderer = memo(function MarkdownRenderer({ content, streaming, onImageClick }: MarkdownRendererProps) {
  if (!content) {
    return streaming ? (
      <span className="inline-block text-sm animate-pulse" style={{ color: 'var(--mc-fg-muted)' }}>
        ...
      </span>
    ) : null;
  }

  const blocks = parseBlocks(content);

  return (
    <div className="space-y-3 text-[15px] leading-7 break-words">
      {blocks.map((block, bIdx) => {
        const blockKey = `blk-${bIdx}`;

        if (block.kind === 'code') {
          return <CodeBlockCard key={blockKey} language={block.language} code={block.code} />;
        }

        if (block.kind === 'hr') {
          return <hr key={blockKey} className="border-t my-3" style={{ borderColor: 'var(--mc-border)' }} />;
        }

        if (block.kind === 'table') {
          return (
            <div key={blockKey} className="overflow-x-auto my-2.5 rounded-xl border" style={{ borderColor: 'var(--mc-border)' }}>
              <table className="w-full border-collapse text-[13px] leading-6 text-left">
                <thead>
                  <tr style={{ background: 'var(--mc-surface)' }}>
                    {block.headers.map((header, hIdx) => (
                      <th
                        key={`${blockKey}-th-${hIdx}`}
                        className="px-3 py-2 font-semibold border-b"
                        style={{ borderColor: 'var(--mc-border)' }}
                      >
                        {renderInline(header, `${blockKey}-th-${hIdx}`, onImageClick)}
                      </th>
                    ))}
                  </tr>
                </thead>
                <tbody>
                  {block.rows.map((row, rIdx) => (
                    <tr key={`${blockKey}-tr-${rIdx}`} className="border-b last:border-b-0" style={{ borderColor: 'var(--mc-border)' }}>
                      {block.headers.map((_, cIdx) => (
                        <td key={`${blockKey}-td-${rIdx}-${cIdx}`} className="px-3 py-2 align-top">
                          {renderInline(row[cIdx] ?? '', `${blockKey}-td-${rIdx}-${cIdx}`, onImageClick)}
                        </td>
                      ))}
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          );
        }

        if (block.kind === 'heading') {
          const sizeClass =
            block.level === 1
              ? 'text-lg font-semibold mt-2'
              : block.level === 2
                ? 'text-base font-semibold mt-2'
                : 'text-[15px] font-semibold mt-1.5';
          return (
            <h3 key={blockKey} className={sizeClass}>
              {renderInline(block.text, blockKey, onImageClick)}
            </h3>
          );
        }

        if (block.kind === 'blockquote') {
          return (
            <blockquote
              key={blockKey}
              className="pl-3 border-l-2 space-y-1 text-[14px]"
              style={{ borderColor: 'var(--mc-border)', color: 'var(--mc-fg-muted)' }}
            >
              {block.lines.map((line, lIdx) => (
                <p key={`${blockKey}-q-${lIdx}`} className="m-0">
                  {renderInline(line, `${blockKey}-q-${lIdx}`, onImageClick)}
                </p>
              ))}
            </blockquote>
          );
        }

        if (block.kind === 'ul') {
          return (
            <ul key={blockKey} className="list-disc pl-5 space-y-1 my-1.5">
              {block.items.map((item, iIdx) => (
                <li key={`${blockKey}-ul-${iIdx}`}>{renderInline(item, `${blockKey}-ul-${iIdx}`, onImageClick)}</li>
              ))}
            </ul>
          );
        }

        if (block.kind === 'ol') {
          return (
            <ol key={blockKey} className="list-decimal pl-5 space-y-1 my-1.5">
              {block.items.map((item, iIdx) => (
                <li key={`${blockKey}-ol-${iIdx}`}>{renderInline(item, `${blockKey}-ol-${iIdx}`, onImageClick)}</li>
              ))}
            </ol>
          );
        }

        return (
          <p key={blockKey} className="m-0 whitespace-pre-wrap">
            {block.lines.map((line, lIdx) => (
              <span key={`${blockKey}-p-${lIdx}`}>
                {lIdx > 0 ? '\n' : ''}
                {renderInline(line, `${blockKey}-p-${lIdx}`, onImageClick)}
              </span>
            ))}
          </p>
        );
      })}
    </div>
  );
});
