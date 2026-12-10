from __future__ import annotations

from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import PurePath
import re


SUPPORTED_DOC_EXTENSIONS = frozenset({'.md', '.markdown', '.txt'})
MAX_DOCUMENT_CHARS = 300_000

_ATX_HEADING = re.compile(r'^ {0,3}(#{1,6})(?:[ \t]+(.*)|$)')
_SETEXT_UNDERLINE = re.compile(r'^ {0,3}(=+|-+)[ \t]*$')
_FENCE = re.compile(r'^ {0,3}(`{3,}|~{3,})(.*)$')
_PARAGRAPH_BREAK = re.compile(r'\n[^\S\n]*\n')
_SENTENCE_END = re.compile(r'\n|[。！？；!?]+[”’」』）]*|[.;]+(?=\s|$)')


@dataclass(slots=True)
class DocChunk:
    chunk_index: int
    heading_path: str
    content: str


def _markdown_blocks(lines: list[str]) -> Iterator[tuple[int, str, bool]]:
    """Yield (heading level or 0, content, is fenced code) in source order."""
    paragraph: list[str] = []
    code: list[str] = []
    opener = ''
    for line in lines:
        fence = _FENCE.fullmatch(line)
        if opener:
            code.append(line)
            if (fence and fence[1].startswith(opener) and not fence[2].strip()):
                yield 0, '\n'.join(code), True
                code.clear()
                opener = ''
            continue

        if fence and (fence[1][0] == '~' or '`' not in fence[2]):
            if paragraph:
                yield 0, '\n'.join(paragraph).strip(), False
                paragraph.clear()
            opener = fence[1]
            code.append(line)
            continue

        heading = _ATX_HEADING.fullmatch(line)
        underline = _SETEXT_UNDERLINE.fullmatch(line) if paragraph else None
        if heading:
            if paragraph:
                yield 0, '\n'.join(paragraph).strip(), False
                paragraph.clear()
            title = re.sub(r'(?:^|[ \t]+)#+[ \t]*$', '', heading[2] or '').strip()
            yield len(heading[1]), title, False
        elif underline:
            yield (1 if underline[1][0] == '=' else 2), ' '.join(s.strip() for s in paragraph), False
            paragraph.clear()
        elif line.strip():
            paragraph.append(line)
        elif paragraph:
            yield 0, '\n'.join(paragraph).strip(), False
            paragraph.clear()

    if opener:  # An unclosed fence owns the remainder of the document.
        yield 0, '\n'.join(code), True
    elif paragraph:
        yield 0, '\n'.join(paragraph).strip(), False


def _split_long_text(text: str, limit: int, minimum: int) -> Iterator[str]:
    offset = 0
    remaining_min = max(1, minimum)
    while len(text) - offset > limit:
        # Search only the current window. Prefer sentence / line boundaries,
        # then whitespace, and use a hard split for uninterrupted long text.
        window = text[offset:offset + limit + 1]
        end = min(limit, max(limit // 2, len(text) - offset - remaining_min))
        start = max(1, min(remaining_min, end // 2))
        cut = max((match.end() for match in _SENTENCE_END.finditer(window)
                   if start <= match.end() <= end), default=0)
        if not cut:
            cut = max((i for i in range(start, end + 1) if window[i].isspace()), default=end)
        yield window[:cut].rstrip()
        offset += cut
        while offset < len(text) and text[offset].isspace():
            offset += 1
    if offset < len(text):
        yield text[offset:]


def _pack_parts(parts: list[str], limit: int, minimum: int) -> Iterator[str]:
    groups: list[list[str]] = []
    size = 0
    for part in parts:
        if not groups or size + 2 + len(part) > limit:
            groups.append([part])
            size = len(part)
        else:
            groups[-1].append(part)
            size += 2 + len(part)

    if len(groups) > 1 and size < minimum:
        previous, tail = groups[-2:]
        previous_size = len('\n\n'.join(previous))
        while len(previous) > 1 and size < minimum:
            move_size = len(previous[-1]) + 2
            if size + move_size > limit or previous_size - move_size < minimum:
                break
            tail.insert(0, previous.pop())
            previous_size -= move_size
            size += move_size
    for group in groups:
        yield '\n\n'.join(group)


def chunk_document(
    filename: str,
    text: str,
    *,
    max_chunk_chars: int = 900,
    min_chunk_chars: int = 60,
) -> list[DocChunk]:
    """Split document text; an individual fenced block may exceed the size target."""
    extension = PurePath(filename).suffix.lower()
    if extension not in SUPPORTED_DOC_EXTENSIONS:
        raise ValueError('Unsupported document extension')
    if len(text) > MAX_DOCUMENT_CHARS:
        raise ValueError(f'Document exceeds {MAX_DOCUMENT_CHARS} characters')
    if max_chunk_chars < 1 or min_chunk_chars < 0:
        raise ValueError('max_chunk_chars must be positive and min_chunk_chars non-negative')
    minimum = min(min_chunk_chars, max_chunk_chars // 2)
    text = text.replace('\r\n', '\n').replace('\r', '\n')
    chunks: list[DocChunk] = []
    headings: list[tuple[int, str]] = []
    parts: list[str] = []

    def flush() -> None:
        path = ' > '.join(title for _, title in headings if title)
        for content in _pack_parts(parts, max_chunk_chars, minimum):
            chunks.append(DocChunk(len(chunks), path, content))
        parts.clear()

    if extension == '.txt':
        blocks = ((0, p.strip(), False) for p in _PARAGRAPH_BREAK.split(text))
    else:
        blocks = _markdown_blocks(text.split('\n'))
    for level, value, fenced in blocks:
        if level:
            flush()
            while headings and headings[-1][0] >= level:
                headings.pop()
            headings.append((level, value))
        elif fenced:
            parts.append(value)
        elif value:
            parts.extend(_split_long_text(value, max_chunk_chars, minimum))
    flush()
    return chunks
