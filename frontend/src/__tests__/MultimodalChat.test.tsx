import { act, fireEvent, render, screen, waitFor } from '@testing-library/react';
import { beforeEach, describe, expect, it, vi } from 'vitest';
import { ChatComposer } from '../components/chat/ChatComposer';
import { ImageLightbox } from '../components/chat/ImageLightbox';
import { MessageList } from '../components/chat/MessageList';
import { Sidebar } from '../components/Sidebar';
import { MarkdownRenderer, isSafeImageUrl } from '../components/MarkdownRenderer';
import { useChatStore } from '../store/useChatStore';
import { MAX_IMAGE_BYTES, MAX_RAW_IMAGE_BYTES, prepareImageFile, revokePendingImages } from '../utils/imageAttachment';

function file(name: string, type: string, bytes = 4): File {
  return new File([new Uint8Array(bytes)], name, { type });
}

describe('multimodal image utilities and UI', () => {
  beforeEach(() => {
    vi.restoreAllMocks();
    useChatStore.setState({
      conversations: [],
      activeConvId: 'conv-mm',
      messages: [],
      providers: [{ id: 'p1', name: 'Test', base_url: 'http://127.0.0.1:11434/v1', models: ['m1'], is_enabled: true, has_key: false }],
      selectedProviderId: 'p1',
      selectedModel: 'm1',
      worker: { mode: 'follow' },
      incognito: false,
      streaming: false,
      loading: false,
      loadFailed: false,
      notice: '',
      drawerOpen: false,
      drawerTab: 'notebook',
      health: { features: { spaces: true, hybrid_index: true } },
    });
  });

  it('rejects unsupported MIME types, >25MB raw inputs, and oversized GIFs before memory reads', async () => {
    await expect(prepareImageFile(file('note.pdf', 'application/pdf'))).rejects.toThrow('仅支持 PNG、JPEG、WebP 或 GIF 图片。');
    await expect(prepareImageFile(file('huge.png', 'image/png', MAX_RAW_IMAGE_BYTES + 1))).rejects.toThrow('单张图片原始体积不能超过 25 MB。');
    await expect(prepareImageFile(file('large.gif', 'image/gif', MAX_IMAGE_BYTES + 1))).rejects.toThrow('单张图片不能超过 8 MB。');
  });

  it('uses a jsdom-safe data preview and revokes blob previews', async () => {
    const prepared = await prepareImageFile(file('small.png', 'image/png'));
    expect(prepared.mimeType).toBe('image/png');
    expect(prepared.previewUrl).toMatch(/^(blob:|data:image\/png;base64,)/);
    const originalRevoke = URL.revokeObjectURL;
    const revoke = vi.fn();
    Object.defineProperty(URL, 'revokeObjectURL', { value: revoke, configurable: true, writable: true });
    try {
      revokePendingImages([{ ...prepared, previewUrl: 'blob:example' }]);
      expect(revoke).toHaveBeenCalledWith('blob:example');
    } finally {
      Object.defineProperty(URL, 'revokeObjectURL', { value: originalRevoke, configurable: true, writable: true });
    }
  });

  it('accepts only safe Markdown image URLs', () => {
    expect(isSafeImageUrl('https://example.com/a.png')).toBe(true);
    expect(isSafeImageUrl('/api/attachments/att_0123456789abcdef')).toBe(true);
    expect(isSafeImageUrl('javascript:alert(1)')).toBe(false);
    expect(isSafeImageUrl('data:image/png;base64,abc')).toBe(false);
    const { container } = render(<MarkdownRenderer content="![safe](/api/attachments/att_0123456789abcdef) ![bad](javascript:alert(1))" />);
    expect(container.querySelector('img')).toHaveAttribute('src', '/api/attachments/att_0123456789abcdef');
    expect(container).toHaveTextContent('![bad](javascript:alert(1))');
  });

  it('renders a native dialog lightbox with navigation and download controls', async () => {
    const onClose = vi.fn();
    const onNavigate = vi.fn();
    render(<ImageLightbox images={[{ url: '/a.png', alt: 'A', filename: 'a.png' }, { url: '/b.png', alt: 'B', filename: 'b.png' }]} activeIndex={0} onClose={onClose} onNavigate={onNavigate} />);
    const dialog = screen.getByRole('dialog', { name: '图片预览' });
    expect(dialog).toHaveClass('mc-lightbox');
    expect(dialog).toHaveAttribute('closedby', 'any');
    expect(screen.getByRole('link', { name: '下载原图' })).toHaveAttribute('download', 'a.png');
    fireEvent.click(screen.getByRole('button', { name: '下一张' }));
    expect(onNavigate).toHaveBeenCalledWith(1);
    fireEvent.keyDown(document, { key: 'ArrowRight' });
    expect(onNavigate).toHaveBeenCalledWith(1);
    fireEvent.click(screen.getByRole('button', { name: '关闭预览' }));
    await waitFor(() => expect(onClose).toHaveBeenCalled());
  });

  it('opens Gemini + menu to jump to documents tab, enforces 4-image cap, and sends image-only turns', async () => {
    const calls: { url: string; method: string; body?: Record<string, unknown> }[] = [];
    vi.spyOn(globalThis, 'fetch').mockImplementation(async (input, init) => {
      const url = typeof input === 'string' ? input : input instanceof URL ? input.toString() : input.url;
      const method = init?.method || 'GET';
      const body = typeof init?.body === 'string' ? JSON.parse(init.body) as Record<string, unknown> : undefined;
      calls.push({ url, method, body });
      if (url === '/api/attachments' && method === 'POST') {
        return Response.json({
          id: 'att_0123456789abcdef', conversation_id: 'conv-mm', message_id: '',
          filename: String(body?.filename || 'pic.png'), mime_type: 'image/png',
          size_bytes: 4, width: 10, height: 10, url: '/api/attachments/att_0123456789abcdef',
        });
      }
      if (url === '/api/chat/stream' && method === 'POST') {
        const encoder = new TextEncoder();
        const stream = new ReadableStream({
          start(controller) {
            controller.enqueue(encoder.encode('event: text_delta\ndata: {"delta":"这是一张截图"}\n\nevent: done\ndata: {"message_id":"m2","source_message_id":"m1","model":"m1"}\n\n'));
            controller.close();
          },
        });
        return new Response(stream, { status: 200, headers: { 'Content-Type': 'text/event-stream' } });
      }
      return Response.json([]);
    });

    const { container } = render(<ChatComposer placement="docked" readOnly={false} />);
    fireEvent.click(screen.getByRole('button', { name: '添加图片或参考资料' }));
    expect(screen.getByRole('menuitem', { name: /上传图片/ })).toBeVisible();
    fireEvent.click(screen.getByRole('menuitem', { name: /添加参考资料/ }));
    expect(useChatStore.getState().drawerOpen).toBe(true);
    expect(useChatStore.getState().drawerTab).toBe('documents');

    const imgInput = container.querySelector('input[type="file"]');
    expect(imgInput).not.toBeNull();
    const fiveFiles = [1, 2, 3, 4, 5].map(i => file(`shot-${i}.png`, 'image/png'));
    fireEvent.change(imgInput!, { target: { files: fiveFiles } });
    await waitFor(() => expect(screen.getAllByRole('button', { name: /移除图片/ })).toHaveLength(4));
    expect(useChatStore.getState().notice).toContain('最多支持附带 4 张图片');

    // Remove 3 thumbnails so 1 remains, then send without typing text
    for (let i = 2; i <= 4; i += 1) {
      fireEvent.click(screen.getByRole('button', { name: `移除图片 shot-${i}.png` }));
    }
    expect(screen.getAllByRole('button', { name: /移除图片/ })).toHaveLength(1);
    const sendBtn = screen.getByRole('button', { name: '发送消息' });
    expect(sendBtn).not.toBeDisabled();
    fireEvent.click(sendBtn);

    await waitFor(() => expect(calls.some(c => c.url === '/api/chat/stream')).toBe(true));
    expect(calls.find(c => c.url === '/api/attachments')?.method).toBe('POST');
    expect(calls.find(c => c.url === '/api/chat/stream')?.body).toMatchObject({
      content: '',
      attachment_ids: ['att_0123456789abcdef'],
    });
  });

  it('renders Gemini right-aligned image grid above text pill, omits empty pill, and opens lightbox on click', () => {
    act(() => {
      useChatStore.setState({
        messages: [
          {
            id: 'u1', conversation_id: 'conv-mm', role: 'user', content: '',
            memory_refs: [], memory_events: [],
            attachments: [
              { id: 'att_0123456789abcdef', filename: 'a.png', mime_type: 'image/png', size_bytes: 10, width: 100, height: 100, url: '/api/attachments/att_0123456789abcdef' },
              { id: 'att_fedcba9876543210', filename: 'b.png', mime_type: 'image/png', size_bytes: 10, width: 100, height: 100, url: '/api/attachments/att_fedcba9876543210' },
            ],
          },
        ],
      });
    });
    render(<MessageList readOnly={false} />);
    const previewA = screen.getByRole('button', { name: '预览图片 a.png' });
    expect(previewA).toBeVisible();
    expect(previewA).toHaveAttribute('title', 'a.png');
    expect(screen.getByRole('button', { name: '预览图片 b.png' })).toHaveAttribute('title', 'b.png');
    fireEvent.click(previewA);
    expect(screen.getByRole('dialog', { name: '图片预览' })).toBeVisible();
    expect(screen.getByText('1 / 2')).toBeVisible();
  });

  it('requires inline two-step confirmation before deleting a sidebar conversation', () => {
    const removeConversation = vi.fn().mockResolvedValue(undefined);
    act(() => {
      useChatStore.setState({
        sidebarOpen: true,
        conversations: [
          {
            id: 'conv-del',
            title: '重要架构讨论',
            active_provider_id: 'p1',
            active_model: 'm1',
            active_skills: [],
            created_at: new Date().toISOString(),
            updated_at: new Date().toISOString(),
            memory_enabled: true,
          },
        ],
        activeConvId: 'conv-del',
        removeConversation,
      });
    });
    render(<Sidebar theme="light" onChangeTheme={vi.fn()} />);
    fireEvent.click(screen.getByRole('button', { name: '删除会话 重要架构讨论' }));
    expect(removeConversation).not.toHaveBeenCalled();
    fireEvent.click(screen.getByRole('button', { name: '取消删除会话' }));
    expect(removeConversation).not.toHaveBeenCalled();

    fireEvent.click(screen.getByRole('button', { name: '删除会话 重要架构讨论' }));
    fireEvent.click(screen.getByRole('button', { name: '确认删除会话 重要架构讨论' }));
    expect(removeConversation).toHaveBeenCalledTimes(1);
    expect(removeConversation).toHaveBeenCalledWith('conv-del');
  });

  it('cleans up already-uploaded unbound attachments when a multi-image upload batch partially fails', async () => {
    const calls: { url: string; method: string }[] = [];
    let uploadIndex = 0;
    vi.spyOn(globalThis, 'fetch').mockImplementation(async (input, init) => {
      const url = typeof input === 'string' ? input : input instanceof URL ? input.toString() : input.url;
      const method = init?.method || 'GET';
      calls.push({ url, method });
      if (url === '/api/attachments' && method === 'POST') {
        uploadIndex += 1;
        if (uploadIndex === 1) {
          return Response.json({
            id: 'att_0123456789abcdef', filename: 'ok.png', mime_type: 'image/png',
            size_bytes: 4, width: 10, height: 10, url: '/api/attachments/att_0123456789abcdef',
          });
        }
        return Response.json({ detail: '存储写入失败' }, { status: 500 });
      }
      return Response.json({ deleted: true });
    });
    const img1 = await prepareImageFile(file('ok.png', 'image/png'));
    const img2 = await prepareImageFile(file('bad.png', 'image/png'));
    const accepted = vi.fn();
    await useChatStore.getState().sendMessage('两张图', accepted, [img1, img2]);
    expect(accepted).not.toHaveBeenCalled();
    expect(useChatStore.getState().notice).toContain('图片上传失败');
    await waitFor(() => expect(calls).toContainEqual({ url: '/api/attachments/att_0123456789abcdef', method: 'DELETE' }));
  });
});
