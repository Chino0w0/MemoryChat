import { useEffect, useRef } from 'react';
import { ChevronLeft, ChevronRight, Download, X } from 'lucide-react';

export interface LightboxImage {
  url: string;
  alt: string;
  filename?: string;
}

interface ImageLightboxProps {
  images: LightboxImage[];
  activeIndex: number;
  onClose: () => void;
  onNavigate: (index: number) => void;
}

export function ImageLightbox({ images, activeIndex, onClose, onNavigate }: ImageLightboxProps) {
  const dialogRef = useRef<HTMLDialogElement | null>(null);
  const contentRef = useRef<HTMLDivElement | null>(null);
  const pointerStartRef = useRef<{ x: number; y: number } | null>(null);
  const current = images[Math.min(Math.max(activeIndex, 0), Math.max(images.length - 1, 0))];

  useEffect(() => {
    const dialog = dialogRef.current;
    if (!dialog || !current) return;
    if (!dialog.open) {
      if (typeof dialog.showModal === 'function') {
        try { dialog.showModal(); } catch { dialog.setAttribute('open', ''); }
      } else dialog.setAttribute('open', '');
    }
    const onCloseEvent = () => onClose();
    dialog.addEventListener('close', onCloseEvent);
    return () => dialog.removeEventListener('close', onCloseEvent);
  }, [current, onClose]);

  useEffect(() => {
    const dialog = dialogRef.current;
    if (!dialog || !current || typeof HTMLDialogElement === 'undefined') return;
    if ('closedBy' in HTMLDialogElement.prototype) return;
    const onPointerDown = (event: PointerEvent) => { pointerStartRef.current = { x: event.clientX, y: event.clientY }; };
    const onPointerUp = (event: PointerEvent) => {
      const start = pointerStartRef.current;
      pointerStartRef.current = null;
      if (!start || event.clientX !== start.x || event.clientY !== start.y || event.target !== dialog) return;
      const rect = contentRef.current?.getBoundingClientRect();
      if (!rect || event.clientX < rect.left || event.clientX > rect.right || event.clientY < rect.top || event.clientY > rect.bottom) {
        if (typeof dialog.close === 'function') dialog.close(); else { dialog.removeAttribute('open'); onClose(); }
      }
    };
    dialog.addEventListener('pointerdown', onPointerDown);
    dialog.addEventListener('pointerup', onPointerUp);
    return () => { dialog.removeEventListener('pointerdown', onPointerDown); dialog.removeEventListener('pointerup', onPointerUp); };
  }, [current, onClose]);

  useEffect(() => {
    if (!current) return;
    const onKeyDown = (event: KeyboardEvent) => {
      if (event.key === 'ArrowLeft' && images.length > 1) { event.preventDefault(); onNavigate((activeIndex - 1 + images.length) % images.length); }
      if (event.key === 'ArrowRight' && images.length > 1) { event.preventDefault(); onNavigate((activeIndex + 1) % images.length); }
    };
    document.addEventListener('keydown', onKeyDown);
    return () => document.removeEventListener('keydown', onKeyDown);
  }, [activeIndex, current, images.length, onNavigate]);

  if (!current) return null;
  const close = () => {
    const dialog = dialogRef.current;
    if (dialog?.open && typeof dialog.close === 'function') dialog.close();
    else { dialog?.removeAttribute('open'); onClose(); }
  };
  const navigate = (delta: number) => onNavigate((activeIndex + delta + images.length) % images.length);

  return (
    <dialog ref={dialogRef} className="mc-lightbox" aria-label="图片预览" {...({ closedby: 'any' } as Record<string, string>)}>
      <div ref={contentRef} className="flex min-h-0 flex-1 flex-col">
        <header className="flex items-center gap-3 px-4 py-3 text-sm text-white bg-black/35">
          <span className="min-w-0 flex-1 truncate">{current.filename || current.alt || '图片'}</span>
          <span className="shrink-0 text-white/70">{activeIndex + 1} / {images.length}</span>
          <a href={current.url} download={current.filename || 'image'} aria-label="下载原图" className="shrink-0 p-1.5 rounded-lg hover:bg-white/10" title="下载原图"><Download size={17} aria-hidden="true" /></a>
          <button type="button" aria-label="关闭预览" onClick={close} className="shrink-0 p-1.5 rounded-lg hover:bg-white/10 cursor-pointer"><X size={18} aria-hidden="true" /></button>
        </header>
        <div
          className="relative flex min-h-0 flex-1 items-center justify-center p-4"
          onClick={(event) => { if (event.target === event.currentTarget) close(); }}
        >
          {images.length > 1 && <button type="button" aria-label="上一张" onClick={() => navigate(-1)} className="absolute left-3 z-10 rounded-full p-2 text-white bg-black/45 hover:bg-black/65 cursor-pointer"><ChevronLeft size={22} aria-hidden="true" /></button>}
          <img src={current.url} alt={current.alt} className="max-h-full max-w-full rounded-xl object-contain shadow-2xl" />
          {images.length > 1 && <button type="button" aria-label="下一张" onClick={() => navigate(1)} className="absolute right-3 z-10 rounded-full p-2 text-white bg-black/45 hover:bg-black/65 cursor-pointer"><ChevronRight size={22} aria-hidden="true" /></button>}
        </div>
      </div>
    </dialog>
  );
}
