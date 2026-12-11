import type { PendingImageAttachment } from '../types';

export const MAX_IMAGES_PER_MESSAGE = 4;
export const MAX_IMAGE_BYTES = 8 * 1024 * 1024;
export const MAX_RAW_IMAGE_BYTES = 25 * 1024 * 1024;
export const ALLOWED_IMAGE_TYPES = new Set(['image/png', 'image/jpeg', 'image/webp', 'image/gif']);
const MAX_IMAGE_DIMENSION = 1920;
const COMPRESS_AFTER_BYTES = 2 * 1024 * 1024;

function makeLocalId(): string {
  if (typeof crypto !== 'undefined' && typeof crypto.randomUUID === 'function') return crypto.randomUUID();
  return `img_${Date.now().toString(36)}_${Math.random().toString(36).slice(2)}`;
}

async function blobToBase64(blob: Blob): Promise<string> {
  if (typeof blob.arrayBuffer === 'function') {
    const bytes = new Uint8Array(await blob.arrayBuffer());
    let binary = '';
    const chunkSize = 0x8000;
    for (let offset = 0; offset < bytes.length; offset += chunkSize) {
      binary += String.fromCharCode(...bytes.subarray(offset, Math.min(offset + chunkSize, bytes.length)));
    }
    return btoa(binary);
  }
  return new Promise<string>((resolve, reject) => {
    const reader = new FileReader();
    reader.onload = () => {
      const result = typeof reader.result === 'string' ? reader.result : '';
      const comma = result.indexOf(',');
      resolve(comma >= 0 ? result.slice(comma + 1) : result);
    };
    reader.onerror = () => reject(new Error('无法读取图片文件。'));
    reader.readAsDataURL(blob);
  });
}

async function getImageDimensions(blob: Blob, dataUrl: string): Promise<{ width: number; height: number }> {
  if (typeof createImageBitmap === 'function') {
    try {
      const bitmap = await createImageBitmap(blob);
      const dimensions = { width: bitmap.width, height: bitmap.height };
      bitmap.close();
      return dimensions;
    } catch {
      // Fall through to the Image path; jsdom generally has neither decoder.
    }
  }
  if (typeof Image === 'undefined' || (typeof navigator !== 'undefined' && /jsdom/i.test(navigator.userAgent))) {
    return { width: 0, height: 0 };
  }
  return new Promise(resolve => {
    let settled = false;
    const done = (dims: { width: number; height: number }) => {
      if (settled) return;
      settled = true;
      window.clearTimeout(timer);
      resolve(dims);
    };
    const timer = window.setTimeout(() => done({ width: 0, height: 0 }), 1500);
    const image = new Image();
    image.onload = () => done({ width: image.naturalWidth || image.width || 0, height: image.naturalHeight || image.height || 0 });
    image.onerror = () => done({ width: 0, height: 0 });
    image.src = dataUrl;
  });
}

async function compressToJpeg(file: File, dataUrl: string, width: number, height: number): Promise<{ blob: Blob; width: number; height: number } | null> {
  if (typeof document === 'undefined' || typeof document.createElement !== 'function' || !width || !height) return null;
  const canvas = document.createElement('canvas');
  const context = canvas.getContext('2d');
  if (!context || typeof canvas.toBlob !== 'function') return null;
  const scale = Math.min(1, MAX_IMAGE_DIMENSION / Math.max(width, height));
  const targetWidth = Math.max(1, Math.round(width * scale));
  const targetHeight = Math.max(1, Math.round(height * scale));
  if (scale === 1 && file.size <= COMPRESS_AFTER_BYTES) return null;
  canvas.width = targetWidth;
  canvas.height = targetHeight;
  const image = typeof Image === 'undefined' ? null : new Image();
  if (!image) return null;
  const loaded = new Promise<boolean>(resolve => {
    image.onload = () => resolve(true);
    image.onerror = () => resolve(false);
  });
  image.src = dataUrl;
  if (!(await loaded)) return null;
  context.drawImage(image, 0, 0, targetWidth, targetHeight);
  const blob = await new Promise<Blob | null>(resolve => canvas.toBlob(resolve, 'image/jpeg', 0.86));
  if (!blob || blob.size >= file.size) return null;
  return { blob, width: targetWidth, height: targetHeight };
}

export async function prepareImageFile(file: File): Promise<PendingImageAttachment> {
  if (!ALLOWED_IMAGE_TYPES.has(file.type)) throw new Error('仅支持 PNG、JPEG、WebP 或 GIF 图片。');
  if (file.size > MAX_RAW_IMAGE_BYTES) throw new Error('单张图片原始体积不能超过 25 MB。');
  if (file.type === 'image/gif' && file.size > MAX_IMAGE_BYTES) throw new Error('单张图片不能超过 8 MB。');

  const originalData = await blobToBase64(file);
  const originalDataUrl = `data:${file.type};base64,${originalData}`;
  let blob: Blob = file;
  let mimeType = file.type;
  let filename = file.name || 'image';
  const detected = await getImageDimensions(file, originalDataUrl);
  let width = detected.width;
  let height = detected.height;

  if (file.type !== 'image/gif' && (width > MAX_IMAGE_DIMENSION || height > MAX_IMAGE_DIMENSION || file.size > COMPRESS_AFTER_BYTES)) {
    const compressed = await compressToJpeg(file, originalDataUrl, width, height);
    if (compressed) {
      blob = compressed.blob;
      mimeType = 'image/jpeg';
      width = compressed.width;
      height = compressed.height;
      const base = filename.replace(/\.[^.]+$/, '') || 'image';
      filename = `${base}.jpg`;
    }
  }
  if (blob.size > MAX_IMAGE_BYTES) throw new Error('单张图片不能超过 8 MB。');

  const dataBase64 = await blobToBase64(blob);
  let previewUrl = `data:${mimeType};base64,${dataBase64}`;
  if (typeof URL !== 'undefined' && typeof URL.createObjectURL === 'function') {
    try { previewUrl = URL.createObjectURL(blob); } catch { /* jsdom and restricted browsers can reject blob URLs */ }
  }
  const preparedFile = blob instanceof File && blob.type === mimeType && blob.name === filename
    ? blob
    : new File([blob], filename, { type: mimeType, lastModified: file.lastModified });
  return { localId: makeLocalId(), file: preparedFile, filename, mimeType, previewUrl, dataBase64, width, height, sizeBytes: blob.size };
}

export function revokePendingImages(items: readonly PendingImageAttachment[]): void {
  if (typeof URL === 'undefined' || typeof URL.revokeObjectURL !== 'function') return;
  for (const item of items) if (item.previewUrl.startsWith('blob:')) URL.revokeObjectURL(item.previewUrl);
}
