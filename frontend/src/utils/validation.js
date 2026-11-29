export const ACCEPTED_TYPES = ['image/jpeg', 'image/png', 'image/webp'];
export const ACCEPTED_EXTENSIONS = ['.jpg', '.jpeg', '.png', '.webp'];
export const MAX_UPLOAD_MB = Number(import.meta.env.VITE_MAX_UPLOAD_MB || 10);

/**
 * Client-side pre-check for UX only. The backend re-validates everything
 * (magic bytes, decode, dimensions) and is the source of truth.
 */
export function validateImageFile(file, maxMb = MAX_UPLOAD_MB) {
  if (!file) return { ok: false, error: 'Select an image to inspect.' };
  const name = (file.name || '').toLowerCase();
  const extOk = ACCEPTED_EXTENSIONS.some((ext) => name.endsWith(ext));
  const typeOk = ACCEPTED_TYPES.includes(file.type);
  if (!typeOk && !extOk) {
    return { ok: false, error: 'Unsupported file type. Use JPEG, PNG or WebP.' };
  }
  if (file.size === 0) return { ok: false, error: 'The selected file is empty.' };
  if (file.size > maxMb * 1024 * 1024) {
    return { ok: false, error: `File is ${(file.size / 1048576).toFixed(1)} MB — the limit is ${maxMb} MB.` };
  }
  return { ok: true, error: null };
}
