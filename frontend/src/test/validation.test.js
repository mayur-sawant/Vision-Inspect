import { describe, expect, it } from 'vitest';
import { validateImageFile } from '../utils/validation';

const file = (name, type, size) => {
  const f = new File(['x'], name, { type });
  Object.defineProperty(f, 'size', { value: size });
  return f;
};

describe('validateImageFile', () => {
  it('accepts JPEG, PNG and WebP', () => {
    expect(validateImageFile(file('a.jpg', 'image/jpeg', 1000)).ok).toBe(true);
    expect(validateImageFile(file('a.png', 'image/png', 1000)).ok).toBe(true);
    expect(validateImageFile(file('a.webp', 'image/webp', 1000)).ok).toBe(true);
  });

  it('accepts a known extension when the browser gives no MIME type', () => {
    expect(validateImageFile(file('scan.JPEG', '', 1000)).ok).toBe(true);
  });

  it('rejects missing, unsupported, empty and oversized files', () => {
    expect(validateImageFile(null).ok).toBe(false);
    expect(validateImageFile(file('a.gif', 'image/gif', 1000)).error).toMatch(/Unsupported/);
    expect(validateImageFile(file('notes.txt', 'text/plain', 10)).ok).toBe(false);
    expect(validateImageFile(file('a.png', 'image/png', 0)).error).toMatch(/empty/);
    expect(validateImageFile(file('a.png', 'image/png', 11 * 1024 * 1024), 10).error).toMatch(/limit is 10 MB/);
  });
});
