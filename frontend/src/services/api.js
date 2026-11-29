/**
 * VisionInspect API client. All backend communication goes through here.
 * The base URL comes from VITE_API_BASE_URL (never hard-coded per deployment).
 */

export const API_BASE_URL = (import.meta.env.VITE_API_BASE_URL || 'http://localhost:8000').replace(/\/+$/, '');

const INSPECTION_TIMEOUT_MS = 120_000; // allows for Cloud Run cold starts
const DEFAULT_TIMEOUT_MS = 20_000;

export class ApiError extends Error {
  constructor(message, { status = 0, code = 'error', details = {} } = {}) {
    super(message);
    this.name = 'ApiError';
    this.status = status;
    this.code = code;
    this.details = details;
  }
}

async function request(path, { timeoutMs = DEFAULT_TIMEOUT_MS, signal, ...options } = {}) {
  const controller = new AbortController();
  const timer = setTimeout(() => controller.abort(new DOMException('timeout', 'TimeoutError')), timeoutMs);
  const onAbort = () => controller.abort(signal.reason);
  signal?.addEventListener('abort', onAbort, { once: true });

  let res;
  try {
    res = await fetch(`${API_BASE_URL}${path}`, { ...options, signal: controller.signal });
  } catch (err) {
    if (signal?.aborted) throw new ApiError('Request cancelled.', { code: 'cancelled' });
    if (controller.signal.aborted) {
      throw new ApiError('The server took too long to respond. It may be cold-starting — try again.', {
        code: 'timeout',
      });
    }
    throw new ApiError('Cannot reach the VisionInspect API. Check that the backend is running.', {
      code: 'network_error',
    });
  } finally {
    clearTimeout(timer);
    signal?.removeEventListener('abort', onAbort);
  }

  if (!res.ok) {
    let body = {};
    try {
      body = await res.json();
    } catch {
      /* non-JSON error body */
    }
    throw new ApiError(body.message || `Request failed with status ${res.status}.`, {
      status: res.status,
      code: body.error || 'http_error',
      details: body.details || {},
    });
  }
  return res;
}

const json = (res) => res.json();

export const api = {
  health: () => request('/health').then(json),
  categories: () => request('/api/v1/categories').then(json),
  metrics: (category = 'capsules') =>
    request(`/api/v1/metrics?category=${encodeURIComponent(category)}`).then(json),

  /** Upload an image (File/Blob) for inspection. Never sends a filesystem path. */
  inspect: (file, category, { signal } = {}) => {
    const form = new FormData();
    form.append('image', file, file.name || 'upload');
    form.append('category', category);
    return request('/api/v1/inspections', {
      method: 'POST',
      body: form,
      signal,
      timeoutMs: INSPECTION_TIMEOUT_MS,
    }).then(json);
  },

  getInspection: (id) => request(`/api/v1/inspections/${encodeURIComponent(id)}`).then(json),

  visualizationUrl: (id, kind) =>
    `${API_BASE_URL}/api/v1/inspections/${encodeURIComponent(id)}/visualization?kind=${kind}`,

  /** Fetch the PDF report and trigger a browser download. */
  downloadReport: async (id) => {
    const res = await request(`/api/v1/inspections/${encodeURIComponent(id)}/report`, { timeoutMs: 60_000 });
    const blob = await res.blob();
    const url = URL.createObjectURL(blob);
    const a = document.createElement('a');
    a.href = url;
    a.download = `visioninspect-${id.slice(0, 12)}.pdf`;
    document.body.appendChild(a);
    a.click();
    a.remove();
    setTimeout(() => URL.revokeObjectURL(url), 1000);
  },
};
