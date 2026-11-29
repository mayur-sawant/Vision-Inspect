/**
 * Browser-side session storage.
 *  - localStorage: lightweight inspection metadata (history list, KPIs).
 *  - IndexedDB:    full results incl. visualization images, so a result page
 *                  survives a reload even if the stateless backend restarted.
 * Nothing here is sent anywhere; it is per-browser only.
 */

const META_KEY = 'visioninspect.history.v1';
const MAX_ITEMS = 100;
const DB_NAME = 'visioninspect';
const STORE = 'results';
export const HISTORY_EVENT = 'visioninspect:history';

const memoryFallback = new Map();

function readMeta() {
  try {
    const raw = localStorage.getItem(META_KEY);
    const parsed = raw ? JSON.parse(raw) : [];
    return Array.isArray(parsed) ? parsed : [];
  } catch {
    return [];
  }
}

function writeMeta(items) {
  try {
    localStorage.setItem(META_KEY, JSON.stringify(items.slice(0, MAX_ITEMS)));
  } catch {
    /* quota or privacy mode: history just won't persist */
  }
  window.dispatchEvent(new Event(HISTORY_EVENT));
}

export function toMeta(result) {
  return {
    id: result.inspection_id,
    createdAt: result.created_at,
    category: result.category,
    prediction: result.prediction,
    score: result.anomaly_score,
    ratio: result.score_ratio,
    extent: result.anomaly_extent?.level,
    regions: result.regions?.length ?? 0,
    totalMs: result.processing_time?.total_ms,
    modelVersion: result.model?.version,
    fileName: result.fileName,
  };
}

export const history = {
  list: () => readMeta(),
  add(result) {
    const meta = toMeta(result);
    writeMeta([meta, ...readMeta().filter((m) => m.id !== meta.id)]);
  },
  remove(id) {
    writeMeta(readMeta().filter((m) => m.id !== id));
    deleteResult(id);
  },
  clear() {
    writeMeta([]);
    clearResults();
  },
};

function openDb() {
  return new Promise((resolve, reject) => {
    if (typeof indexedDB === 'undefined') return reject(new Error('IndexedDB unavailable'));
    const req = indexedDB.open(DB_NAME, 1);
    req.onupgradeneeded = () => req.result.createObjectStore(STORE, { keyPath: 'inspection_id' });
    req.onsuccess = () => resolve(req.result);
    req.onerror = () => reject(req.error);
  });
}

async function withStore(mode, fn) {
  const db = await openDb();
  return new Promise((resolve, reject) => {
    const tx = db.transaction(STORE, mode);
    const out = fn(tx.objectStore(STORE));
    tx.oncomplete = () => resolve(out?.result);
    tx.onerror = () => reject(tx.error);
  });
}

export async function saveResult(result) {
  memoryFallback.set(result.inspection_id, result);
  try {
    await withStore('readwrite', (s) => s.put(result));
    // Keep IndexedDB bounded to the same size as the metadata list.
    const keep = new Set(readMeta().map((m) => m.id));
    keep.add(result.inspection_id);
    const keys = await withStore('readonly', (s) => s.getAllKeys());
    await Promise.all((keys || []).filter((k) => !keep.has(k)).map((k) => deleteResult(k)));
  } catch {
    /* fall back to memory */
  }
}

export async function getResult(id) {
  try {
    const r = await withStore('readonly', (s) => s.get(id));
    if (r) return r;
  } catch {
    /* ignore */
  }
  return memoryFallback.get(id) || null;
}

export async function deleteResult(id) {
  memoryFallback.delete(id);
  try {
    await withStore('readwrite', (s) => s.delete(id));
  } catch {
    /* ignore */
  }
}

async function clearResults() {
  memoryFallback.clear();
  try {
    await withStore('readwrite', (s) => s.clear());
  } catch {
    /* ignore */
  }
}
