export const fmtScore = (v, digits = 4) => (Number.isFinite(v) ? v.toFixed(digits) : '—');
export const fmtPct = (v, digits = 1) => (Number.isFinite(v) ? `${(v * 100).toFixed(digits)}%` : '—');
export const fmtMs = (v) => (Number.isFinite(v) ? (v >= 1000 ? `${(v / 1000).toFixed(2)} s` : `${Math.round(v)} ms`) : '—');
export const shortId = (id = '') => id.slice(0, 8).toUpperCase();

export function fmtDate(iso) {
  if (!iso) return '—';
  const d = new Date(iso);
  return d.toLocaleString(undefined, { dateStyle: 'medium', timeStyle: 'short' });
}

export function timeAgo(iso) {
  const s = Math.max(0, (Date.now() - new Date(iso).getTime()) / 1000);
  if (s < 60) return 'just now';
  if (s < 3600) return `${Math.floor(s / 60)}m ago`;
  if (s < 86400) return `${Math.floor(s / 3600)}h ago`;
  return `${Math.floor(s / 86400)}d ago`;
}

export const EXTENT_LABEL = { none: 'None', low: 'Low', medium: 'Medium', high: 'High' };
export const prettyCategory = (c = '') => c.replace(/_/g, ' ').replace(/\b\w/g, (m) => m.toUpperCase());
