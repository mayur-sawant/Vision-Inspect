/**
 * Semi-circular gauge of the anomaly score relative to the calibrated threshold.
 * The arc spans 0 .. 2x threshold; the threshold sits at the top (12 o'clock).
 */
export default function ScoreGauge({ score, threshold, anomalous }) {
  const ratio = threshold > 0 ? score / threshold : 0;
  const t = Math.max(0, Math.min(ratio / 2, 1)); // 0..1 along the arc
  const angle = Math.PI * (1 - t);
  const r = 80;
  const cx = 100;
  const cy = 100;
  const nx = cx + r * Math.cos(angle);
  const ny = cy - r * Math.sin(angle);
  const arc = (from, to) => {
    const a0 = Math.PI * (1 - from);
    const a1 = Math.PI * (1 - to);
    return `M ${cx + r * Math.cos(a0)} ${cy - r * Math.sin(a0)} A ${r} ${r} 0 0 1 ${cx + r * Math.cos(a1)} ${cy - r * Math.sin(a1)}`;
  };

  return (
    <div className="gauge" aria-label={`Anomaly score ${ratio.toFixed(2)} times threshold`}>
      <svg viewBox="0 0 200 118" width="100%">
        <defs>
          <linearGradient id="gauge-grad" x1="0" x2="1">
            <stop offset="0%" stopColor="var(--ok)" />
            <stop offset="48%" stopColor="#a3e635" />
            <stop offset="52%" stopColor="var(--warn)" />
            <stop offset="100%" stopColor="var(--danger)" />
          </linearGradient>
        </defs>
        <path d={arc(0, 1)} stroke="var(--line)" strokeWidth="14" fill="none" strokeLinecap="round" />
        <path d={arc(0, 1)} stroke="url(#gauge-grad)" strokeWidth="14" fill="none" strokeLinecap="round" opacity="0.28" />
        <path d={arc(0, Math.max(t, 0.001))} stroke="url(#gauge-grad)" strokeWidth="14" fill="none" strokeLinecap="round" className="gauge-fill" />
        <line x1={cx} y1={cy - r - 12} x2={cx} y2={cy - r + 12} stroke="var(--text)" strokeWidth="2" strokeDasharray="3 2" />
        <text x={cx} y={cy - r - 16} textAnchor="middle" className="gauge-tick">threshold</text>
        <circle cx={nx} cy={ny} r="7" fill="var(--bg)" stroke={anomalous ? 'var(--danger)' : 'var(--ok)'} strokeWidth="3" className="gauge-knob" />
        <text x={cx} y={cy - 18} textAnchor="middle" className="gauge-value">{ratio.toFixed(2)}×</text>
        <text x={cx} y={cy + 2} textAnchor="middle" className="gauge-label">of threshold</text>
        <text x={cx - r} y={cy + 16} textAnchor="middle" className="gauge-tick">0</text>
        <text x={cx + r} y={cy + 16} textAnchor="middle" className="gauge-tick">2×</text>
      </svg>
    </div>
  );
}
