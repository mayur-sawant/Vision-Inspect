/** Small dependency-free SVG charts. */

export function Donut({ normal = 0, anomalous = 0, size = 150 }) {
  const total = normal + anomalous;
  const r = 56;
  const c = 2 * Math.PI * r;
  const frac = total ? anomalous / total : 0;
  return (
    <svg viewBox="0 0 150 150" width={size} height={size} className="donut" role="img" aria-label={`${normal} normal, ${anomalous} anomalous`}>
      <circle cx="75" cy="75" r={r} fill="none" stroke="var(--line)" strokeWidth="16" />
      {total > 0 && (
        <>
          <circle cx="75" cy="75" r={r} fill="none" stroke="var(--ok)" strokeWidth="16" strokeDasharray={`${c * (1 - frac)} ${c}`} transform="rotate(-90 75 75)" strokeLinecap="butt" />
          <circle cx="75" cy="75" r={r} fill="none" stroke="var(--danger)" strokeWidth="16" strokeDasharray={`${c * frac} ${c}`} strokeDashoffset={-c * (1 - frac)} transform="rotate(-90 75 75)" />
        </>
      )}
      <text x="75" y="72" textAnchor="middle" className="donut-value">{total}</text>
      <text x="75" y="92" textAnchor="middle" className="donut-label">inspections</text>
    </svg>
  );
}

/**
 * Histogram of score distributions with a threshold marker.
 * series: [{ label, values: number[], color }]
 */
export function ScoreHistogram({ series, threshold, bins = 24, height = 180 }) {
  const all = series.flatMap((s) => s.values);
  if (!all.length) return null;
  const min = Math.min(...all, threshold ?? Infinity);
  const max = Math.max(...all, threshold ?? -Infinity);
  const span = max - min || 1;
  const width = 560;
  const pad = { l: 34, r: 10, t: 12, b: 26 };
  const iw = width - pad.l - pad.r;
  const ih = height - pad.t - pad.b;
  const counts = series.map((s) => {
    const arr = new Array(bins).fill(0);
    s.values.forEach((v) => {
      arr[Math.min(bins - 1, Math.floor(((v - min) / span) * bins))] += 1;
    });
    return arr;
  });
  const peak = Math.max(1, ...counts.flat());
  const bw = iw / bins;
  const x = (v) => pad.l + ((v - min) / span) * iw;

  return (
    <svg viewBox={`0 0 ${width} ${height}`} width="100%" className="hist" role="img" aria-label="Score distribution histogram">
      {[0, 0.5, 1].map((g) => (
        <g key={g}>
          <line x1={pad.l} x2={width - pad.r} y1={pad.t + ih * (1 - g)} y2={pad.t + ih * (1 - g)} stroke="var(--line)" />
          <text x={pad.l - 6} y={pad.t + ih * (1 - g) + 4} textAnchor="end" className="axis">{Math.round(peak * g)}</text>
        </g>
      ))}
      {counts.map((arr, si) =>
        arr.map((n, i) =>
          n ? (
            <rect key={`${si}-${i}`} x={pad.l + i * bw + 1} width={bw - 2} y={pad.t + ih - (n / peak) * ih} height={(n / peak) * ih} fill={series[si].color} opacity={series.length > 1 ? 0.7 : 0.9} rx="2" />
          ) : null,
        ),
      )}
      {Number.isFinite(threshold) && (
        <g>
          <line x1={x(threshold)} x2={x(threshold)} y1={pad.t - 4} y2={pad.t + ih} stroke="var(--text)" strokeDasharray="4 3" strokeWidth="1.5" />
          <text x={x(threshold) + 4} y={pad.t + 8} className="axis strong">threshold {threshold.toFixed(4)}</text>
        </g>
      )}
      <text x={pad.l} y={height - 6} className="axis">{min.toFixed(3)}</text>
      <text x={width - pad.r} y={height - 6} textAnchor="end" className="axis">{max.toFixed(3)}</text>
      <text x={(pad.l + width - pad.r) / 2} y={height - 6} textAnchor="middle" className="axis">raw anomaly score</text>
    </svg>
  );
}

export function TimingBar({ timing }) {
  const parts = [
    { k: 'decode_ms', label: 'Decode', color: '#64748b' },
    { k: 'preprocess_ms', label: 'Preprocess', color: '#38bdf8' },
    { k: 'inference_ms', label: 'EfficientAD', color: '#22d3ee' },
    { k: 'postprocess_ms', label: 'Render', color: '#a78bfa' },
  ];
  const total = parts.reduce((s, p) => s + (timing[p.k] || 0), 0) || 1;
  return (
    <div className="timing">
      <div className="timing-bar">
        {parts.map((p) => (
          <span key={p.k} style={{ width: `${((timing[p.k] || 0) / total) * 100}%`, background: p.color }} title={`${p.label}: ${Math.round(timing[p.k])} ms`} />
        ))}
      </div>
      <div className="timing-legend">
        {parts.map((p) => (
          <span key={p.k}>
            <i style={{ background: p.color }} />
            {p.label} <b className="mono">{Math.round(timing[p.k] || 0)} ms</b>
          </span>
        ))}
      </div>
    </div>
  );
}
