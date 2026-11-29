import { useRef, useState } from 'react';
import Icon from './Icon';

const VIEWS = [
  { id: 'overlay', label: 'Overlay' },
  { id: 'heatmap', label: 'Heatmap' },
  { id: 'original', label: 'Original' },
  { id: 'compare', label: 'Compare' },
];

function Boxes({ regions, active, onHover }) {
  return (
    <svg className="boxes" viewBox="0 0 1 1" preserveAspectRatio="none" aria-hidden="true">
      {regions.map((r) => {
        const b = r.bbox_normalized;
        return (
          <g key={r.id} onMouseEnter={() => onHover?.(r.id)} onMouseLeave={() => onHover?.(null)}>
            <rect
              x={b.x}
              y={b.y}
              width={b.width}
              height={b.height}
              className={`box ${active === r.id ? 'box-active' : ''}`}
              vectorEffect="non-scaling-stroke"
            />
          </g>
        );
      })}
    </svg>
  );
}

function BoxLabels({ regions, active }) {
  return regions.map((r) => (
    <span
      key={r.id}
      className={`box-label mono ${active === r.id ? 'box-active' : ''}`}
      style={{ left: `${r.bbox_normalized.x * 100}%`, top: `${r.bbox_normalized.y * 100}%` }}
    >
      R{r.id}
    </span>
  ));
}

/**
 * Original / heatmap / overlay viewer with a before-after compare slider and
 * toggleable region bounding boxes (drawn from normalised coordinates).
 */
export default function ImageViewer({ images, regions = [], activeRegion, onHoverRegion }) {
  const [view, setView] = useState(regions.length ? 'overlay' : 'compare');
  const [split, setSplit] = useState(50);
  const [showBoxes, setShowBoxes] = useState(true);
  const frame = useRef(null);

  const onPointer = (e) => {
    if (e.buttons !== 1 && e.type !== 'pointerdown') return;
    const rect = frame.current.getBoundingClientRect();
    setSplit(Math.max(0, Math.min(100, ((e.clientX - rect.left) / rect.width) * 100)));
  };

  return (
    <div className="viewer">
      <div className="viewer-bar">
        <div className="seg" role="tablist" aria-label="Visualization">
          {VIEWS.map((v) => (
            <button key={v.id} role="tab" aria-selected={view === v.id} className={view === v.id ? 'on' : ''} onClick={() => setView(v.id)}>
              {v.label}
            </button>
          ))}
        </div>
        <label className={`toggle ${regions.length ? '' : 'disabled'}`}>
          <input type="checkbox" checked={showBoxes && regions.length > 0} disabled={!regions.length} onChange={(e) => setShowBoxes(e.target.checked)} />
          <span className="toggle-track"><span className="toggle-thumb" /></span>
          <Icon name="box" size={14} /> Regions ({regions.length})
        </label>
      </div>

      <div className="viewer-stage">
        {view === 'compare' ? (
          <div
            ref={frame}
            className="frame compare"
            onPointerDown={onPointer}
            onPointerMove={onPointer}
            data-testid="compare"
          >
            <img src={images.original} alt="Original" draggable="false" />
            <div className="compare-top" style={{ clipPath: `inset(0 0 0 ${split}%)` }}>
              <img src={images.overlay} alt="Analyzed overlay" draggable="false" />
            </div>
            <div className="compare-handle" style={{ left: `${split}%` }}>
              <span className="compare-knob">⟷</span>
            </div>
            <span className="corner-tag left">Original</span>
            <span className="corner-tag right">Analyzed</span>
            {showBoxes && <Boxes regions={regions} active={activeRegion} onHover={onHoverRegion} />}
            <input
              className="compare-range"
              type="range"
              min="0"
              max="100"
              value={split}
              onChange={(e) => setSplit(Number(e.target.value))}
              aria-label="Comparison position"
            />
          </div>
        ) : (
          <div className="frame">
            <img src={images[view]} alt={view} draggable="false" />
            {showBoxes && (
              <>
                <Boxes regions={regions} active={activeRegion} onHover={onHoverRegion} />
                <BoxLabels regions={regions} active={activeRegion} />
              </>
            )}
          </div>
        )}
      </div>
      {(view === 'heatmap' || view === 'overlay') && (
        <div className="legend">
          <span>Low</span>
          <span className="legend-bar" />
          <span>High</span>
          <span className="muted tiny">Colour scale is fixed by calibration (midpoint = pixel threshold)</span>
        </div>
      )}
    </div>
  );
}
