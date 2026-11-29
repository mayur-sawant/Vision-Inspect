import { useState } from 'react';
import { Link } from 'react-router-dom';
import Icon from './Icon';
import ImageViewer from './ImageViewer';
import ScoreGauge from './ScoreGauge';
import { TimingBar } from './Charts';
import { Alert, Card, ExtentBadge, Stat, Verdict } from './ui';
import { EXTENT_LABEL, fmtDate, fmtMs, fmtScore, prettyCategory, shortId } from '../utils/format';

export default function ResultView({ result, images, onDownload, downloading, downloadError }) {
  const [activeRegion, setActiveRegion] = useState(null);
  const bad = result.is_anomalous;
  const ext = result.anomaly_extent;

  return (
    <div className="result">
      <div className={`result-hero ${bad ? 'is-bad' : 'is-ok'}`}>
        <div className="hero-main">
          <div className="hero-kicker mono">INSPECTION #{shortId(result.inspection_id)} · {prettyCategory(result.category)}</div>
          <div className="hero-row">
            <Verdict prediction={result.prediction} size="lg" />
            <h1 className="hero-title">{bad ? 'Visual anomaly detected' : 'No anomaly detected'}</h1>
          </div>
          <p className="hero-text">{result.explanation}</p>
          <div className="hero-meta">
            <span><Icon name="history" size={14} /> {fmtDate(result.created_at)}</span>
            <span><Icon name="cpu" size={14} /> {result.model.name} · <span className="mono">{result.model.version}</span></span>
            <span><Icon name="image" size={14} /> {result.image.width}×{result.image.height} {result.image.format}</span>
          </div>
        </div>
        <div className="hero-gauge">
          <ScoreGauge score={result.anomaly_score} threshold={result.decision.threshold} anomalous={bad} />
        </div>
      </div>

      <div className="grid-4">
        <Stat label="Anomaly score" value={fmtScore(result.anomaly_score)} hint={`threshold ${fmtScore(result.decision.threshold)}`} tone={bad ? 'bad' : 'ok'} icon="chart" />
        <Stat label="Visual anomaly extent" value={EXTENT_LABEL[ext.level]} hint={`${ext.affected_area_pct.toFixed(2)}% of image area`} tone={ext.level === 'high' ? 'bad' : ext.level === 'none' ? 'ok' : 'warn'} icon="layers" />
        <Stat label="Regions flagged" value={result.regions.length} hint="above pixel threshold" icon="box" />
        <Stat label="Processing time" value={fmtMs(result.processing_time.total_ms)} hint={`inference ${fmtMs(result.processing_time.inference_ms)}`} icon="cpu" />
      </div>

      <div className="grid-main">
        <Card title="Visual analysis" subtitle="Drag the slider in Compare mode · hover regions to highlight" pad={false}>
          <ImageViewer images={images} regions={result.regions} activeRegion={activeRegion} onHoverRegion={setActiveRegion} />
        </Card>

        <div className="stack">
          <Card title="Decision">
            <dl className="kv">
              <dt>Rule</dt>
              <dd className="mono">{result.decision.rule}</dd>
              <dt>Image threshold</dt>
              <dd className="mono">{fmtScore(result.decision.threshold, 6)}</dd>
              <dt>Pixel threshold</dt>
              <dd className="mono">{fmtScore(result.decision.pixel_threshold, 6)}</dd>
              <dt>Calibration</dt>
              <dd className="mono">{result.decision.method}</dd>
              <dt>Extent</dt>
              <dd><ExtentBadge level={ext.level} /></dd>
            </dl>
            <p className="muted small">{ext.rationale}</p>
          </Card>

          <Card title="Detected regions" subtitle={result.regions.length ? 'Coordinates in original-image pixels' : undefined}>
            {result.regions.length ? (
              <div className="table-wrap">
                <table className="table compact">
                  <thead>
                    <tr><th>ID</th><th>Box (x, y, w×h)</th><th>Area</th><th>Max</th></tr>
                  </thead>
                  <tbody>
                    {result.regions.map((r) => (
                      <tr key={r.id} className={activeRegion === r.id ? 'row-active' : ''} onMouseEnter={() => setActiveRegion(r.id)} onMouseLeave={() => setActiveRegion(null)}>
                        <td><span className="region-id mono">R{r.id}</span></td>
                        <td className="mono">{Math.round(r.bbox.x)}, {Math.round(r.bbox.y)} · {Math.round(r.bbox.width)}×{Math.round(r.bbox.height)}</td>
                        <td className="mono">{r.area_pct.toFixed(2)}%</td>
                        <td className="mono">{r.max_score.toFixed(3)}</td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            ) : (
              <p className="muted small">No region exceeds the calibrated pixel threshold.</p>
            )}
          </Card>

          <Card title="Report">
            <p className="muted small">PDF with verdict, score, visualizations, regions, model version and limitations — generated from this inference.</p>
            <button className="btn btn-primary w-full" onClick={onDownload} disabled={downloading}>
              <Icon name="download" /> {downloading ? 'Generating…' : 'Download PDF report'}
            </button>
            {downloadError && <Alert>{downloadError}</Alert>}
          </Card>
        </div>
      </div>

      <div className="grid-2">
        <Card title="Pipeline timing">
          <TimingBar timing={result.processing_time} />
        </Card>
        <Card title="How to read this result">
          <ul className="bullets small">
            <li>EfficientAD learned only <b>normal</b> {prettyCategory(result.category).toLowerCase()} images; it flags <b>deviations</b> from that appearance.</li>
            <li>The score is a raw anomaly value, <b>not a probability</b>. 1.00× marks the calibrated decision boundary.</li>
            <li>The model does not name defect types (crack, scratch, …). Extent is a heuristic, not an engineering damage assessment.</li>
          </ul>
          <Link to="/inspect" className="btn btn-ghost"><Icon name="scan" /> Inspect another image</Link>
        </Card>
      </div>
    </div>
  );
}
