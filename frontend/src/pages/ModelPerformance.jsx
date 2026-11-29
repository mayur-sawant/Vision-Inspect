import { useEffect, useState } from 'react';
import { ScoreHistogram } from '../components/Charts';
import { Alert, Card, Empty, Spinner, Stat } from '../components/ui';
import { useAsync, useSystem } from '../hooks/useApi';
import { api } from '../services/api';
import { fmtDate, prettyCategory } from '../utils/format';

const pct = (v) => (Number.isFinite(v) ? (v * 100).toFixed(1) : '—');

function Confusion({ cm }) {
  const cells = [
    { k: 'tn', label: 'True normal', tone: 'ok' },
    { k: 'fp', label: 'False alarm', tone: 'warn' },
    { k: 'fn', label: 'Missed anomaly', tone: 'bad' },
    { k: 'tp', label: 'Caught anomaly', tone: 'ok' },
  ];
  return (
    <div className="confusion">
      <div />
      <div className="cm-head">Pred. normal</div>
      <div className="cm-head">Pred. anomaly</div>
      <div className="cm-side">Actual normal</div>
      {cells.slice(0, 2).map((c) => <div key={c.k} className={`cm-cell tone-${c.tone}`}><b className="mono">{cm[c.k]}</b><span>{c.label}</span></div>)}
      <div className="cm-side">Actual anomaly</div>
      {cells.slice(2).map((c) => <div key={c.k} className={`cm-cell tone-${c.tone}`}><b className="mono">{cm[c.k]}</b><span>{c.label}</span></div>)}
    </div>
  );
}

export default function ModelPerformance() {
  const { categories } = useSystem();
  const [category, setCategory] = useState('capsules');
  useEffect(() => {
    if (categories.length && !categories.some((c) => c.id === category)) setCategory(categories[0].id);
  }, [categories, category]);
  const { data, error, loading } = useAsync(() => api.metrics(category), [category]);

  if (loading) return <div className="center-pad"><Spinner size={28} /></div>;
  if (error) return <Alert title="Could not load metrics">{error.message}</Alert>;
  if (data.status !== 'evaluated') {
    return (
      <Card title={`Model performance · ${prettyCategory(category)}`}>
        <Empty icon="chart" title="Not yet evaluated">
          No evaluation report exists for this model. Run <code>python -m backend.training.evaluate --category {category}</code> to
          measure it on the held-out VisA test split. No metrics are shown until they are actually measured.
        </Empty>
      </Card>
    );
  }

  const m = data.metrics;
  const ds = data.dataset || {};
  const cal = data.calibration;

  return (
    <div className="stack-l">
      <div className="perf-head">
        <div>
          <div className="eyebrow mono">HELD-OUT TEST · VISA {category.toUpperCase()}</div>
          <h2>Model performance</h2>
          <div className="muted small">
            <span className="mono">{data.model_version}</span> · evaluated {fmtDate(data.evaluated_at)} · {ds.n_images} test images
            ({ds.n_normal} normal / {ds.n_anomalous} anomalous)
          </div>
        </div>
        {categories.length > 1 && (
          <select value={category} onChange={(e) => setCategory(e.target.value)} aria-label="Category">
            {categories.map((c) => <option key={c.id} value={c.id}>{prettyCategory(c.id)}</option>)}
          </select>
        )}
      </div>

      <div className="grid-5">
        <Stat label="Image AUROC" value={pct(m.image_auroc)} hint="threshold-free" tone="accent" />
        <Stat label="Pixel AUROC" value={pct(m.pixel_auroc)} hint="localisation" tone="accent" />
        <Stat label="Precision" value={pct(m.precision)} hint="@ calibrated thr." />
        <Stat label="Recall" value={pct(m.recall)} hint="@ calibrated thr." />
        <Stat label="F1-score" value={pct(m.f1)} hint="@ calibrated thr." />
      </div>

      <div className="grid-2">
        <Card title="Confusion matrix" subtitle="Image level · positive = anomalous · calibrated threshold">
          {m.confusion_matrix ? <Confusion cm={m.confusion_matrix} /> : <p className="muted">Calibration missing.</p>}
          <dl className="kv" style={{ marginTop: 14 }}>
            <dt>AUPRO (FPR ≤ 0.3)</dt><dd className="mono">{pct(m['aupro_0.3'])}</dd>
            <dt>Pixel F1 / IoU</dt><dd className="mono">{pct(m.pixel?.f1)} / {pct(m.pixel?.iou)}</dd>
            <dt>Specificity</dt><dd className="mono">{pct(m.specificity)}</dd>
            <dt>Oracle best F1*</dt><dd className="mono">{pct(m.oracle_best_f1_reference_only?.f1)}</dd>
          </dl>
          <p className="muted tiny">*Uses test labels to pick a threshold — reference only, never used for deployment.</p>
        </Card>
        <Card title="Score distribution" subtitle="Held-out test images vs the calibrated threshold">
          {data.score_distribution && (
            <>
              <ScoreHistogram
                series={[
                  { label: 'Normal (test)', values: data.score_distribution.normal.values, color: 'var(--ok)' },
                  { label: 'Anomalous (test)', values: data.score_distribution.anomalous.values, color: 'var(--danger)' },
                ]}
                threshold={cal?.image_threshold}
              />
              <div className="donut-legend row">
                <span><i className="dot ok" /> Normal test</span>
                <span><i className="dot bad" /> Anomalous test</span>
              </div>
            </>
          )}
          {cal ? (
            <>
              <dl className="kv">
                <dt>Image threshold</dt><dd className="mono">{cal.image_threshold.toFixed(6)}</dd>
                <dt>Pixel threshold</dt><dd className="mono">{cal.pixel_threshold.toFixed(6)}</dd>
                <dt>Validation images</dt><dd className="mono">{cal.normal_validation_scores?.n} normal</dd>
              </dl>
              <p className="muted tiny">Thresholds come from normal validation images only — never tuned on the test split. Scores are not probabilities.</p>
            </>
          ) : <p className="muted">No calibration recorded.</p>}
        </Card>
      </div>
      {data.note && <p className="muted small">{data.note}</p>}
    </div>
  );
}
