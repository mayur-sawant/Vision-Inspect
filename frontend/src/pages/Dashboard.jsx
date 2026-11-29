import { Link } from 'react-router-dom';
import { Donut } from '../components/Charts';
import Icon from '../components/Icon';
import StatusPill from '../components/StatusPill';
import { Card, Empty, ExtentBadge, Stat, Verdict } from '../components/ui';
import { useHistory, useSystem } from '../hooks/useApi';
import { fmtMs, fmtScore, prettyCategory, shortId, timeAgo } from '../utils/format';

export default function Dashboard() {
  const items = useHistory();
  const { health, categories } = useSystem();
  const anomalous = items.filter((i) => i.prediction === 'anomalous').length;
  const normal = items.length - anomalous;
  const avgMs = items.length ? items.reduce((s, i) => s + (i.totalMs || 0), 0) / items.length : NaN;

  return (
    <div className="stack-l">
      <section className="welcome">
        <div>
          <div className="eyebrow mono">INDUSTRIAL VISUAL QA</div>
          <h1>Spot what doesn't look normal.</h1>
          <p className="muted">
            EfficientAD learns the appearance of defect-free products and highlights deviations at pixel level —
            no defect labels required.
          </p>
        </div>
        <Link to="/inspect" className="btn btn-primary btn-l">
          <Icon name="scan" /> Start inspection
        </Link>
      </section>

      <div className="grid-4">
        <Stat label="Session inspections" value={items.length} hint="this browser" icon="history" />
        <Stat label="Normal" value={normal} tone="ok" icon="check" hint={items.length ? `${Math.round((normal / items.length) * 100)}%` : '—'} />
        <Stat label="Anomalous" value={anomalous} tone="bad" icon="alert" hint={items.length ? `${Math.round((anomalous / items.length) * 100)}%` : '—'} />
        <Stat label="Avg processing" value={fmtMs(avgMs)} icon="cpu" hint="end-to-end, server side" />
      </div>

      <div className="grid-main">
        <Card title="Recent activity" actions={items.length > 0 && <Link to="/history" className="link small">View all</Link>}>
          {items.length ? (
            <ul className="activity">
              {items.slice(0, 6).map((i) => (
                <li key={i.id}>
                  <Link to={`/inspections/${i.id}`} className="activity-row">
                    <Verdict prediction={i.prediction} />
                    <div className="activity-main">
                      <div className="mono">#{shortId(i.id)} <span className="muted">· {prettyCategory(i.category)}</span></div>
                      <div className="tiny muted ellipsis">{i.fileName}</div>
                    </div>
                    <div className="activity-side">
                      <div className="mono">{fmtScore(i.score)}</div>
                      <div className="tiny muted">{timeAgo(i.createdAt)}</div>
                    </div>
                    <ExtentBadge level={i.extent} />
                  </Link>
                </li>
              ))}
            </ul>
          ) : (
            <Empty icon="scan" title="No inspections yet" action={<Link to="/inspect" className="btn btn-ghost">Run your first inspection</Link>}>
              Results from this browser session appear here.
            </Empty>
          )}
        </Card>

        <div className="stack">
          <Card title="Outcome split">
            <div className="donut-wrap">
              <Donut normal={normal} anomalous={anomalous} />
              <div className="donut-legend">
                <span><i className="dot ok" /> Normal <b className="mono">{normal}</b></span>
                <span><i className="dot bad" /> Anomalous <b className="mono">{anomalous}</b></span>
              </div>
            </div>
          </Card>
          <Card title="Model status" actions={<StatusPill status={health.status} />}>
            <dl className="kv">
              <dt>API version</dt>
              <dd className="mono">{health.data?.version || '—'}</dd>
              <dt>Artifacts</dt>
              <dd className="mono">{health.data?.artifact_source || '—'}</dd>
              <dt>Server cache</dt>
              <dd className="mono">{health.data ? `${health.data.cached_inspections} recent` : '—'}</dd>
            </dl>
            <div className="cat-list">
              {categories.length ? categories.map((c) => (
                <div key={c.id} className={`cat ${c.ready ? 'ready' : 'off'}`}>
                  <span className="cat-dot" />
                  <span>{prettyCategory(c.id)}</span>
                  <span className="mono tiny muted">{c.ready ? c.model_version : 'unavailable'}</span>
                </div>
              )) : <p className="muted small">No categories reported by the API.</p>}
            </div>
          </Card>
        </div>
      </div>
    </div>
  );
}
