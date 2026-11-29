import { useMemo, useState } from 'react';
import { Link } from 'react-router-dom';
import Icon from '../components/Icon';
import { Alert, Card, Empty, ExtentBadge, Verdict } from '../components/ui';
import { useHistory } from '../hooks/useApi';
import { history } from '../services/storage';
import { fmtDate, fmtMs, fmtScore, prettyCategory, shortId } from '../utils/format';

export default function History() {
  const items = useHistory();
  const [filter, setFilter] = useState('all');
  const [query, setQuery] = useState('');
  const rows = useMemo(
    () =>
      items.filter(
        (i) =>
          (filter === 'all' || i.prediction === filter) &&
          (!query || `${i.id} ${i.fileName} ${i.category}`.toLowerCase().includes(query.toLowerCase())),
      ),
    [items, filter, query],
  );

  return (
    <div className="stack-l">
      <Alert tone="info">
        History is stored in <b>this browser only</b> (localStorage + IndexedDB). The free-tier backend keeps results in
        memory for a short time and does not provide permanent storage.
      </Alert>
      <Card
        title="Inspection history"
        subtitle={`${items.length} record${items.length === 1 ? '' : 's'}`}
        actions={
          items.length > 0 && (
            <button className="btn btn-ghost btn-s" onClick={() => window.confirm('Clear all local history?') && history.clear()}>
              <Icon name="trash" size={14} /> Clear
            </button>
          )
        }
      >
        {items.length === 0 ? (
          <Empty icon="history" title="No history yet" action={<Link to="/inspect" className="btn btn-primary">New inspection</Link>} />
        ) : (
          <>
            <div className="toolbar">
              <div className="seg">
                {['all', 'normal', 'anomalous'].map((f) => (
                  <button key={f} className={filter === f ? 'on' : ''} onClick={() => setFilter(f)}>
                    {f[0].toUpperCase() + f.slice(1)}
                  </button>
                ))}
              </div>
              <input className="search" placeholder="Search ID or file name…" value={query} onChange={(e) => setQuery(e.target.value)} />
            </div>
            <div className="table-wrap">
              <table className="table">
                <thead>
                  <tr>
                    <th>Inspection</th><th>Date</th><th>Category</th><th>Result</th><th>Score</th><th>× thr</th><th>Extent</th><th>Time</th><th />
                  </tr>
                </thead>
                <tbody>
                  {rows.map((i) => (
                    <tr key={i.id}>
                      <td>
                        <Link to={`/inspections/${i.id}`} className="mono link">#{shortId(i.id)}</Link>
                        <div className="tiny muted ellipsis" style={{ maxWidth: 200 }}>{i.fileName}</div>
                      </td>
                      <td className="small">{fmtDate(i.createdAt)}</td>
                      <td>{prettyCategory(i.category)}</td>
                      <td><Verdict prediction={i.prediction} /></td>
                      <td className="mono">{fmtScore(i.score)}</td>
                      <td className="mono">{Number.isFinite(i.ratio) ? i.ratio.toFixed(2) : '—'}</td>
                      <td><ExtentBadge level={i.extent} /></td>
                      <td className="mono small">{fmtMs(i.totalMs)}</td>
                      <td>
                        <button className="icon-btn" title="Remove" aria-label="Remove record" onClick={() => history.remove(i.id)}>
                          <Icon name="trash" size={15} />
                        </button>
                      </td>
                    </tr>
                  ))}
                </tbody>
              </table>
              {rows.length === 0 && <p className="muted small center-pad">No records match.</p>}
            </div>
          </>
        )}
      </Card>
    </div>
  );
}
