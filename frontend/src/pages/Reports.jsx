import { useState } from 'react';
import { Link } from 'react-router-dom';
import Icon from '../components/Icon';
import { Alert, Card, Empty, Verdict } from '../components/ui';
import { useHistory } from '../hooks/useApi';
import { api } from '../services/api';
import { fmtDate, fmtScore, prettyCategory, shortId } from '../utils/format';

export default function Reports() {
  const items = useHistory();
  const [busy, setBusy] = useState(null);
  const [errors, setErrors] = useState({});

  const download = async (id) => {
    setBusy(id);
    setErrors((e) => ({ ...e, [id]: null }));
    try {
      await api.downloadReport(id);
    } catch (err) {
      setErrors((e) => ({
        ...e,
        [id]: err.status === 404 ? 'Expired on the server (in-memory cache). Re-run the inspection.' : err.message,
      }));
    } finally {
      setBusy(null);
    }
  };

  return (
    <div className="stack-l">
      <Alert tone="info">
        Reports are generated on demand by the API from the actual inference result. The server keeps recent
        inspections in memory only, so older reports may no longer be available after an instance restart.
      </Alert>
      <Card title="Inspection reports" subtitle="PDF · VisionInspect branded">
        {items.length === 0 ? (
          <Empty icon="report" title="No reports yet" action={<Link to="/inspect" className="btn btn-primary">New inspection</Link>}>
            Run an inspection to generate a downloadable report.
          </Empty>
        ) : (
          <div className="report-grid">
            {items.map((i) => (
              <div key={i.id} className="report-card">
                <div className="report-icon"><Icon name="report" size={22} /></div>
                <div className="report-main">
                  <Link to={`/inspections/${i.id}`} className="mono link">#{shortId(i.id)}</Link>
                  <div className="tiny muted">{fmtDate(i.createdAt)} · {prettyCategory(i.category)}</div>
                  <div className="row gap-s" style={{ marginTop: 6 }}>
                    <Verdict prediction={i.prediction} />
                    <span className="mono small">{fmtScore(i.score)}</span>
                  </div>
                  {errors[i.id] && <div className="tiny err">{errors[i.id]}</div>}
                </div>
                <button className="btn btn-ghost btn-s" onClick={() => download(i.id)} disabled={busy === i.id}>
                  <Icon name="download" size={14} /> {busy === i.id ? '…' : 'PDF'}
                </button>
              </div>
            ))}
          </div>
        )}
      </Card>
    </div>
  );
}
