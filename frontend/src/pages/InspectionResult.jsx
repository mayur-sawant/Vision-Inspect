import { useEffect, useState } from 'react';
import { Link, useParams } from 'react-router-dom';
import ResultView from '../components/ResultView';
import { Alert, Empty, Spinner } from '../components/ui';
import { api } from '../services/api';
import { getResult } from '../services/storage';

export default function InspectionResult() {
  const { id } = useParams();
  const [state, setState] = useState({ loading: true, result: null, error: null, source: null });
  const [dl, setDl] = useState({ busy: false, error: null });

  useEffect(() => {
    let alive = true;
    (async () => {
      // 1) Browser-side copy (includes images; survives backend restarts).
      const local = await getResult(id);
      if (local) return alive && setState({ loading: false, result: local, error: null, source: 'browser' });
      // 2) Recent in-memory result on the server.
      try {
        const remote = await api.getInspection(id);
        if (alive) setState({ loading: false, result: remote, error: null, source: 'server' });
      } catch (error) {
        if (alive) setState({ loading: false, result: null, error, source: null });
      }
    })();
    return () => {
      alive = false;
    };
  }, [id]);

  const download = async () => {
    setDl({ busy: true, error: null });
    try {
      await api.downloadReport(id);
      setDl({ busy: false, error: null });
    } catch (e) {
      setDl({
        busy: false,
        error: e.status === 404
          ? 'The server no longer holds this inspection (results are kept in memory and are lost when the instance restarts). Re-run the inspection to generate a report.'
          : e.message,
      });
    }
  };

  if (state.loading) return <div className="center-pad"><Spinner size={28} /></div>;
  if (!state.result) {
    return (
      <Empty icon="alert" title="Inspection not found" action={<Link className="btn btn-primary" to="/inspect">New inspection</Link>}>
        {state.error?.message || 'This inspection is not stored in this browser or on the server.'}
      </Empty>
    );
  }

  const r = state.result;
  const images = r.visualizations || {
    original: api.visualizationUrl(id, 'original'),
    heatmap: api.visualizationUrl(id, 'heatmap'),
    overlay: api.visualizationUrl(id, 'overlay'),
  };

  return (
    <>
      {state.source === 'server' && (
        <Alert tone="info">Loaded from the server's short-lived memory cache — it may disappear after an instance restart.</Alert>
      )}
      <ResultView result={r} images={images} onDownload={download} downloading={dl.busy} downloadError={dl.error} />
    </>
  );
}
