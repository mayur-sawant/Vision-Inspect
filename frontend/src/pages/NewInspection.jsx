import { useEffect, useMemo, useRef, useState } from 'react';
import { useNavigate } from 'react-router-dom';
import Dropzone from '../components/Dropzone';
import Icon from '../components/Icon';
import { Alert, Card, Spinner } from '../components/ui';
import { useSystem } from '../hooks/useApi';
import { api } from '../services/api';
import { history, saveResult } from '../services/storage';
import { prettyCategory } from '../utils/format';
import { validateImageFile } from '../utils/validation';

const PIPELINE = ['Upload & validate', 'Preprocess 256×256', 'EfficientAD inference', 'Calibrated decision', 'Heatmap & regions'];

export default function NewInspection() {
  const { categories, health } = useSystem();
  const ready = useMemo(() => categories.filter((c) => c.ready), [categories]);
  const [category, setCategory] = useState('');
  const [file, setFile] = useState(null);
  const [preview, setPreview] = useState(null);
  const [error, setError] = useState(null);
  const [busy, setBusy] = useState(false);
  const abort = useRef(null);
  const navigate = useNavigate();

  useEffect(() => {
    if (!category && ready.length) setCategory(ready[0].id);
  }, [ready, category]);

  useEffect(() => () => preview && URL.revokeObjectURL(preview), [preview]);
  useEffect(() => () => abort.current?.abort(), []);

  const onFile = (f) => {
    const v = validateImageFile(f);
    if (!v.ok) {
      setError(v.error);
      return;
    }
    setError(null);
    setFile(f);
    setPreview(URL.createObjectURL(f));
  };

  const clear = () => {
    setFile(null);
    setPreview(null);
    setError(null);
  };

  const analyze = async () => {
    if (!file || !category) return;
    setBusy(true);
    setError(null);
    abort.current = new AbortController();
    try {
      const result = await api.inspect(file, category, { signal: abort.current.signal });
      const stored = { ...result, fileName: file.name };
      await saveResult(stored);
      history.add(stored);
      navigate(`/inspections/${result.inspection_id}`);
    } catch (e) {
      if (e.code !== 'cancelled') setError(e.message);
    } finally {
      setBusy(false);
    }
  };

  const offline = health.status === 'offline';
  const notReady = !offline && health.status !== 'checking' && ready.length === 0;

  return (
    <div className="inspect-layout">
      <Card title="Product image" subtitle="Images are processed in memory and not stored permanently on the server.">
        <Dropzone onFile={onFile} previewUrl={preview} scanning={busy} fileName={file?.name} onClear={clear} />
        {error && <Alert onClose={() => setError(null)}>{error}</Alert>}
      </Card>

      <div className="stack">
        <Card title="Inspection setup">
          <label className="field">
            <span className="field-label">Product category</span>
            <select value={category} onChange={(e) => setCategory(e.target.value)} disabled={!ready.length || busy} aria-label="Product category">
              {!ready.length && <option value="">No trained category available</option>}
              {categories.map((c) => (
                <option key={c.id} value={c.id} disabled={!c.ready}>
                  {prettyCategory(c.id)} {c.ready ? '' : '— not available'}
                </option>
              ))}
            </select>
          </label>
          <div className="cat-list">
            {categories.map((c) => (
              <div key={c.id} className={`cat ${c.ready ? 'ready' : 'off'}`}>
                <span className="cat-dot" />
                <span>{prettyCategory(c.id)}</span>
                <span className="mono tiny muted">{c.ready ? c.model_version : 'unavailable'}</span>
              </div>
            ))}
          </div>
          <p className="muted tiny">Only categories with a trained and calibrated model are operational. More VisA categories can be added by training them.</p>

          {offline && <Alert>Backend unreachable. Start the API (<code>uvicorn backend.app.main:app</code>) or check VITE_API_BASE_URL.</Alert>}
          {notReady && <Alert tone="info">The API is running but no model is loaded yet. Train/export a model or configure MODEL_REPO_ID.</Alert>}

          <button className="btn btn-primary btn-l w-full" onClick={analyze} disabled={!file || !category || busy}>
            {busy ? <Spinner /> : <Icon name="scan" />} {busy ? 'Analyzing…' : 'Analyze image'}
          </button>
          {busy && (
            <button className="btn btn-ghost w-full" onClick={() => abort.current?.abort()}>Cancel</button>
          )}
        </Card>

        <Card title="Inference pipeline">
          <ol className={`pipeline ${busy ? 'running' : ''}`}>
            {PIPELINE.map((p, i) => (
              <li key={p} style={{ animationDelay: `${i * 0.35}s` }}>
                <span className="pipe-n mono">{String(i + 1).padStart(2, '0')}</span>
                {p}
              </li>
            ))}
          </ol>
          <p className="muted tiny">A cold start on the free tier can add several seconds to the first request.</p>
        </Card>
      </div>
    </div>
  );
}
