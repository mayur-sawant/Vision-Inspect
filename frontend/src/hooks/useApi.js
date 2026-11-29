import { createContext, createElement, useCallback, useContext, useEffect, useState, useSyncExternalStore } from 'react';
import { api } from '../services/api';
import { HISTORY_EVENT, history } from '../services/storage';

/** Generic async loader with loading/error state. */
export function useAsync(fn, deps = []) {
  const [state, setState] = useState({ data: null, error: null, loading: true });
  // eslint-disable-next-line react-hooks/exhaustive-deps
  const run = useCallback(fn, deps);
  const reload = useCallback(() => {
    let alive = true;
    setState((s) => ({ ...s, loading: true, error: null }));
    run()
      .then((data) => alive && setState({ data, error: null, loading: false }))
      .catch((error) => alive && setState({ data: null, error, loading: false }));
    return () => {
      alive = false;
    };
  }, [run]);
  useEffect(() => reload(), [reload]);
  return { ...state, reload };
}

const SystemContext = createContext(null);

/** Polls /health and loads categories once; shared across the app. */
export function SystemProvider({ children, pollMs = 30_000 }) {
  const [health, setHealth] = useState({ status: 'checking', data: null, error: null });
  const [categories, setCategories] = useState([]);

  const refresh = useCallback(async () => {
    try {
      const [h, c] = await Promise.all([api.health(), api.categories()]);
      setHealth({ status: h.model_ready ? 'online' : 'degraded', data: h, error: null });
      setCategories(c.categories || []);
    } catch (error) {
      setHealth({ status: 'offline', data: null, error });
    }
  }, []);

  useEffect(() => {
    refresh();
    const t = setInterval(refresh, pollMs);
    return () => clearInterval(t);
  }, [refresh, pollMs]);

  return createElement(SystemContext.Provider, { value: { health, categories, refresh } }, children);
}

export function useSystem() {
  const ctx = useContext(SystemContext);
  if (!ctx) throw new Error('useSystem must be used inside SystemProvider');
  return ctx;
}

let cache = { raw: null, list: [] };
function snapshot() {
  const list = history.list();
  const raw = JSON.stringify(list);
  if (raw !== cache.raw) cache = { raw, list };
  return cache.list;
}
function subscribe(cb) {
  window.addEventListener(HISTORY_EVENT, cb);
  window.addEventListener('storage', cb);
  return () => {
    window.removeEventListener(HISTORY_EVENT, cb);
    window.removeEventListener('storage', cb);
  };
}

/** Reactive view of the browser-session inspection history. */
export function useHistory() {
  return useSyncExternalStore(subscribe, snapshot, () => []);
}
