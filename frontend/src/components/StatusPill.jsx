const LABELS = {
  online: 'Model online',
  degraded: 'Model not ready',
  offline: 'API offline',
  checking: 'Connecting…',
};

export default function StatusPill({ status }) {
  return (
    <span className={`status-pill status-${status}`} role="status">
      <span className="status-dot" />
      {LABELS[status] || status}
    </span>
  );
}
