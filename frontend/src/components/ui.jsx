import Icon from './Icon';

export function Card({ title, subtitle, actions, children, className = '', pad = true }) {
  return (
    <section className={`card ${className}`}>
      {(title || actions) && (
        <header className="card-head">
          <div>
            {title && <h3 className="card-title">{title}</h3>}
            {subtitle && <div className="card-sub">{subtitle}</div>}
          </div>
          {actions && <div className="card-actions">{actions}</div>}
        </header>
      )}
      <div className={pad ? 'card-body' : ''}>{children}</div>
    </section>
  );
}

export function Stat({ label, value, hint, tone = 'default', icon }) {
  return (
    <div className={`stat tone-${tone}`}>
      <div className="stat-top">
        <span className="stat-label">{label}</span>
        {icon && <Icon name={icon} size={16} className="stat-icon" />}
      </div>
      <div className="stat-value mono">{value}</div>
      {hint && <div className="stat-hint">{hint}</div>}
    </div>
  );
}

export function Alert({ tone = 'error', title, children, onClose }) {
  return (
    <div className={`alert alert-${tone}`} role="alert">
      <Icon name={tone === 'info' ? 'info' : 'alert'} />
      <div className="alert-body">
        {title && <strong>{title}</strong>}
        <div>{children}</div>
      </div>
      {onClose && (
        <button className="icon-btn" onClick={onClose} aria-label="Dismiss">
          <Icon name="x" size={16} />
        </button>
      )}
    </div>
  );
}

export function Empty({ icon = 'image', title, children, action }) {
  return (
    <div className="empty">
      <div className="empty-icon">
        <Icon name={icon} size={26} />
      </div>
      <div className="empty-title">{title}</div>
      {children && <div className="empty-text">{children}</div>}
      {action}
    </div>
  );
}

export function Verdict({ prediction, size = 'md' }) {
  const bad = prediction === 'anomalous';
  return (
    <span className={`verdict verdict-${bad ? 'bad' : 'ok'} verdict-${size}`}>
      <Icon name={bad ? 'alert' : 'check'} size={size === 'lg' ? 20 : 14} strokeWidth={2.4} />
      {bad ? 'Anomaly' : 'Normal'}
    </span>
  );
}

export function ExtentBadge({ level }) {
  return <span className={`extent extent-${level}`}>{level === 'none' ? 'None' : level}</span>;
}

export function Spinner({ size = 18 }) {
  return <span className="spinner" style={{ width: size, height: size }} aria-label="Loading" />;
}
