import { useEffect, useState } from 'react';
import { NavLink, Outlet, useLocation } from 'react-router-dom';
import Icon from './Icon';
import StatusPill from './StatusPill';
import { useSystem } from '../hooks/useApi';
import { API_BASE_URL } from '../services/api';

const NAV = [
  { to: '/', label: 'Dashboard', icon: 'dashboard', end: true },
  { to: '/inspect', label: 'New Inspection', icon: 'scan' },
  { to: '/history', label: 'History', icon: 'history' },
  { to: '/performance', label: 'Model Performance', icon: 'chart' },
  { to: '/reports', label: 'Reports', icon: 'report' },
];

export function Logo() {
  return (
    <div className="logo">
      <svg viewBox="0 0 64 64" width="34" height="34" aria-hidden="true">
        <path d="M14 24V14h10M40 14h10v10M50 40v10H40M24 50H14V40" fill="none" stroke="var(--accent)" strokeWidth="4" strokeLinecap="round" />
        <circle cx="32" cy="32" r="8" fill="none" stroke="var(--accent)" strokeWidth="4" />
        <circle cx="32" cy="32" r="2.6" fill="var(--danger)" className="logo-dot" />
      </svg>
      <div>
        <div className="logo-title">VISION<span>INSPECT</span></div>
        <div className="logo-sub">Visual QA · EfficientAD</div>
      </div>
    </div>
  );
}

export default function Layout() {
  const { health } = useSystem();
  const [open, setOpen] = useState(false);
  const location = useLocation();
  useEffect(() => setOpen(false), [location.pathname]);

  return (
    <div className="shell">
      <aside className={`sidebar ${open ? 'open' : ''}`}>
        <Logo />
        <nav className="nav">
          {NAV.map((n) => (
            <NavLink key={n.to} to={n.to} end={n.end} className={({ isActive }) => `nav-link ${isActive ? 'active' : ''}`}>
              <Icon name={n.icon} />
              <span>{n.label}</span>
            </NavLink>
          ))}
        </nav>
        <div className="sidebar-foot">
          <div className="muted tiny">API endpoint</div>
          <code className="tiny mono endpoint" title={API_BASE_URL}>{API_BASE_URL.replace(/^https?:\/\//, '')}</code>
          <div className="muted tiny" style={{ marginTop: 10 }}>
            Dataset: VisA (CC BY 4.0) · Amazon
            Made by <a href="https://github.com/mayur-sawant/" target="_blank" rel="noopener noreferrer"><b>Mayur Sawant</b></a>
          </div>
        </div>
      </aside>
      {open && <div className="scrim" onClick={() => setOpen(false)} />}
      <div className="main">
        <header className="topbar">
          <button className="icon-btn menu-btn" onClick={() => setOpen((o) => !o)} aria-label="Toggle navigation">
            <Icon name="menu" />
          </button>
          <div className="topbar-title">{NAV.find((n) => (n.end ? location.pathname === n.to : location.pathname.startsWith(n.to)))?.label || 'Inspection'}</div>
          <div className="topbar-right">
            {health.data?.ready_categories?.length > 0 && (
              <span className="chip mono">{health.data.ready_categories.length} model{health.data.ready_categories.length > 1 ? 's' : ''} loaded</span>
            )}
            <StatusPill status={health.status} />
          </div>
        </header>
        <main className="content">
          <Outlet />
        </main>
      </div>
    </div>
  );
}
