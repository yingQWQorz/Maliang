import { useTheme } from './ThemeProvider.jsx';
import { logo, logoSmallSrc } from '../logo.js';

function IconChat() {
  return (
    <svg viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="1.7" strokeLinecap="round" strokeLinejoin="round" aria-hidden="true">
      <path d="M21 12a8.5 8.5 0 0 1-12.3 7.6L4 20.5l1-4.2A8.5 8.5 0 1 1 21 12Z" />
      <path d="M8.5 10.8h7M8.5 14h4.5" />
    </svg>
  );
}

function IconCanvas() {
  return (
    <svg viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="1.7" strokeLinecap="round" strokeLinejoin="round" aria-hidden="true">
      <rect x="3" y="4" width="18" height="16" rx="2.5" />
      <circle cx="8.6" cy="9.4" r="1.5" />
      <path d="M4 17.5l5-5 4 4 3-3 4 4" />
    </svg>
  );
}

function IconSun() {
  return (
    <svg viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="1.7" strokeLinecap="round" strokeLinejoin="round" aria-hidden="true">
      <circle cx="12" cy="12" r="4" />
      <path d="M12 2.5v2.2M12 19.3v2.2M4.6 4.6l1.6 1.6M17.8 17.8l1.6 1.6M2.5 12h2.2M19.3 12h2.2M4.6 19.4l1.6-1.6M17.8 6.2l1.6-1.6" />
    </svg>
  );
}

function IconMoon() {
  return (
    <svg viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="1.7" strokeLinecap="round" strokeLinejoin="round" aria-hidden="true">
      <path d="M20.5 14.5A8.5 8.5 0 0 1 9.5 3.5a8.5 8.5 0 1 0 11 11Z" />
    </svg>
  );
}

export default function Header({ page, onNavigate }) {
  const { night, setNight } = useTheme();

  return (
    <aside className="sidebar">
      <div className="brand">
        <img src={logo} srcSet={`${logoSmallSrc} 1x, ${logo} 2x`} alt="惠大马良" className="brand-logo" />
        <div className="brand-copy">
          <strong>惠大马良</strong>
          <small>生图工作台</small>
        </div>
      </div>

      <div className="nav-title">工作区</div>
      <nav className="side-nav">
        <button
          className={`side-btn ${page === 'chat' ? 'active' : ''}`}
          onClick={() => onNavigate('chat')}
          title="对话生图"
        >
          <IconChat />
          <span>对话生图</span>
        </button>
        <button
          className={`side-btn ${page === 'canvas' ? 'active' : ''}`}
          onClick={() => onNavigate('canvas')}
          title="无限画布"
        >
          <IconCanvas />
          <span>无限画布</span>
        </button>
      </nav>

      <div className="sidebar-foot">
        <button className="theme-btn" onClick={() => setNight(!night)} title={night ? '切换到浅色主题' : '切换到深色主题'}>
          {night ? <IconSun /> : <IconMoon />}
          <span>{night ? '切换到浅色' : '切换到深色'}</span>
        </button>
        <div className="side-meta">Qwen-Image 2.1 · Ascend 910</div>
      </div>
    </aside>
  );
}
