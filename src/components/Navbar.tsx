import type { ThemePreference } from '../types/screening';

interface NavbarProps {
  theme: ThemePreference;
  resolvedDark: boolean;
  onToggleTheme: () => void;
}

export function Navbar({ theme, resolvedDark, onToggleTheme }: NavbarProps) {
  const themeLabel =
    theme === 'system'
      ? `Theme: Auto (${resolvedDark ? 'Dark' : 'Light'})`
      : `Theme: ${resolvedDark ? 'Dark' : 'Light'}`;

  return (
    <nav aria-label="Primary navigation">
      <div className="wrap">
        <b>RetinaScreen</b>
        <div className="nav-links">
          <a href="#about">About</a>
          <a href="#how">How it works</a>
          <a href="#try">Screen an image</a>
          <button
            type="button"
            className="theme-btn"
            onClick={onToggleTheme}
            aria-label={`Switch color theme. Current: ${themeLabel}`}
            title="Cycle theme (Auto / Light / Dark)"
          >
            <span aria-hidden="true">{resolvedDark ? '☾' : '☀'}</span>
            <span>{theme === 'system' ? 'Auto' : resolvedDark ? 'Dark' : 'Light'}</span>
          </button>
        </div>
      </div>
    </nav>
  );
}

