import { useEffect, useState } from 'react';
import { AboutSection } from './components/AboutSection';
import { Footer } from './components/Footer';
import { Hero } from './components/Hero';
import { HowItWorksSection } from './components/HowItWorksSection';
import { Navbar } from './components/Navbar';
import { ScreeningSection } from './components/ScreeningSection';
import type { ThemePreference } from './types/screening';

export default function App() {
  const [theme, setTheme] = useState<ThemePreference>('system');
  const [systemDark, setSystemDark] = useState<boolean>(() => {
    if (typeof window === 'undefined' || !window.matchMedia) return false;
    return window.matchMedia('(prefers-color-scheme: dark)').matches;
  });

  useEffect(() => {
    const media = window.matchMedia('(prefers-color-scheme: dark)');
    const onChange = () => setSystemDark(media.matches);
    media.addEventListener('change', onChange);
    return () => media.removeEventListener('change', onChange);
  }, []);

  useEffect(() => {
    const root = document.documentElement;
    if (theme === 'system') {
      root.removeAttribute('data-theme');
    } else {
      root.setAttribute('data-theme', theme);
    }
  }, [theme]);

  const resolvedDark = theme === 'system' ? systemDark : theme === 'dark';

  const handleToggleTheme = () => {
    setTheme((prev) => {
      if (prev === 'system') return systemDark ? 'light' : 'dark';
      if (prev === 'dark') return 'light';
      return 'system';
    });
  };

  return (
    <>
      <Navbar theme={theme} resolvedDark={resolvedDark} onToggleTheme={handleToggleTheme} />
      <Hero />
      <main>
        <AboutSection />
        <HowItWorksSection />
        <ScreeningSection />
      </main>
      <Footer />
    </>
  );
}

