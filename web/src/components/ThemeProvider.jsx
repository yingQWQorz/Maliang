import { createContext, useContext, useEffect, useState } from 'react';

const ThemeContext = createContext(null);

const THEMES = [{ key: 'green', label: '青绿' }];

export function ThemeProvider({ children }) {
  // 新版默认深色主题；用独立 key 避免被旧版存储的浅色偏好覆盖
  const [night, setNight] = useState(() => {
    const saved = localStorage.getItem('hdml-v2-night');
    return saved === null ? true : saved === 'true';
  });
  const theme = 'green';

  useEffect(() => {
    document.documentElement.setAttribute('data-theme', theme);
    document.documentElement.setAttribute('data-night', String(night));
    localStorage.setItem('hdml-v2-night', String(night));
  }, [night, theme]);

  const value = { theme, setTheme: () => {}, night, setNight, themes: THEMES };
  return <ThemeContext.Provider value={value}>{children}</ThemeContext.Provider>;
}

export function useTheme() {
  const ctx = useContext(ThemeContext);
  if (!ctx) throw new Error('useTheme must be used within ThemeProvider');
  return ctx;
}
