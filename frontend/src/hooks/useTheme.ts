import { useState } from 'react'

/** Light/dark theme, kept on <html data-theme> (set before first paint by index.html) and remembered per browser. */
export function useTheme() {
  const [theme, setTheme] = useState<'dark' | 'light'>(() => (document.documentElement.dataset.theme === 'light' ? 'light' : 'dark'))
  const toggleTheme = () => {
    const next = theme === 'dark' ? 'light' : 'dark'
    setTheme(next)
    if (next === 'light') document.documentElement.dataset.theme = 'light'
    else delete document.documentElement.dataset.theme
    try { localStorage.setItem('ragcore-theme', next) } catch { /* storage unavailable */ }
  }
  return { theme, toggleTheme }
}
