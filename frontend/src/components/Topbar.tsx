import { useEffect, useRef, useState } from 'react'
import { Link } from 'react-router-dom'
import type { User } from '../api'
import { BrandMark, MenuIcon, MoonIcon, SunIcon } from './Icons'

interface Props {
  user: User | null
  mode: string | null
  theme: 'dark' | 'light'
  /** Which page this bar sits on: decides the menu's page link (Admin <-> Back to chat). */
  page?: 'chat' | 'admin'
  /** Omitted on pages without a sidebar. */
  onToggleSidebar?: () => void
  onToggleTheme: () => void
  onToggleMode: () => void
  onLogout: () => void
}

export function Topbar({ user, mode, theme, page = 'chat', onToggleSidebar, onToggleTheme, onToggleMode, onLogout }: Props) {
  const [open, setOpen] = useState(false)
  const menuRef = useRef<HTMLDivElement>(null)

  useEffect(() => {
    if (!open) return
    const onDown = (e: MouseEvent) => { if (!menuRef.current?.contains(e.target as Node)) setOpen(false) }
    const onKey = (e: KeyboardEvent) => { if (e.key === 'Escape') setOpen(false) }
    document.addEventListener('mousedown', onDown)
    document.addEventListener('keydown', onKey)
    return () => { document.removeEventListener('mousedown', onDown); document.removeEventListener('keydown', onKey) }
  }, [open])

  return (
    <header className="topbar">
      {onToggleSidebar && (
        <button type="button" className="icon-btn" aria-label="Toggle sidebar" onClick={onToggleSidebar}>
          <MenuIcon className="icon" />
        </button>
      )}
      <div className="topbar-brand">
        <BrandMark />
        <div>
          <h1>STANDARDS Audit Intelligence</h1>
          <p className="subtitle">Audit reports and auditing standards, searched with sources</p>
        </div>
      </div>
      <div className="topbar-actions">
        <button
          type="button"
          className="icon-btn"
          aria-label={`Switch to ${theme === 'dark' ? 'light' : 'dark'} theme`}
          title={`Switch to ${theme === 'dark' ? 'light' : 'dark'} theme`}
          onClick={onToggleTheme}
        >
          {theme === 'dark' ? <SunIcon className="icon" /> : <MoonIcon className="icon" />}
        </button>
        {user && (
          <div className="user-menu" ref={menuRef}>
            <button type="button" className="user-chip" aria-haspopup="menu" aria-expanded={open} onClick={() => setOpen((o) => !o)}>
              <span className="avatar">{user.username.charAt(0).toUpperCase()}</span>
              <span className="user-name">{user.username}</span>
            </button>
            {open && (
              <div className="menu" role="menu">
                <div className="menu-row muted small">Signed in as <strong>{user.username}</strong>{user.role === 'admin' && ' (admin)'}</div>
                {mode && (
                  <button type="button" role="menuitem" className="menu-item" onClick={onToggleMode} title="Global retrieval mode (affects all users)">
                    Retrieval mode: <span className="mode-badge">{mode}</span>
                  </button>
                )}
                {page === 'admin' ? (
                  <Link role="menuitem" className="menu-item" to="/">Back to chat</Link>
                ) : user.role === 'admin' && (
                  <Link role="menuitem" className="menu-item" to="/admin">Admin</Link>
                )}
                <button type="button" role="menuitem" className="menu-item" onClick={onLogout}>Sign out</button>
              </div>
            )}
          </div>
        )}
      </div>
    </header>
  )
}
