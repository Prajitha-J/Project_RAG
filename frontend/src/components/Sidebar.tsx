import { useCallback, useEffect, useRef } from 'react'
import type { SessionSummary } from '../api'
import { CloseIcon, PlusIcon } from './Icons'

function relativeTime(iso: string): string {
  const t = new Date(iso).getTime()
  if (Number.isNaN(t)) return ''
  const s = Math.max(0, (Date.now() - t) / 1000)
  if (s < 60) return 'just now'
  if (s < 3600) return `${Math.floor(s / 60)}m ago`
  if (s < 86400) return `${Math.floor(s / 3600)}h ago`
  if (s < 7 * 86400) return `${Math.floor(s / 86400)}d ago`
  return new Date(t).toLocaleDateString()
}

export const SIDEBAR_MIN = 200
export const SIDEBAR_MAX = 440

interface Props {
  sessions: SessionSummary[] | null
  error: boolean
  activeId: number | null
  collapsed: boolean
  width: number
  onWidth: (w: number) => void
  onSelect: (id: number) => void
  onDelete: (id: number) => void
  onNew: () => void
  /** Session ids whose answer we're no longer watching live (navigated away, or Stop) but haven't confirmed finished yet -- see ChatPage's pollForAnswer. */
  pendingIds: Set<number>
}

export function Sidebar({ sessions, error, activeId, collapsed, width, onWidth, onSelect, onDelete, onNew, pendingIds }: Props) {
  const dragging = useRef(false)
  const clamp = useCallback((w: number) => Math.min(SIDEBAR_MAX, Math.max(SIDEBAR_MIN, w)), [])

  useEffect(() => {
    const move = (e: PointerEvent) => { if (dragging.current) onWidth(clamp(e.clientX)) }
    const up = () => { dragging.current = false; document.body.classList.remove('resizing') }
    window.addEventListener('pointermove', move)
    window.addEventListener('pointerup', up)
    return () => { window.removeEventListener('pointermove', move); window.removeEventListener('pointerup', up) }
  }, [clamp, onWidth])

  return (
    <>
      <aside className={`sidebar${collapsed ? ' collapsed' : ''}`} style={{ width: collapsed ? 0 : width }} aria-hidden={collapsed}>
        <div className="sidebar-inner">
          <button type="button" className="btn-new" onClick={onNew}>
            <PlusIcon className="icon" /> New chat
          </button>
          <div className="sidebar-label">Recent chats</div>
          <nav className="session-list">
            {error && <p className="muted small pad">History unavailable.</p>}
            {!error && sessions === null && <p className="muted small pad">Loading…</p>}
            {!error && sessions?.length === 0 && <p className="muted small pad">No saved chats yet.</p>}
            {sessions?.map((s) => (
              <div key={s.id} className={`session-item${s.id === activeId ? ' active' : ''}`}>
                <button type="button" className="session-open" onClick={() => onSelect(s.id)} title={s.title || 'Untitled chat'}>
                  <span className="session-title">
                    {pendingIds.has(s.id) && <span className="status-dot session-pending-dot" title="Still waiting on a response for this chat" />}
                    {s.title || 'Untitled chat'}
                  </span>
                  <span className="session-meta">{s.message_count} msg · {relativeTime(s.updated_at)}</span>
                </button>
                <button type="button" className="session-delete" aria-label="Delete chat" onClick={() => onDelete(s.id)}>
                  <CloseIcon className="icon small" />
                </button>
              </div>
            ))}
          </nav>
        </div>
      </aside>
      {!collapsed && (
        <div
          className="sidebar-resize"
          role="separator"
          aria-orientation="vertical"
          aria-label="Resize sidebar"
          aria-valuenow={width}
          aria-valuemin={SIDEBAR_MIN}
          aria-valuemax={SIDEBAR_MAX}
          tabIndex={0}
          onPointerDown={(e) => { dragging.current = true; document.body.classList.add('resizing'); e.preventDefault() }}
          onKeyDown={(e) => {
            if (e.key === 'ArrowLeft') onWidth(clamp(width - 16))
            if (e.key === 'ArrowRight') onWidth(clamp(width + 16))
          }}
        />
      )}
    </>
  )
}
