import { useCallback, useEffect, useMemo, useState, type FormEvent } from 'react'
import { useNavigate } from 'react-router-dom'
import { api, AuthError, type AdminSession, type AdminUser, type Role, type Source, type StoredMessage, type User } from '../api'
import { AssistantMessage } from '../components/AssistantMessage'
import { DocViewer } from '../components/DocViewer'
import { CloseIcon } from '../components/Icons'
import { Topbar } from '../components/Topbar'
import { UserMessage } from '../components/UserMessage'
import { useTheme } from '../hooks/useTheme'

const fmtDate = (s: string | null | undefined) => {
  if (!s) return '—'
  const d = new Date(s)
  return Number.isNaN(d.getTime()) ? s : d.toLocaleString()
}
const errText = (e: unknown) => (e instanceof Error ? e.message : String(e))
const isOpenable = (s: Source) => !!s.has_source_pdf

/** Accounts and every user's chats; a chat opens read-only, rendered exactly as its owner saw it. */
export default function AdminPage() {
  const navigate = useNavigate()
  const { theme, toggleTheme } = useTheme()
  const [user, setUser] = useState<User | null>(null)
  const [mode, setMode] = useState<string | null>(null)
  const [users, setUsers] = useState<AdminUser[] | null>(null)
  const [sessions, setSessions] = useState<AdminSession[] | null>(null)
  const [loadError, setLoadError] = useState<string | null>(null)
  const [filter, setFilter] = useState('')
  const [open, setOpen] = useState<AdminSession | null>(null)

  const loadUsers = useCallback(() => api.adminUsers().then((r) => setUsers(r.users)).catch((e) => { if (!(e instanceof AuthError)) setLoadError(errText(e)) }), [])
  const loadSessions = useCallback(() => api.adminSessions().then((r) => setSessions(r.sessions)).catch((e) => { if (!(e instanceof AuthError)) setLoadError(errText(e)) }), [])

  useEffect(() => {
    api.me().then(({ user }) => {
      if (user.role !== 'admin') { navigate('/', { replace: true }); return }
      setUser(user)
      loadUsers()
      loadSessions()
    }).catch(() => {})
    api.health().then(({ retrieval_mode }) => setMode(retrieval_mode)).catch(() => {})
  }, [navigate, loadUsers, loadSessions])

  async function toggleMode() {
    if (!mode) return
    try { setMode((await api.setMode(mode === 'key_summary' ? 'full_content' : 'key_summary')).mode) } catch (e) { alert(`Could not change retrieval mode: ${errText(e)}`) }
  }

  const shown = useMemo(() => {
    const q = filter.trim().toLowerCase()
    if (!sessions || !q) return sessions
    return sessions.filter((s) => (s.title ?? '').toLowerCase().includes(q) || (s.owner ?? 'unowned').toLowerCase().includes(q))
  }, [sessions, filter])

  return (
    <div className="app admin-app">
      <Topbar
        user={user}
        mode={mode}
        theme={theme}
        page="admin"
        onToggleTheme={toggleTheme}
        onToggleMode={toggleMode}
        onLogout={async () => { await api.logout().catch(() => {}); window.location.assign('/login') }}
      />
      <main className="admin-main">
        <div className="admin-column">
          <div className="admin-heading">
            <span className="eyebrow">Administration</span>
            <h2>Accounts and conversations</h2>
          </div>
          {loadError && <p className="error-text">Could not load: {loadError}</p>}
          <UsersSection users={users} selfId={user?.id} onChanged={() => { loadUsers(); loadSessions() }} />
          <section className="admin-section">
            <div className="admin-section-head">
              <h3>All conversations <span className="count">{sessions?.length ?? '…'}</span></h3>
              <input className="admin-input admin-search" type="search" placeholder="Filter by title or user" value={filter} onChange={(e) => setFilter(e.target.value)} />
            </div>
            <div className="table-wrap">
              <table className="data-table">
                <thead><tr><th>User</th><th>Title</th><th className="num">Messages</th><th>Last active</th></tr></thead>
                <tbody>
                  {shown === null ? (
                    <tr className="empty-row"><td colSpan={4}>Loading…</td></tr>
                  ) : shown.length === 0 ? (
                    <tr className="empty-row"><td colSpan={4}>{filter ? 'No conversation matches.' : 'No conversations yet.'}</td></tr>
                  ) : shown.map((s) => (
                    <tr key={s.id} className="clickable" tabIndex={0} onClick={() => setOpen(s)} onKeyDown={(e) => { if (e.key === 'Enter') setOpen(s) }}>
                      <td><span className={`owner-pill${s.owner ? '' : ' unowned'}`}>{s.owner ?? 'unowned'}</span></td>
                      <td className="title-cell">{s.title || `Session ${s.id}`}</td>
                      <td className="num">{s.message_count}</td>
                      <td className="nowrap muted">{fmtDate(s.updated_at)}</td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          </section>
        </div>
      </main>
      {open && <Transcript session={open} onClose={() => setOpen(null)} />}
    </div>
  )
}

function UsersSection({ users, selfId, onChanged }: { users: AdminUser[] | null; selfId?: number; onChanged: () => void }) {
  const [username, setUsername] = useState('')
  const [password, setPassword] = useState('')
  const [role, setRole] = useState<Role>('user')
  const [error, setError] = useState<string | null>(null)
  const [busy, setBusy] = useState(false)

  async function add(e: FormEvent) {
    e.preventDefault()
    setError(null)
    setBusy(true)
    try {
      await api.adminCreateUser(username.trim(), password, role)
      setUsername(''); setPassword(''); setRole('user')
      onChanged()
    } catch (err) {
      if (!(err instanceof AuthError)) setError(errText(err))
    } finally {
      setBusy(false)
    }
  }
  async function changeRole(u: AdminUser) {
    try { await api.adminSetRole(u.id, u.role === 'admin' ? 'user' : 'admin'); onChanged() } catch (e) { if (!(e instanceof AuthError)) alert(`Could not change role: ${errText(e)}`) }
  }
  async function remove(u: AdminUser) {
    if (!confirm(`Delete user "${u.username}"? Their past conversations stay (unowned); only the login is removed.`)) return
    try { await api.adminDeleteUser(u.id); onChanged() } catch (e) { if (!(e instanceof AuthError)) alert(`Could not delete user: ${errText(e)}`) }
  }

  return (
    <section className="admin-section">
      <div className="admin-section-head">
        <h3>Users <span className="count">{users?.length ?? '…'}</span></h3>
      </div>
      <form className="admin-form" onSubmit={add}>
        <input className="admin-input" placeholder="Username" autoComplete="off" value={username} onChange={(e) => setUsername(e.target.value)} required />
        <input className="admin-input" type="password" placeholder="Password" autoComplete="new-password" value={password} onChange={(e) => setPassword(e.target.value)} required />
        <select className="admin-input" value={role} onChange={(e) => setRole(e.target.value as Role)} aria-label="Role">
          <option value="user">user</option>
          <option value="admin">admin</option>
        </select>
        <button type="submit" className="btn-primary small" disabled={busy || !username.trim() || !password}>Add user</button>
      </form>
      {error && <p className="error-text">{error}</p>}
      <div className="table-wrap">
        <table className="data-table">
          <thead><tr><th>Username</th><th>Role</th><th>Created</th><th className="actions-col" aria-label="Actions" /></tr></thead>
          <tbody>
            {users === null ? (
              <tr className="empty-row"><td colSpan={4}>Loading…</td></tr>
            ) : users.length === 0 ? (
              <tr className="empty-row"><td colSpan={4}>No users found.</td></tr>
            ) : users.map((u) => {
              const self = u.id === selfId
              return (
                <tr key={u.id}>
                  <td>{u.username}{self && <span className="muted small"> (you)</span>}</td>
                  <td><span className={`role-pill ${u.role}`}>{u.role}</span></td>
                  <td className="nowrap muted">{fmtDate(u.created_at)}</td>
                  <td className="row-actions">
                    <button type="button" className="btn small" disabled={self} title={self ? "You can't change your own role" : undefined} onClick={() => changeRole(u)}>
                      Make {u.role === 'admin' ? 'user' : 'admin'}
                    </button>
                    <button type="button" className="btn small danger" disabled={self} title={self ? "You can't delete your own account" : undefined} onClick={() => remove(u)}>
                      Delete
                    </button>
                  </td>
                </tr>
              )
            })}
          </tbody>
        </table>
      </div>
    </section>
  )
}

/** Read-only transcript drawer: the same message components as the chat, so citations, references and admin panels match. */
function Transcript({ session, onClose }: { session: AdminSession; onClose: () => void }) {
  const [messages, setMessages] = useState<StoredMessage[] | null>(null)
  const [error, setError] = useState<string | null>(null)
  const [viewing, setViewing] = useState<Source | null>(null)

  useEffect(() => {
    api.session(session.id).then((r) => setMessages(r.messages)).catch((e) => { if (!(e instanceof AuthError)) setError(errText(e)) })
  }, [session.id])
  useEffect(() => {
    const onKey = (e: KeyboardEvent) => { if (e.key === 'Escape' && !viewing) onClose() }
    document.addEventListener('keydown', onKey)
    return () => document.removeEventListener('keydown', onKey)
  }, [onClose, viewing])

  return (
    <>
      <div className="scrim" onClick={onClose} />
      <aside className="drawer transcript-drawer" role="dialog" aria-label="Conversation transcript">
        <header className="drawer-head">
          <div className="drawer-title">
            <strong>{session.title || `Session ${session.id}`}</strong>
            <span className="muted"> · {session.owner ?? 'unowned'} · {fmtDate(session.updated_at)}</span>
          </div>
          <button type="button" className="icon-btn" aria-label="Close" onClick={onClose}>
            <CloseIcon className="icon" />
          </button>
        </header>
        <div className="transcript-body">
          <div className="chat-column">
            {error && <p className="error-text">Could not load conversation: {error}</p>}
            {!messages && !error && <div className="loading-row"><span className="spinner" aria-hidden="true" /> Loading conversation…</div>}
            {messages?.length === 0 && <p className="muted">No messages.</p>}
            {messages?.map((m) =>
              m.role === 'user' ? (
                <UserMessage key={m.id} text={m.content} editable={false} onSave={() => {}} />
              ) : (
                <AssistantMessage key={m.id} payload={{ ok: true, answer: m.content, ...(m.meta ?? {}) }} isAdmin onOpenSource={setViewing} isOpenable={isOpenable} />
              ),
            )}
          </div>
        </div>
      </aside>
      {viewing && <DocViewer source={viewing} onClose={() => setViewing(null)} />}
    </>
  )
}
