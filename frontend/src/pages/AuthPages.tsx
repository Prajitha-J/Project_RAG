import { useState, type FormEvent } from 'react'
import { Link } from 'react-router-dom'
import { api } from '../api'
import { BrandMark } from '../components/Icons'

// Names only: the live counts endpoint needs a session, and hard-coded numbers would go stale.
const COLLECTIONS = ['SAI audit reports', 'STANDARDS standards', 'ENVAUDIT environmental audits', 'CAG audit manuals']

function AuthForm({ mode }: { mode: 'login' | 'signup' }) {
  const [username, setUsername] = useState('')
  const [password, setPassword] = useState('')
  const [error, setError] = useState('')
  const [busy, setBusy] = useState(false)
  const isLogin = mode === 'login'

  async function submit(e: FormEvent) {
    e.preventDefault()
    setError('')
    setBusy(true)
    try {
      if (isLogin) await api.login(username.trim(), password)
      else await api.signup(username.trim(), password)
      // Full navigation so the new session cookie is used from the start.
      window.location.assign('/')
    } catch (err) {
      setError(err instanceof Error ? err.message : String(err))
      setBusy(false)
    }
  }

  return (
    <div className="auth-shell">
      {/* Navy brand panel; hidden on narrow screens, where the form's own header carries the brand. */}
      <aside className="auth-panel" aria-hidden="true">
        <svg className="auth-rings" viewBox="0 0 600 600">
          <circle cx="300" cy="300" r="290" />
          <circle cx="300" cy="300" r="230" />
          <path d="M10 300h580M300 10c-140 90-140 490 0 580M300 10c140 90 140 490 0 580M48 160h504M48 440h504" />
        </svg>
        <div className="auth-panel-top">
          <BrandMark className="brand-mark-auth" />
          <span className="auth-panel-name">STANDARDS Audit Intelligence</span>
        </div>
        <div className="auth-panel-body">
          <p className="eyebrow">Audit knowledge base</p>
          <h2>Audit reports and auditing standards, searched with sources.</h2>
          <ul className="auth-collections">
            {COLLECTIONS.map((c) => <li key={c}>{c}</li>)}
          </ul>
        </div>
        <p className="auth-panel-foot">Every answer cites the document and page it comes from.</p>
      </aside>

      <form className="auth-card" onSubmit={submit}>
        <div className="auth-brand">
          <BrandMark className="brand-mark-auth" />
          <span>STANDARDS Audit Intelligence</span>
        </div>
        <div className="auth-heading">
          <h1>{isLogin ? 'Sign in' : 'Create an account'}</h1>
          <p className="muted">{isLogin ? 'Use your account to continue.' : 'Choose a username and password.'}</p>
        </div>
        <label>
          Username
          <input autoFocus autoComplete="username" value={username} onChange={(e) => setUsername(e.target.value)} required />
        </label>
        <label>
          Password
          <input type="password" autoComplete={isLogin ? 'current-password' : 'new-password'} value={password} onChange={(e) => setPassword(e.target.value)} required />
        </label>
        {!isLogin && <p className="auth-hint">At least 3 characters for the username (letters, digits, . _ -), and 8 for the password.</p>}
        {error && <p className="auth-error" role="alert">{error}</p>}
        <button type="submit" className="btn-primary" disabled={busy}>
          {busy ? 'Please wait…' : isLogin ? 'Sign in' : 'Create account'}
        </button>
        <p className="auth-switch muted">
          {isLogin ? (
            <>No account? <Link to="/signup">Sign up</Link></>
          ) : (
            <>Already have an account? <Link to="/login">Sign in</Link></>
          )}
        </p>
      </form>
    </div>
  )
}

export const LoginPage = () => <AuthForm mode="login" />
export const SignupPage = () => <AuthForm mode="signup" />
