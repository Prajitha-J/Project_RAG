import { useCallback, useEffect, useLayoutEffect, useMemo, useRef, useState, type KeyboardEvent } from 'react'
import { api, AuthError, streamChat, type ChatPayload, type CorpusRef, type LiveDoc, type ProgressEvent, type SessionEventData, type SessionSummary, type Source, type StoredMessage, type User } from '../api'
import { AdmPanel } from '../components/AdmPanel'
import { AssistantMessage } from '../components/AssistantMessage'
import { DocViewer } from '../components/DocViewer'
import { EmptyState } from '../components/EmptyState'
import { AttachIcon, SendIcon, StopIcon } from '../components/Icons'
import { LiveDocViewer } from '../components/LiveDocViewer'
import { LiveTrace } from '../components/LiveTrace'
import { Sidebar, SIDEBAR_MAX, SIDEBAR_MIN } from '../components/Sidebar'
import { Topbar } from '../components/Topbar'
import { LiveDocChips } from '../components/LiveDocChips'
import { UserMessage } from '../components/UserMessage'
import { useLiveDocs } from '../hooks/useLiveDocs'
import { useTheme } from '../hooks/useTheme'

type Msg =
  | { kind: 'user'; text: string; id?: number }
  | { kind: 'assistant'; payload: ChatPayload }
  | { kind: 'stopped' }
type Viewing = { kind: 'corpus'; source: Source } | { kind: 'live'; docId: string; title: string; page: number }

// On narrow screens the sidebar is an overlay, so it starts closed and closes
// after picking a chat; the saved preference only applies to wide screens.
const isNarrow = () => window.matchMedia('(max-width: 760px)').matches

function readStored<T>(key: string, parse: (v: string) => T | null, fallback: T): T {
  try {
    const v = localStorage.getItem(key)
    const parsed = v != null ? parse(v) : null
    return parsed ?? fallback
  } catch {
    return fallback
  }
}
function store(key: string, value: string) {
  try { localStorage.setItem(key, value) } catch { /* storage unavailable */ }
}

function toMsgs(stored: StoredMessage[]): Msg[] {
  return stored.map((m): Msg =>
    m.role === 'user'
      ? { kind: 'user', text: m.content, id: m.id }
      : { kind: 'assistant', payload: { ok: true, answer: m.content, ...(m.meta ?? {}) } },
  )
}

export default function ChatPage() {
  const [user, setUser] = useState<User | null>(null)
  const [mode, setMode] = useState<string | null>(null)
  const { theme, toggleTheme } = useTheme()
  const [sessions, setSessions] = useState<SessionSummary[] | null>(null)
  const [sessionsError, setSessionsError] = useState(false)
  const [sessionId, setSessionId] = useState<number | null>(null)
  const [messages, setMessages] = useState<Msg[]>([])
  const [loadingSession, setLoadingSession] = useState(false)
  const [progress, setProgress] = useState<ProgressEvent[] | null>(null)
  const [input, setInput] = useState('')
  const [viewing, setViewing] = useState<Viewing | null>(null)
  const [admDoc, setAdmDoc] = useState<LiveDoc | null>(null)
  const [collapsed, setCollapsed] = useState(() => isNarrow() || readStored('ragcore-sidebar-collapsed', (v) => v === 'true', false))
  const [width, setWidth] = useState(() =>
    readStored('ragcore-sidebar-width', (v) => { const n = Number(v); return n >= SIDEBAR_MIN && n <= SIDEBAR_MAX ? n : null }, 260),
  )

  // Sessions we've stopped watching live (navigated away mid-answer, or hit
  // Stop) but haven't confirmed the outcome of yet -- see
  // markPendingAndPoll/pollForAnswer below. Badged in the sidebar; cleared
  // once polling actually finds the saved answer (or gives up).
  const [pendingSessions, setPendingSessions] = useState<Set<number>>(new Set())

  const abortRef = useRef<AbortController | null>(null)
  const logRef = useRef<HTMLDivElement>(null)
  const inputRef = useRef<HTMLTextAreaElement>(null)
  const fileInputRef = useRef<HTMLInputElement>(null)
  const sessionIdRef = useRef<number | null>(null)
  const activePolls = useRef<Set<number>>(new Set())
  const busy = progress !== null
  const isAdmin = user?.role === 'admin'
  const live = useLiveDocs(sessionId)
  const liveById = useMemo(() => new Map(live.docs.map((d) => [d.doc_id, d])), [live.docs])

  useEffect(() => { sessionIdRef.current = sessionId }, [sessionId])

  // A citation or matrix reference opens the uploaded document's page viewer
  // when it points at one of this chat's documents, otherwise the corpus PDF.
  const openRef = useCallback((r: CorpusRef | Source) => {
    const doc = liveById.get(String(r.doc_id))
    if (doc) setViewing({ kind: 'live', docId: doc.doc_id, title: doc.filename, page: Number(r.page) || 1 })
    else setViewing({ kind: 'corpus', source: { citation_index: 0, ...r, doc_id: String(r.doc_id), chunk_id: r.chunk_id != null ? String(r.chunk_id) : undefined } as Source })
  }, [liveById])
  const isOpenable = useCallback((s: Source) => !!s.has_source_pdf || liveById.has(s.doc_id), [liveById])
  const viewDoc = useCallback((d: LiveDoc) => setViewing({ kind: 'live', docId: d.doc_id, title: d.filename, page: 1 }), [])

  async function uploadFile(file: File) {
    const sid = await live.upload(file)
    if (sid != null && sid !== sessionId) { setSessionId(sid); loadSessions() }
  }

  // Attach button in the composer -- the only way to upload now (see
  // the Documents tab this replaced): whatever chat is currently open (a fresh
  // one, sessionId === null, or an existing one) is unambiguously where the
  // upload goes, the same binding send() already relies on correctly.
  function pickFile(files: FileList | null) {
    const file = files?.[0]
    if (!file) return
    if (file.type && file.type !== 'application/pdf') { alert('Only PDF files can be uploaded.'); return }
    uploadFile(file)
  }

  const loadSessions = useCallback(async () => {
    try {
      const { sessions } = await api.sessions()
      setSessions(sessions)
      setSessionsError(false)
    } catch (e) {
      if (!(e instanceof AuthError)) setSessionsError(true)
    }
  }, [])

  useEffect(() => {
    api.me().then(({ user }) => setUser(user)).catch(() => {})
    api.health().then(({ retrieval_mode }) => setMode(retrieval_mode)).catch(() => {})
    loadSessions()
  }, [loadSessions])

  // Entering the narrow layout (the sidebar becomes an overlay) closes it.
  useEffect(() => {
    const mq = window.matchMedia('(max-width: 760px)')
    const onChange = (e: MediaQueryListEvent) => { if (e.matches) setCollapsed(true) }
    mq.addEventListener('change', onChange)
    return () => mq.removeEventListener('change', onChange)
  }, [])

  // Keep the newest content in view; a fresh chat's welcome screen starts at its top instead.
  useLayoutEffect(() => {
    const el = logRef.current
    if (el) el.scrollTop = messages.length > 0 || progress || loadingSession ? el.scrollHeight : 0
  }, [messages, progress, loadingSession])

  const toggleSidebar = () => setCollapsed((c) => { if (!isNarrow()) store('ragcore-sidebar-collapsed', String(!c)); return !c })
  const closeSidebarIfNarrow = () => { if (isNarrow()) setCollapsed(true) }
  const changeWidth = useCallback((w: number) => { setWidth(w); store('ragcore-sidebar-width', String(w)) }, [])

  async function toggleMode() {
    if (!mode) return
    const next = mode === 'key_summary' ? 'full_content' : 'key_summary'
    try {
      const res = await api.setMode(next)
      setMode(res.mode)
    } catch (e) {
      alert(`Could not change retrieval mode: ${e instanceof Error ? e.message : e}`)
    }
  }

  function stopStreaming() {
    abortRef.current?.abort()
    abortRef.current = null
    setProgress(null)
  }

  // The backend saves the assistant answer as soon as the pipeline itself
  // finishes, from the same background thread that runs it -- independent
  // of whether this tab is still connected (see server.py's api_chat_stream
  // worker()). So "stopped watching" is never "lost forever": this polls
  // /api/sessions/{id} for chat_db to gain a new message, badges the chat
  // in the sidebar meanwhile, and reveals the real answer the moment it
  // lands -- replacing the current view if we're still looking at that
  // chat, updating the sidebar either way. Gives up after 5 minutes so a
  // genuinely crashed turn doesn't leave a badge stuck forever.
  function markPendingAndPoll(id: number | null) {
    if (id == null || activePolls.current.has(id)) return
    activePolls.current.add(id)
    setPendingSessions((s) => new Set(s).add(id))
    pollForAnswer(id)
  }

  async function pollForAnswer(id: number) {
    const clear = () => {
      activePolls.current.delete(id)
      setPendingSessions((s) => { if (!s.has(id)) return s; const n = new Set(s); n.delete(id); return n })
    }
    let baseline: number
    try {
      baseline = (await api.session(id)).messages.length
    } catch {
      clear()
      return
    }
    const deadline = Date.now() + 5 * 60 * 1000
    while (Date.now() < deadline) {
      await new Promise((r) => setTimeout(r, 4000))
      let stored: { messages: StoredMessage[] }
      try { stored = await api.session(id) } catch { continue }
      if (stored.messages.length > baseline) {
        if (sessionIdRef.current === id) setMessages(toMsgs(stored.messages))
        loadSessions()
        clear()
        return
      }
    }
    clear()
  }

  // The Stop button: leaves a visible marker so the abandoned turn doesn't
  // just vanish, then starts watching for the real answer in the
  // background (see markPendingAndPoll) -- Stop only means "I've stopped
  // waiting on this specific view", not "throw the answer away".
  function stopGeneration() {
    if (!busy) return
    stopStreaming()
    setMessages((m) => [...m, { kind: 'stopped' }])
    markPendingAndPoll(sessionId)
  }

  function newChat() {
    if (busy) markPendingAndPoll(sessionId)
    stopStreaming()
    setSessionId(null)
    setMessages([])
    closeSidebarIfNarrow()
    inputRef.current?.focus()
  }

  async function selectSession(id: number) {
    if (id === sessionId && !loadingSession) return
    if (busy) markPendingAndPoll(sessionId)
    stopStreaming()
    closeSidebarIfNarrow()
    setSessionId(id)
    setMessages([])
    setLoadingSession(true)
    try {
      // Reopening a chat you left mid-answer (it may still be in
      // pendingSessions) shows whatever's stored right now -- possibly not
      // yet the answer -- while the poll keeps watching in the background
      // and will refresh this same view the moment the answer lands.
      const { messages: stored } = await api.session(id)
      setMessages(toMsgs(stored))
    } catch (e) {
      if (!(e instanceof AuthError)) {
        setMessages([{ kind: 'assistant', payload: { ok: false, error: `Could not load chat: ${e instanceof Error ? e.message : e}` } }])
      }
    } finally {
      setLoadingSession(false)
    }
  }

  async function deleteSession(id: number) {
    try {
      await api.deleteSession(id)
    } catch (e) {
      if (!(e instanceof AuthError)) alert(`Could not delete chat: ${e instanceof Error ? e.message : e}`)
      return
    }
    if (id === sessionId) newChat()
    activePolls.current.delete(id)
    setPendingSessions((s) => { if (!s.has(id)) return s; const n = new Set(s); n.delete(id); return n })
    loadSessions()
  }

  async function send(question?: string) {
    const text = (question ?? input).trim()
    if (!text || busy) return
    if (question == null) setInput('')
    setMessages((m) => [...m, { kind: 'user', text }])
    setProgress([])
    const controller = new AbortController()
    abortRef.current = controller

    let final: ChatPayload | null = null
    try {
      for await (const { event, data } of streamChat(text, sessionId, controller.signal)) {
        if (event === 'session') {
          const d = data as SessionEventData
          if (d.session_id != null && d.session_id !== sessionId) { setSessionId(d.session_id); loadSessions() }
          // Stamps the just-sent user turn with its real chat_db id, so it
          // can later be edited (edit needs the id to truncate the session
          // back to exactly this point -- see editMessage/deleteMessagesFrom).
          if (d.user_message_id != null) {
            setMessages((m) => {
              const i = [...m].reverse().findIndex((x) => x.kind === 'user' && x.id == null)
              if (i === -1) return m
              const idx = m.length - 1 - i
              const copy = [...m]
              copy[idx] = { ...(copy[idx] as Extract<Msg, { kind: 'user' }>), id: d.user_message_id! }
              return copy
            })
          }
        } else if (event === 'done') {
          final = data as ChatPayload
        } else {
          setProgress((p) => [...(p ?? []), data as ProgressEvent])
        }
      }
      if (!final) throw new Error('Stream ended before an answer arrived')
      if (final.session_id != null) setSessionId(final.session_id)
    } catch (e) {
      if (controller.signal.aborted || e instanceof AuthError) return
      final = { ok: false, error: e instanceof Error ? e.message : String(e) }
    } finally {
      if (abortRef.current === controller) { abortRef.current = null; setProgress(null) }
    }
    if (final) {
      const payload = final
      setMessages((m) => [...m, { kind: 'assistant', payload }])
      loadSessions()
    }
  }

  // Editing a past question discards its old answer (and everything since,
  // both locally and -- best-effort -- in chat_db via deleteMessagesFrom)
  // and resends the corrected text as a fresh turn, rather than leaving the
  // wrong original sitting in history next to its correction.
  async function editMessage(index: number, newText: string) {
    const msg = messages[index]
    if (msg.kind !== 'user') return
    if (sessionId != null && msg.id != null) {
      try { await api.deleteMessagesFrom(sessionId, msg.id) } catch { /* chat_db is best-effort; still proceed locally */ }
    }
    setMessages((m) => m.slice(0, index))
    await send(newText)
  }

  // Retry = resend the question an answer belongs to, through the same path as
  // editing it, so the old answer is replaced rather than left above the new one.
  function retryFor(answerIndex: number): (() => void) | undefined {
    if (busy || loadingSession) return undefined
    for (let j = answerIndex - 1; j >= 0; j--) {
      const m = messages[j]
      if (m.kind === 'user') return () => editMessage(j, m.text)
    }
    return undefined
  }

  function onKeyDown(e: KeyboardEvent<HTMLTextAreaElement>) {
    if (e.key === 'Enter' && !e.shiftKey && !e.nativeEvent.isComposing) {
      e.preventDefault()
      send()
    }
  }

  // Auto-grow the composer up to a limit.
  useLayoutEffect(() => {
    const el = inputRef.current
    if (!el) return
    el.style.height = 'auto'
    el.style.height = `${Math.min(el.scrollHeight, 160)}px`
  }, [input])

  const empty = messages.length === 0 && !busy && !loadingSession

  return (
    <div className="app" style={{ ['--sidebar-w' as string]: `${collapsed ? 0 : width}px` }}>
      <Topbar
        user={user}
        mode={mode}
        theme={theme}
        onToggleSidebar={toggleSidebar}
        onToggleTheme={toggleTheme}
        onToggleMode={toggleMode}
        onLogout={async () => { await api.logout().catch(() => {}); window.location.assign('/login') }}
      />
      <div className="app-body">
        <Sidebar
          sessions={sessions}
          error={sessionsError}
          activeId={sessionId}
          collapsed={collapsed}
          width={width}
          onWidth={changeWidth}
          onSelect={selectSession}
          onDelete={deleteSession}
          onNew={newChat}
          pendingIds={pendingSessions}
        />
        {!collapsed && <div className="sidebar-scrim" onClick={toggleSidebar} />}
        <main className="chat-shell">
          <div className="chat-log" ref={logRef} aria-live="polite">
            <div className="chat-column">
              {empty && <EmptyState onAsk={(q) => send(q)} />}
              {loadingSession && (
                <div className="loading-row"><span className="spinner" aria-hidden="true" /> Loading chat…</div>
              )}
              {messages.map((m, i) =>
                m.kind === 'user' ? (
                  <UserMessage key={i} text={m.text} editable={!busy && !loadingSession} onSave={(t) => editMessage(i, t)} />
                ) : m.kind === 'stopped' ? (
                  <div key={i} className="msg msg-stopped"><span className="muted small">Generation stopped.</span></div>
                ) : (
                  <AssistantMessage
                    key={i}
                    payload={m.payload}
                    isAdmin={isAdmin}
                    onOpenSource={openRef}
                    isOpenable={isOpenable}
                    onRetry={i === messages.length - 1 ? retryFor(i) : undefined}
                    onAsk={i === messages.length - 1 && !busy && !loadingSession ? (q) => send(q) : undefined}
                  />
                ),
              )}
              {progress && <LiveTrace events={progress} />}
            </div>
          </div>
          <div className="composer-wrap">
            <LiveDocChips docs={live.docs} onView={viewDoc} onAdm={setAdmDoc} onRemove={(d) => live.remove(d.doc_id)} />
            <div className="composer">
              <button
                type="button"
                className="attach-btn"
                aria-label="Attach a PDF"
                title="Attach a PDF to this chat"
                disabled={live.uploading}
                onClick={() => fileInputRef.current?.click()}
              >
                {live.uploading ? <span className="spinner small" aria-hidden="true" /> : <AttachIcon className="icon" />}
              </button>
              <input
                ref={fileInputRef}
                type="file"
                accept="application/pdf"
                hidden
                onChange={(e) => { pickFile(e.target.files); e.target.value = '' }}
              />
              <textarea
                ref={inputRef}
                rows={1}
                placeholder="Ask about audit findings, standards, or a specific report…"
                value={input}
                onChange={(e) => setInput(e.target.value)}
                onKeyDown={onKeyDown}
                autoFocus
              />
              <button
                type="button"
                className={`send-btn${busy ? ' stop-btn' : ''}`}
                aria-label={busy ? 'Stop generating' : 'Send'}
                disabled={!busy && !input.trim()}
                onClick={() => (busy ? stopGeneration() : send())}
              >
                {busy ? <StopIcon className="icon" /> : <SendIcon className="icon" />}
              </button>
            </div>
            <p className="composer-hint muted">
              {busy ? 'Generating… click Stop to cancel' : <><kbd>Enter</kbd> to send · <kbd>Shift</kbd> + <kbd>Enter</kbd> for a new line</>}
            </p>
          </div>
        </main>
      </div>
      {admDoc && (
        <AdmPanel
          key={admDoc.doc_id}
          docId={admDoc.doc_id}
          filename={admDoc.filename}
          sessionId={sessionId}
          isAdmin={isAdmin}
          onOpenRef={openRef}
          onClose={() => setAdmDoc(null)}
        />
      )}
      {viewing?.kind === 'corpus' && <DocViewer source={viewing.source} onClose={() => setViewing(null)} />}
      {viewing?.kind === 'live' && <LiveDocViewer docId={viewing.docId} title={viewing.title} page={viewing.page} onClose={() => setViewing(null)} />}
    </div>
  )
}
