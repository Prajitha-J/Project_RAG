// Typed client for the RAGCORE webapp backend (webapp/server.py). Auth is an
// httponly session cookie, so every request just sends credentials.

export type Role = 'admin' | 'user'
export interface User { id?: number; username: string; role: Role }

export interface Source {
  citation_index: number
  doc_id: string
  chunk_id?: string
  title?: string
  doc_title?: string
  country?: string
  score?: number
  has_key_summary?: boolean
  diverted_to_full_text?: boolean
  content?: string
  page?: number | null
  has_source_pdf?: boolean
  /** Corpus the hit came from (ragcore / standards / envaudit / ragcore_manuals / a working-group key); absent on older saved chats. */
  corpus?: string | null
  /** Printed citation built server-side ("Title (Country, Year), p.N"); absent on older tables. */
  citation?: string | null
}

export type CorpusStats = Record<string, { documents?: number | null; countries?: number | null }>

export interface StepUsage {
  prompt_tokens: number
  completion_tokens: number
  total_tokens: number
  elapsed_seconds: number
  context_pct: number
  share_pct?: number                                  // this stage's share of the answer's tokens
  calls?: { label: string; total_tokens: number }[]   // the calls behind the stage's tokens
}

export interface TokenSummary {
  context_window?: number
  steps?: Record<string, StepUsage>
  total_prompt_tokens?: number
  total_completion_tokens?: number
  total_tokens?: number
  total_elapsed_seconds?: number
}

export interface ToolCall { tool: string; success?: boolean; arguments?: Record<string, unknown> }

export interface ChatPayload {
  ok: boolean
  error?: string
  traceback?: string
  answer?: string
  guardrail?: string | null
  completeness_revised?: boolean
  output_leak_revised?: boolean
  voice_revised?: boolean
  /** Figures the sources didn't state were corrected by the numbers check (ragcore_pipeline numbers gate). */
  numbers_revised?: boolean
  /** Figures still not stated by their sources after that check: shown in the admin decision log. */
  numbers_unsupported?: { number: string; sentence: string; cited: number[] }[]
  /** Suggested next questions, shown as clickable chips under the latest answer. */
  followups?: string[]
  query_type?: string
  understanding?: Record<string, unknown>
  generated_queries?: string[]
  norm_filters?: Record<string, unknown>
  tool_calls?: ToolCall[]
  sources?: Source[]
  evidence_summary?: Record<string, unknown>
  retrieval_mode?: string
  token_summary?: TokenSummary
  elapsed_seconds?: number
  session_id?: number | null
  /** id of the user message this answer replied to (see api_delete_messages_from) -- lets an edited question truncate exactly its own turn. */
  user_message_id?: number | null
}

export type ProgressEvent =
  | { type: 'stage'; stage: string; label: string }
  | { type: 'tool_start'; stage: string; tool: string; args?: unknown }
  | { type: 'tool_end'; stage: string; tool: string; ok: boolean; duration_ms?: number }
  | { type: 'error'; stage?: string; message: string; context?: string }

export interface SessionEventData { session_id: number | null; user_message_id?: number | null }

export interface SessionSummary {
  id: number
  title: string | null
  created_at: string
  updated_at: string
  message_count: number
}

/** Admin view of an account (auth.list_users). */
export interface AdminUser { id: number; username: string; role: Role; created_at: string }

/** Admin view of a session: any user's, with its owner (chat_db.list_all_sessions_with_owner). */
export interface AdminSession extends SessionSummary { user_id: number | null; owner: string | null }

export interface StoredMessage {
  id: number
  role: 'user' | 'assistant'
  content: string
  meta: ChatPayload | null
  created_at: string
}

// ── Live (uploaded) documents — see webapp/live_routes.py ──────────────────

export type LiveStatus = 'queued' | 'rendering' | 'converting' | 'describing' | 'embedding' | 'ready' | 'failed'

export interface LiveDoc {
  doc_id: string
  filename: string
  status: LiveStatus
  status_detail?: string | null
  page_count?: number | null
  session_id?: number | null
}

export interface LiveAsset {
  asset_id: number
  asset_type: string
  caption?: string | null
  narration?: string | null
  narration_status?: string | null
  table_markdown?: string | null
}

export interface LivePageText { ok: true; page: number; text: string | null; ocr_confidence?: number | null; assets: LiveAsset[] }

export interface Requirement { id: number; requirement_id: string; text: string; module?: string | null; source_page?: number | null }

export interface CorpusRef { doc_id: string; doc_title?: string | null; page?: number | null; chunk_id?: string | number }
export interface Quote { page?: number | null; quote: string }

export interface TestCase {
  id: number
  test_id: string
  objective?: string | null
  requirement_ids?: string[]
  precondition?: string | null
  test_data?: string | null
  steps?: string[]
  expected_result?: string | null
  evidence_to_collect?: string | null
  technique?: string | null
  criteria_refs?: CorpusRef[]
  evidence?: Quote[]
}

export interface AdmRow {
  id: number
  area: string
  objective?: string | null
  question?: string | null
  criteria?: string | null
  criteria_refs?: CorpusRef[]
  info_required?: string | null
  limitations?: string | null
  risk_score?: number | null
  risk_rationale?: string | null
  frs_evidence?: Quote[]
  test_cases?: TestCase[]
}

export interface AdmGap { gap_type: string; subject: string; expectation?: string | null; corpus_refs?: CorpusRef[] }

export interface Adm {
  ok: true
  rows: AdmRow[]
  gaps: AdmGap[]
  coverage?: { total: number; covered: number; uncovered: number }
  requirements?: Requirement[]
}

export interface AdmSummary {
  ok: true
  generated_at: string
  document: { filename: string; pages?: number | null; system?: string | null; version?: string | null; type?: string | null; summary?: string | null }
  headline: {
    audit_areas: number
    requirements_total: number
    requirements_covered: number
    coverage_pct: number | null
    tests_total: number
    tests_source_backed: number
    source_backed_pct: number | null
    silent_domains: number
  }
  priorities: { area: string; band: string; priority: number; drivers: string[] }[]
  silent_domains: { domain: string; expectation?: string | null; citations: { title: string }[] }[]
  uncovered_requirements: { total: number; examples: { id: string; page?: number | null; text: string }[] }
  data_quality: { pages?: number | null; tables: number; figures: number; figures_described: number; flagged_pages: Record<string, unknown> }
  caveats: string[]
}

export interface TraceData {
  ok: true
  requirements: { id: string; text: string; page?: number | null; module?: string | null; covered: boolean }[]
  tests: { id: string; area: string; objective?: string | null; grounding: string; evidence: Quote[] }[]
  standards: { id: string; title: string; doc_id: string; page?: number | null }[]
  edges: { from: string; to: string; kind: 'req-test' | 'test-standard' }[]
}

export class AuthError extends Error {}

async function request<T>(url: string, init: RequestInit = {}): Promise<T> {
  const res = await fetch(url, {
    credentials: 'same-origin',
    ...init,
    headers: init.body ? { 'Content-Type': 'application/json', ...init.headers } : init.headers,
  })
  if (res.status === 401) {
    window.location.assign('/login')
    throw new AuthError('Not authenticated')
  }
  const data = await res.json().catch(() => ({}))
  if (!res.ok || data?.ok === false) {
    throw new Error(data?.error || `Server returned ${res.status}`)
  }
  return data as T
}

const post = (body: unknown): RequestInit => ({ method: 'POST', body: JSON.stringify(body) })

export const api = {
  // Auth pages call these directly (no redirect-on-401 wanted there).
  async login(username: string, password: string) {
    const res = await fetch('/api/login', { method: 'POST', credentials: 'same-origin', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify({ username, password }) })
    const data = await res.json().catch(() => ({}))
    if (!res.ok || !data.ok) throw new Error(data.error || 'Login failed')
    return data as { ok: true; user: User }
  },
  async signup(username: string, password: string) {
    const res = await fetch('/api/signup', { method: 'POST', credentials: 'same-origin', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify({ username, password }) })
    const data = await res.json().catch(() => ({}))
    if (!res.ok || !data.ok) throw new Error(data.error || 'Sign-up failed')
    return data as { ok: true; user: User }
  },
  logout: () => fetch('/api/logout', { method: 'POST', credentials: 'same-origin' }),
  me: () => request<{ ok: true; user: User }>('/api/me'),
  health: () => request<{ ok: true; retrieval_mode: string; llm_model: string }>('/api/health'),
  corpusStats: () => request<{ ok: true; corpora: CorpusStats }>('/api/corpus-stats'),
  setMode: (mode: string) => request<{ ok: true; mode: string }>('/api/mode', post({ mode })),
  sessions: () => request<{ ok: true; sessions: SessionSummary[] }>('/api/sessions'),
  session: (id: number) => request<{ ok: true; messages: StoredMessage[] }>(`/api/sessions/${id}`),
  deleteSession: (id: number) => request<{ ok: true }>(`/api/sessions/${id}`, { method: 'DELETE' }),
  /** Deletes a message and everything after it in the session -- see api_delete_messages_from. Used to discard an edited turn's old answer before resending. */
  deleteMessagesFrom: (sessionId: number, messageId: number) =>
    request<{ ok: boolean }>(`/api/sessions/${sessionId}/messages/${messageId}`, { method: 'DELETE' }),

  // Admin only (the server enforces the role on /api/admin/*). A transcript is read through api.session, which
  // already allows an admin any session.
  adminUsers: () => request<{ ok: true; users: AdminUser[] }>('/api/admin/users'),
  adminCreateUser: (username: string, password: string, role: Role) =>
    request<{ ok: true; user: AdminUser }>('/api/admin/users', post({ username, password, role })),
  adminSetRole: (userId: number, role: Role) =>
    request<{ ok: true }>(`/api/admin/users/${userId}`, { method: 'PATCH', body: JSON.stringify({ role }) }),
  adminDeleteUser: (userId: number) => request<{ ok: true }>(`/api/admin/users/${userId}`, { method: 'DELETE' }),
  adminSessions: () => request<{ ok: true; sessions: AdminSession[] }>('/api/admin/sessions'),

  liveDocuments: (sessionId: number) =>
    request<{ ok: true; documents: LiveDoc[] }>(`/api/live/documents?session_id=${sessionId}`),
  liveStatus: (docId: string) => request<{ ok: true } & LiveDoc>(`${live(docId)}/status`),
  livePageText: (docId: string, page: number) => request<LivePageText>(`${live(docId)}/page/${page}/text`),
  liveDelete: (docId: string) => request<{ ok: true }>(live(docId), { method: 'DELETE' }),
  requirements: (docId: string) => request<{ ok: true; requirements: Requirement[] }>(`${live(docId)}/requirements`),
  adm: (docId: string) => request<Adm>(`${live(docId)}/adm`),
  generateAdm: (docId: string, sessionId: number | null, area?: string) =>
    request<Adm>(`${live(docId)}/adm/generate`, post({ session_id: sessionId, ...(area ? { area } : {}) })),
  admSummary: (docId: string) => request<AdmSummary>(`${live(docId)}/summary`),
  admTrace: (docId: string) => request<TraceData>(`${live(docId)}/trace`),
  requirementDiff: (docId: string) =>
    request<{ ok: true; diffs: { change_type: string; requirement_id: string; current_text?: string; previous_text?: string }[] }>(`${live(docId)}/requirement-diff`),
  interfaces: (docId: string) =>
    request<{ ok: true; findings: { interface_name: string; data_flow?: string; trust_boundary?: string; source_page?: number }[] }>(`${live(docId)}/interfaces`),
  updateAdmRow: (docId: string, rowId: number, fields: Partial<AdmRow>) =>
    request<{ ok: true }>(`${live(docId)}/adm/rows/${rowId}`, { method: 'PATCH', body: JSON.stringify(fields) }),
  updateTestCase: (docId: string, testId: number, fields: Partial<TestCase>) =>
    request<{ ok: true }>(`${live(docId)}/adm/test-cases/${testId}`, { method: 'PATCH', body: JSON.stringify(fields) }),

  /** Multipart upload; the server creates a session when none is given. */
  async uploadLive(file: File, sessionId: number | null) {
    const form = new FormData()
    form.append('file', file)
    if (sessionId != null) form.append('session_id', String(sessionId))
    const res = await fetch('/api/live/upload', { method: 'POST', credentials: 'same-origin', body: form })
    if (res.status === 401) { window.location.assign('/login'); throw new AuthError('Not authenticated') }
    const data = await res.json().catch(() => ({}))
    if (!res.ok || !data.ok) throw new Error(data.error || `Upload failed (${res.status})`)
    return data as { ok: true; doc_id: string; status: LiveStatus; session_id: number; reused?: boolean }
  },
}

const live = (docId: string) => `/api/live/${encodeURIComponent(docId)}`
export const livePageImage = (docId: string, page: number) => `${live(docId)}/page/${page}.webp`
export const admExport = (docId: string, fmt: 'xlsx' | 'docx') => `${live(docId)}/adm.${fmt}`

/**
 * POST /api/chat/stream and yield its Server-Sent Events. EventSource can't
 * send a POST body, so this parses the stream by hand: events are separated
 * by a blank line, each with optional `event:` and one or more `data:` lines.
 */
export async function* streamChat(
  message: string,
  sessionId: number | null,
  signal?: AbortSignal,
): AsyncGenerator<{ event: string; data: unknown }> {
  const res = await fetch('/api/chat/stream', {
    method: 'POST',
    credentials: 'same-origin',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ message, session_id: sessionId }),
    signal,
  })
  if (res.status === 401) {
    window.location.assign('/login')
    throw new AuthError('Not authenticated')
  }
  if (!res.ok || !res.body) throw new Error(`Server returned ${res.status}`)

  const reader = res.body.getReader()
  const decoder = new TextDecoder()
  let buf = ''
  for (;;) {
    const { value, done } = await reader.read()
    if (done) break
    buf += decoder.decode(value, { stream: true })
    let idx: number
    while ((idx = buf.indexOf('\n\n')) !== -1) {
      const block = buf.slice(0, idx)
      buf = buf.slice(idx + 2)
      let event = 'message'
      const dataLines: string[] = []
      for (const line of block.split('\n')) {
        if (line.startsWith('event:')) event = line.slice(6).trim()
        else if (line.startsWith('data:')) dataLines.push(line.slice(5).trim())
      }
      if (dataLines.length) yield { event, data: JSON.parse(dataLines.join('\n')) }
    }
  }
}
