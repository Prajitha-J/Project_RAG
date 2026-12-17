import { useEffect, useMemo, useState, type ReactNode } from 'react'
import { api, AuthError, type Adm, type AdmRow, type AdmSummary, type CorpusRef, type Quote, type TestCase, type TraceData } from '../api'
import { CloseIcon } from './Icons'

type RenderRef = (r: CorpusRef, key: string | number) => ReactNode

/** Full-screen overlay for the wide ADM views. */
export function InsightModal({ title, onClose, children }: { title: string; onClose: () => void; children: ReactNode }) {
  useEffect(() => {
    const onKey = (e: KeyboardEvent) => { if (e.key === 'Escape') { e.stopPropagation(); onClose() } }
    window.addEventListener('keydown', onKey)
    return () => window.removeEventListener('keydown', onKey)
  }, [onClose])
  return (
    <div className="insight-modal" role="dialog" aria-label={title}>
      <header className="insight-bar">
        <h2>{title}</h2>
        <div className="insight-actions">
          <button type="button" className="btn" onClick={() => window.print()}>Print / save as PDF</button>
          <button type="button" className="icon-btn" aria-label="Close" onClick={onClose}><CloseIcon className="icon" /></button>
        </div>
      </header>
      <div className="insight-body">{children}</div>
    </div>
  )
}

function useLoad<T>(load: () => Promise<T>, deps: unknown[]) {
  const [data, setData] = useState<T | null>(null)
  const [error, setError] = useState('')
  useEffect(() => {
    let cancelled = false
    setData(null); setError('')
    load().then((d) => { if (!cancelled) setData(d) }).catch((e) => {
      if (!cancelled && !(e instanceof AuthError)) setError(e instanceof Error ? e.message : String(e))
    })
    return () => { cancelled = true }
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, deps)
  return { data, error }
}

const Loading = () => <div className="loading-row"><span className="spinner" aria-hidden="true" /> Loading…</div>

function Kpi({ label, value, sub }: { label: string; value: string; sub?: string }) {
  return (
    <div className="card kpi">
      <div className="kicker">{label}</div>
      <div className="kpi-value">{value}</div>
      {sub && <div className="muted small">{sub}</div>}
    </div>
  )
}

export function ExecutiveSummary({ docId }: { docId: string }) {
  const { data: s, error } = useLoad<AdmSummary>(() => api.admSummary(docId), [docId])
  if (error) return <p className="notice">{error}</p>
  if (!s) return <Loading />
  const d = s.document, h = s.headline
  const flagged = Object.keys(s.data_quality.flagged_pages || {})
  return (
    <div className="insight-content">
      <section>
        <h3>{d.system || d.filename}{d.version ? ` v${d.version}` : ''}</h3>
        <p className="muted small">{[d.type || 'Document', d.filename, d.pages ? `${d.pages} pages` : null, `generated ${new Date(s.generated_at).toLocaleString()}`].filter(Boolean).join(' · ')}</p>
        {d.summary && <p>{d.summary}</p>}
      </section>

      <div className="kpis">
        <Kpi label="Audit areas" value={String(h.audit_areas)} />
        <Kpi label="Requirements with a test" value={h.coverage_pct == null ? 'n/a' : `${h.coverage_pct}%`} sub={`${h.requirements_covered} of ${h.requirements_total}`} />
        <Kpi label="Tests quoting the document" value={h.source_backed_pct == null ? 'n/a' : `${h.source_backed_pct}%`} sub={`${h.tests_source_backed} of ${h.tests_total}`} />
        <Kpi label="Control areas the document doesn't cover" value={String(h.silent_domains)} />
      </div>

      <section>
        <h3>Where to focus first</h3>
        <p className="muted small">Ranked by evidence: silences, untested requirements, tests without a quote from the document, and missing standards citations.</p>
        {s.priorities.map((p) => (
          <div key={p.area} className="priority">
            <div className="priority-top"><strong>{p.area}</strong><span className={`band band-${p.band}`}>{p.band} · {p.priority}</span></div>
            <div className="bar-track"><div className={`bar-fill band-${p.band}`} style={{ width: `${Math.max(p.priority, 2)}%` }} /></div>
            <ul className="drivers">{p.drivers.map((t, i) => <li key={i}>{t}</li>)}</ul>
          </div>
        ))}
      </section>

      {s.silent_domains.length > 0 && (
        <section>
          <h3>What the document doesn't say</h3>
          {s.silent_domains.map((x) => (
            <div key={x.domain} className="card insight-card">
              <strong>{x.domain}</strong>
              {x.expectation && <p>{x.expectation}</p>}
              {x.citations.length > 0 && <p className="muted small">Standards on this topic: {x.citations.map((c) => c.title).join('; ')}</p>}
            </div>
          ))}
        </section>
      )}

      {s.uncovered_requirements.total > 0 && (
        <section>
          <h3>Requirements with no test ({s.uncovered_requirements.total})</h3>
          {s.uncovered_requirements.examples.map((r) => (
            <p key={r.id} className="req-line"><strong className="mono">{r.id}</strong>{r.page ? ` (p.${r.page})` : ''} — {r.text}</p>
          ))}
          {s.uncovered_requirements.total > s.uncovered_requirements.examples.length && (
            <p className="muted small">…and {s.uncovered_requirements.total - s.uncovered_requirements.examples.length} more. See the traceability view.</p>
          )}
        </section>
      )}

      <section>
        <h3>Data quality</h3>
        <p>
          {s.data_quality.pages || '?'} pages read · {s.data_quality.tables} tables captured · {s.data_quality.figures_described} of {s.data_quality.figures} figures described
          {flagged.length > 0 && ` · ${flagged.length} pages flagged for scan quality (${flagged.slice(0, 8).join(', ')}${flagged.length > 8 ? '…' : ''})`}
        </p>
      </section>

      <section className="caveats">
        <h3>How to read this</h3>
        <ul>{s.caveats.map((c, i) => <li key={i}>{c}</li>)}</ul>
      </section>
    </div>
  )
}

export function Traceability({ docId, renderRef }: { docId: string; renderRef: RenderRef }) {
  const { data: t, error } = useLoad<TraceData>(() => api.admTrace(docId), [docId])
  const [hover, setHover] = useState<string | null>(null)
  const [picked, setPicked] = useState<{ kind: 'req' | 'test' | 'std'; id: string } | null>(null)

  const layout = useMemo(() => {
    if (!t) return null
    // Order each column by the first test it links to, so lines mostly run straight across.
    const testIdx = new Map(t.tests.map((x, i) => [x.id, i]))
    const firstFor = (kind: 'req-test' | 'test-standard', side: 'from' | 'to') => {
      const m = new Map<string, number>()
      for (const e of t.edges.filter((x) => x.kind === kind)) {
        const i = testIdx.get(side === 'from' ? e.to : e.from) ?? 999
        const k = side === 'from' ? e.from : e.to
        if (!m.has(k) || i < m.get(k)!) m.set(k, i)
      }
      return m
    }
    const reqFirst = firstFor('req-test', 'from')
    const stdFirst = firstFor('test-standard', 'to')
    const reqs = [...t.requirements].sort((a, b) => (reqFirst.get(a.id) ?? 999) - (reqFirst.get(b.id) ?? 999))
    const stds = [...t.standards].sort((a, b) => (stdFirst.get(a.id) ?? 999) - (stdFirst.get(b.id) ?? 999))
    const adj = new Map<string, Set<string>>()
    for (const e of t.edges) {
      if (!adj.has(e.from)) adj.set(e.from, new Set())
      if (!adj.has(e.to)) adj.set(e.to, new Set())
      adj.get(e.from)!.add(e.to); adj.get(e.to)!.add(e.from)
    }
    return { reqs, stds, adj }
  }, [t])

  if (error) return <p className="notice">{error}</p>
  if (!t || !layout) return <Loading />

  const ROW = 26, PAD = 32, NW = 300, W = 1110
  const X = { req: 8, test: 404, std: 800 }
  const H = Math.max(layout.reqs.length, t.tests.length, layout.stds.length) * ROW + PAD * 2
  const pos = new Map<string, { x: number; y: number }>()
  const place = (ids: string[], x: number) => ids.forEach((id, i) => pos.set(id, { x, y: PAD + i * ROW }))
  place(layout.reqs.map((r) => r.id), X.req)
  place(t.tests.map((x) => x.id), X.test)
  place(layout.stds.map((s) => s.id), X.std)
  const lit = hover ? new Set([hover, ...(layout.adj.get(hover) ?? [])]) : null
  const clip = (s: string, n: number) => (s.length > n ? `${s.slice(0, n - 1)}…` : s)

  const node = (id: string, kind: 'req' | 'test' | 'std', label: string, bad: boolean) => {
    const p = pos.get(id)!
    return (
      <g
        key={`${kind}-${id}`}
        className={`trace-node${lit?.has(id) ? ' on' : ''}${lit && !lit.has(id) ? ' dim' : ''}`}
        onMouseEnter={() => setHover(id)}
        onMouseLeave={() => setHover(null)}
        onClick={() => setPicked({ kind, id })}
        role="button"
        tabIndex={0}
        onKeyDown={(e) => { if (e.key === 'Enter') setPicked({ kind, id }) }}
      >
        <rect x={p.x} y={p.y} width={NW} height={ROW - 6} rx={5} className={`trace-box${bad ? ' bad' : ''}${bad && kind === 'test' ? ' dashed' : ''}`} />
        <text x={p.x + 8} y={p.y + 14} className="trace-label">{clip(label, 44)}</text>
        <title>{label}</title>
      </g>
    )
  }

  const detail = (() => {
    if (!picked) return <p className="muted small">Hover a box to see its links; click it for details.</p>
    if (picked.kind === 'req') {
      const r = t.requirements.find((x) => x.id === picked.id)!
      return (<><strong>{r.id}{r.module ? ` · ${r.module}` : ''}</strong><p>{r.text}</p><p className="muted small">{r.covered ? 'Covered by at least one test.' : 'No test covers this requirement.'}</p>{r.page != null && renderRef({ doc_id: docId, page: r.page }, 'p')}</>)
    }
    if (picked.kind === 'test') {
      const x = t.tests.find((y) => y.id === picked.id)!
      return (<><strong>{x.id} · {x.area}</strong><p>{x.objective}</p><Grounding ok={x.grounding === 'source-backed'} /><Quotes quotes={x.evidence} /></>)
    }
    const s = t.standards.find((y) => y.id === picked.id)!
    return (<><strong>{s.title}</strong><div>{renderRef({ doc_id: s.doc_id, doc_title: s.title, page: s.page }, 's')}</div></>)
  })()

  return (
    <div className="insight-content">
      <p className="muted small">Red boxes are requirements with no test, or tests with no quote from the document (dashed). Lines show verified links only.</p>
      <div className="trace-wrap">
        <svg viewBox={`0 0 ${W} ${H}`} className="trace-svg" role="img" aria-label="Traceability graph">
          {[['Requirements', X.req], ['Test cases', X.test], ['Standards cited', X.std]].map(([l, x]) => (
            <text key={l as string} x={x as number} y={18} className="trace-col">{l}</text>
          ))}
          {t.edges.map((e, i) => {
            const a = pos.get(e.from), b = pos.get(e.to)
            if (!a || !b) return null
            const y1 = a.y + (ROW - 6) / 2, y2 = b.y + (ROW - 6) / 2, x1 = a.x + NW, x2 = b.x, mid = (x1 + x2) / 2
            const on = hover != null && (e.from === hover || e.to === hover)
            return <path key={i} d={`M${x1},${y1} C${mid},${y1} ${mid},${y2} ${x2},${y2}`} className={`trace-edge${on ? ' on' : ''}`} />
          })}
          {layout.reqs.map((r) => node(r.id, 'req', `${r.id}  ${r.text}`, !r.covered))}
          {t.tests.map((x) => node(x.id, 'test', `${x.id}  ${x.objective ?? ''}`, x.grounding !== 'source-backed'))}
          {layout.stds.map((s) => node(s.id, 'std', s.title, false))}
        </svg>
      </div>
      <div className="card insight-card trace-detail">{detail}</div>
    </div>
  )
}

function Grounding({ ok }: { ok: boolean }) {
  return (
    <span className={`grounding ${ok ? 'ok' : 'inferred'}`} title={ok ? 'Backed by a quote from the uploaded document' : 'No matching quote in the uploaded document'}>
      {ok ? 'Quoted' : 'Model-inferred'}
    </span>
  )
}
function Quotes({ quotes }: { quotes?: Quote[] }) {
  if (!quotes?.length) return null
  return <>{quotes.map((q, i) => <blockquote key={i} className="quote">p.{q.page ?? '?'} — “{q.quote}”</blockquote>)}</>
}

/** Editable text cell for admins: click Edit, change, Save. */
function EditableText({ value, canEdit, onSave }: { value?: string | null; canEdit: boolean; onSave: (v: string) => Promise<void> }) {
  const [editing, setEditing] = useState(false)
  const [draft, setDraft] = useState(value ?? '')
  const [saving, setSaving] = useState(false)
  if (!editing) {
    return (
      <div className="editable">
        <span>{value || <span className="muted">—</span>}</span>
        {canEdit && <button type="button" className="link-btn small" onClick={() => { setDraft(value ?? ''); setEditing(true) }}>Edit</button>}
      </div>
    )
  }
  return (
    <div className="editable editing">
      <textarea value={draft} onChange={(e) => setDraft(e.target.value)} rows={4} autoFocus />
      <div className="edit-actions">
        <button type="button" className="btn-primary small" disabled={saving} onClick={async () => { setSaving(true); try { await onSave(draft); setEditing(false) } catch (e) { alert(e instanceof Error ? e.message : String(e)) } finally { setSaving(false) } }}>Save</button>
        <button type="button" className="btn small" disabled={saving} onClick={() => setEditing(false)}>Cancel</button>
      </div>
    </div>
  )
}

interface MatrixProps {
  docId: string
  adm: Adm
  isAdmin: boolean
  renderRef: RenderRef
  onChanged: () => void
  onRegenerateArea: (area: string) => void
}

/** The ADM matrix and test cases as full-width tables, mirroring the Excel/Word export. */
export function AdmMatrix({ docId, adm, isAdmin, renderRef, onChanged, onRegenerateArea }: MatrixProps) {
  const [tab, setTab] = useState<'matrix' | 'tests'>('matrix')
  const [rows, setRows] = useState<AdmRow[]>(adm.rows)
  useEffect(() => setRows(adm.rows), [adm])
  const tests = rows.flatMap((r) => (r.test_cases ?? []).map((tc) => ({ ...tc, _area: r.area, _rowId: r.id })))

  async function saveRow(row: AdmRow, fields: Partial<AdmRow>) {
    await api.updateAdmRow(docId, row.id, fields)
    setRows((rs) => rs.map((r) => (r.id === row.id ? { ...r, ...fields } : r)))
    onChanged()
  }
  async function saveTest(rowId: number, tc: TestCase, fields: Partial<TestCase>) {
    await api.updateTestCase(docId, tc.id, fields)
    setRows((rs) => rs.map((r) => (r.id !== rowId ? r : { ...r, test_cases: (r.test_cases ?? []).map((t) => (t.id === tc.id ? { ...t, ...fields } : t)) })))
    onChanged()
  }

  if (!rows.length) return <p className="muted">No matrix rows generated yet.</p>
  return (
    <div className="insight-content wide">
      <div className="segmented" role="tablist">
        <button type="button" role="tab" aria-selected={tab === 'matrix'} className={tab === 'matrix' ? 'on' : ''} onClick={() => setTab('matrix')}>Matrix ({rows.length} areas)</button>
        <button type="button" role="tab" aria-selected={tab === 'tests'} className={tab === 'tests' ? 'on' : ''} onClick={() => setTab('tests')}>Test cases ({tests.length})</button>
      </div>

      {tab === 'matrix' ? (
        <div className="table-wrap">
          <table className="adm-table">
            <thead><tr><th>Area</th><th>Objective</th><th>Audit question</th><th>Criteria</th><th>Risk</th><th>Limitations</th><th>Sources</th><th>Details</th>{isAdmin && <th />}</tr></thead>
            <tbody>
              {rows.map((row) => (
                <tr key={row.id}>
                  <td className="nowrap-ish"><strong>{row.area}</strong></td>
                  <td><EditableText value={row.objective} canEdit={isAdmin} onSave={(v) => saveRow(row, { objective: v })} /></td>
                  <td><EditableText value={row.question} canEdit={isAdmin} onSave={(v) => saveRow(row, { question: v })} /></td>
                  <td><EditableText value={row.criteria} canEdit={isAdmin} onSave={(v) => saveRow(row, { criteria: v })} /></td>
                  <td><RiskBadge score={row.risk_score} /></td>
                  <td>{row.limitations}</td>
                  <td><div className="ref-col">{(row.criteria_refs ?? []).map((r, j) => renderRef(r, j))}</div></td>
                  <td>
                    {(row.info_required || row.risk_rationale || row.frs_evidence?.length) ? (
                      <details>
                        <summary>More</summary>
                        {row.info_required && <><div className="kicker">Information required</div><p>{row.info_required}</p></>}
                        {row.risk_rationale && <><div className="kicker">Risk rationale</div><p>{row.risk_rationale}</p></>}
                        {!!row.frs_evidence?.length && <><div className="kicker">Quoted from the document</div><Quotes quotes={row.frs_evidence} /></>}
                      </details>
                    ) : null}
                  </td>
                  {isAdmin && <td><button type="button" className="btn small" onClick={() => onRegenerateArea(row.area)}>Regenerate</button></td>}
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      ) : (
        <div className="table-wrap">
          <table className="adm-table">
            <thead><tr><th>Test</th><th>Area</th><th>Objective</th><th>Requirements</th><th>Technique</th><th>Expected result</th><th>Grounding</th><th>Sources</th><th>Details</th></tr></thead>
            <tbody>
              {tests.map((tc) => (
                <tr key={tc.id}>
                  <td className="mono">{tc.test_id}</td>
                  <td>{tc._area}</td>
                  <td>{tc.objective}</td>
                  <td className="mono small">{tc.requirement_ids?.join(', ') || <span className="muted">none</span>}</td>
                  <td>{tc.technique || <span className="muted">unspecified</span>}</td>
                  <td><EditableText value={tc.expected_result} canEdit={isAdmin} onSave={(v) => saveTest(tc._rowId, tc, { expected_result: v })} /></td>
                  <td><Grounding ok={!!tc.evidence?.length} /></td>
                  <td><div className="ref-col">{(tc.criteria_refs ?? []).map((r, j) => renderRef(r, j))}</div></td>
                  <td>
                    {(tc.precondition || tc.test_data || tc.steps?.length || tc.evidence_to_collect || tc.evidence?.length) ? (
                      <details>
                        <summary>More</summary>
                        {tc.precondition && <><div className="kicker">Precondition</div><p>{tc.precondition}</p></>}
                        {tc.test_data && <><div className="kicker">Test data</div><p>{tc.test_data}</p></>}
                        {!!tc.steps?.length && <><div className="kicker">Steps</div><ol>{tc.steps.map((s, i) => <li key={i}>{s}</li>)}</ol></>}
                        {tc.evidence_to_collect && <><div className="kicker">Evidence to collect</div><p>{tc.evidence_to_collect}</p></>}
                        {!!tc.evidence?.length && <><div className="kicker">Quoted from the document</div><Quotes quotes={tc.evidence} /></>}
                      </details>
                    ) : null}
                  </td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      )}
    </div>
  )
}

export function RiskBadge({ score }: { score?: number | null }) {
  if (score == null) return null
  const level = score >= 6 ? 'high' : score >= 3 ? 'medium' : 'low'
  return <span className={`risk risk-${level}`} title={`Risk score ${score}`}>{level} risk</span>
}
