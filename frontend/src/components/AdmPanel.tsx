import { useCallback, useEffect, useState } from 'react'
import { admExport, api, AuthError, type Adm, type CorpusRef, type Requirement } from '../api'
import { CloseIcon } from './Icons'
import { AdmMatrix, ExecutiveSummary, InsightModal, RiskBadge, Traceability } from './AdmInsights'

export type OpenRef = (ref: CorpusRef) => void

interface Props {
  docId: string
  filename: string
  sessionId: number | null
  isAdmin: boolean
  onOpenRef: OpenRef
  onClose: () => void
}

/** "<document> · p.N" link that opens the cited page (uploaded or corpus document). */
export function RefLink({ target: r, liveDocId, liveName, onOpenRef }: { target: CorpusRef; liveDocId: string; liveName: string; onOpenRef: OpenRef }) {
  const isLive = String(r.doc_id) === String(liveDocId)
  const name = isLive ? liveName : r.doc_title || r.doc_id || 'source'
  return (
    <button type="button" className="ref-link" onClick={() => onOpenRef(r)} title={`Open ${name}${r.page ? ` at page ${r.page}` : ''}`}>
      {name}{r.page ? ` · p.${r.page}` : ''}
    </button>
  )
}

type Extra = { kind: 'diff' | 'interfaces'; items: { title: string; body?: string; page?: number }[] }
type Modal = 'summary' | 'trace' | 'matrix' | null

/** Drawer summarising a document's Audit Design Matrix, with exports and deeper views. */
export function AdmPanel({ docId, filename, sessionId, isAdmin, onOpenRef, onClose }: Props) {
  const [adm, setAdm] = useState<Adm | null>(null)
  const [requirements, setRequirements] = useState<Requirement[]>([])
  const [status, setStatus] = useState<'loading' | 'generating' | 'ready' | 'error'>('loading')
  const [error, setError] = useState('')
  const [extra, setExtra] = useState<Extra | null>(null)
  const [modal, setModal] = useState<Modal>(null)

  const generate = useCallback(async (area?: string) => {
    setStatus('generating')
    try {
      const res = await api.generateAdm(docId, sessionId, area)
      setAdm(res)
      if (res.requirements) setRequirements(res.requirements)
      setStatus('ready')
    } catch (e) {
      if (e instanceof AuthError) return
      setError(e instanceof Error ? e.message : String(e))
      setStatus('error')
    }
  }, [docId, sessionId])

  const load = useCallback(async () => {
    setStatus('loading')
    try {
      const [a, r] = await Promise.all([api.adm(docId), api.requirements(docId)])
      setRequirements(r.requirements)
      if (!a.rows.length) return generate()
      setAdm(a)
      setStatus('ready')
    } catch (e) {
      if (e instanceof AuthError) return
      setError(e instanceof Error ? e.message : String(e))
      setStatus('error')
    }
  }, [docId, generate])

  useEffect(() => { load() }, [load])

  useEffect(() => {
    if (modal) return
    // A page viewer opened from this drawer sits on top; Esc closes that first.
    const onKey = (e: KeyboardEvent) => { if (e.key === 'Escape' && !document.querySelector('.doc-viewer')) onClose() }
    window.addEventListener('keydown', onKey)
    return () => window.removeEventListener('keydown', onKey)
  }, [onClose, modal])

  async function showDiff() {
    const { diffs } = await api.requirementDiff(docId)
    setExtra({ kind: 'diff', items: diffs.map((d) => ({ title: `${d.change_type}: ${d.requirement_id}`, body: d.current_text || d.previous_text })) })
  }
  async function showInterfaces() {
    const { findings } = await api.interfaces(docId)
    setExtra({
      kind: 'interfaces',
      items: findings.map((f) => ({ title: f.interface_name, body: [f.data_flow, f.trust_boundary && `Boundary: ${f.trust_boundary}`].filter(Boolean).join(' · '), page: f.source_page })),
    })
  }

  const link = (r: CorpusRef, key: string | number) => <RefLink key={key} target={r} liveDocId={docId} liveName={filename} onOpenRef={onOpenRef} />
  const coverage = adm?.coverage ?? { total: 0, covered: 0, uncovered: 0 }
  const pct = coverage.total ? Math.round((coverage.covered / coverage.total) * 100) : 0
  const R = 18
  const C = 2 * Math.PI * R

  return (
    <>
      <div className="scrim" onClick={onClose} />
      <aside className="drawer adm-panel" role="dialog" aria-label="Audit Design Matrix">
        <header className="drawer-head">
          <div className="drawer-title">
            <div className="kicker">Audit Design Matrix</div>
            <strong title={filename}>{filename}</strong>
          </div>
          <button type="button" className="icon-btn" aria-label="Close" onClick={onClose}><CloseIcon className="icon" /></button>
        </header>

        <div className="drawer-body">
          {(status === 'loading' || status === 'generating') && (
            <div className="loading-row">
              <span className="spinner" aria-hidden="true" />
              {status === 'loading' ? 'Loading the matrix…' : 'Generating the matrix. This can take a few minutes…'}
            </div>
          )}
          {status === 'error' && (
            <div className="notice">
              <p>{error || 'Could not load the matrix.'}</p>
              <button type="button" className="btn" onClick={load}>Try again</button>
            </div>
          )}

          {status === 'ready' && adm && (
            <>
              <div className="adm-toolbar">
                <button type="button" className="btn-primary" onClick={() => setModal('summary')}>Executive summary</button>
                <button type="button" className="btn" onClick={() => setModal('matrix')}>Full matrix</button>
                <button type="button" className="btn" onClick={() => setModal('trace')}>Traceability</button>
                <a className="btn" href={admExport(docId, 'xlsx')}>Excel</a>
                <a className="btn" href={admExport(docId, 'docx')}>Word</a>
              </div>

              <div className="coverage">
                <svg viewBox="0 0 44 44" className="coverage-ring" aria-hidden="true">
                  <circle cx="22" cy="22" r={R} className="ring-track" />
                  <circle cx="22" cy="22" r={R} className="ring-fill" style={{ strokeDasharray: C, strokeDashoffset: C * (1 - pct / 100) }} />
                </svg>
                <div>
                  <div className="kicker">Requirement coverage</div>
                  <strong>{pct}% · {coverage.covered} of {coverage.total} requirements have a test</strong>
                  <div className="muted small">{adm.rows.length} audit areas · {adm.rows.reduce((n, r) => n + (r.test_cases?.length ?? 0), 0)} test cases</div>
                </div>
              </div>

              <div className="adm-toolbar subtle">
                <button type="button" className="btn small" onClick={showDiff}>Changes from previous version</button>
                <button type="button" className="btn small" onClick={showInterfaces}>Interfaces from diagrams</button>
              </div>

              {extra && (
                <section className="adm-section">
                  <div className="section-head">
                    <h3>{extra.kind === 'diff' ? 'Requirement changes' : 'Interfaces found in diagrams'}</h3>
                    <button type="button" className="icon-btn" aria-label="Hide" onClick={() => setExtra(null)}><CloseIcon className="icon small" /></button>
                  </div>
                  {extra.items.length === 0 && (
                    <p className="muted small">{extra.kind === 'diff' ? 'No earlier version of this document was uploaded, so there is nothing to compare.' : 'No interfaces were found in the diagrams.'}</p>
                  )}
                  {extra.items.map((it, i) => (
                    <div key={i} className="adm-item">
                      <strong>{it.title}</strong>
                      {it.body && <p>{it.body}</p>}
                      {it.page != null && link({ doc_id: docId, page: it.page }, 'p')}
                    </div>
                  ))}
                </section>
              )}

              {adm.gaps.length > 0 && (
                <section className="adm-section">
                  <h3>Gaps and silences ({adm.gaps.length})</h3>
                  {adm.gaps.map((g, i) => (
                    <div key={i} className="adm-item gap">
                      <strong>{g.subject}</strong> <span className="badge">{g.gap_type}</span>
                      {g.expectation && <p>{g.expectation}</p>}
                      <div className="ref-row">{(g.corpus_refs ?? []).map((r, j) => link(r, j))}</div>
                    </div>
                  ))}
                </section>
              )}

              <section className="adm-section">
                <h3>Audit areas ({adm.rows.length})</h3>
                {adm.rows.map((row) => (
                  <details key={row.id} className="adm-area">
                    <summary>
                      <span className="adm-area-name">{row.area}</span>
                      <RiskBadge score={row.risk_score} />
                      <span className="muted small">{row.test_cases?.length ?? 0} tests</span>
                    </summary>
                    <div className="adm-area-body">
                      {row.objective && <p><span className="kicker">Objective</span><br />{row.objective}</p>}
                      {row.question && <p><span className="kicker">Audit question</span><br />{row.question}</p>}
                      {(row.criteria_refs ?? []).length > 0 && <div className="ref-row">{row.criteria_refs!.map((r, j) => link(r, j))}</div>}
                      {isAdmin && (
                        <button type="button" className="btn small" onClick={() => generate(row.area)}>Regenerate this area</button>
                      )}
                    </div>
                  </details>
                ))}
              </section>

              {requirements.length > 0 && (
                <section className="adm-section">
                  <h3>Requirements in the document ({requirements.length})</h3>
                  <details className="adm-area">
                    <summary><span className="adm-area-name">Show all requirements</span></summary>
                    <div className="adm-area-body">
                      {requirements.map((q) => (
                        <div key={q.id} className="adm-item">
                          <strong className="mono">{q.requirement_id}</strong>{q.module && <span className="muted small"> · {q.module}</span>}
                          <p>{q.text}</p>
                          {q.source_page != null && link({ doc_id: docId, page: q.source_page }, 'p')}
                        </div>
                      ))}
                    </div>
                  </details>
                </section>
              )}

              {isAdmin && (
                <div className="adm-toolbar subtle">
                  <button type="button" className="btn" onClick={() => { if (confirm('Regenerate the whole matrix? This replaces the current version and can take a few minutes.')) generate() }}>Regenerate full matrix</button>
                </div>
              )}
            </>
          )}
        </div>
      </aside>

      {modal && adm && (
        <InsightModal
          title={modal === 'summary' ? 'Executive summary' : modal === 'trace' ? 'Traceability: requirement → test → standard' : 'Audit Design Matrix'}
          onClose={() => setModal(null)}
        >
          {modal === 'summary' && <ExecutiveSummary docId={docId} />}
          {modal === 'trace' && <Traceability docId={docId} renderRef={link} />}
          {modal === 'matrix' && <AdmMatrix docId={docId} adm={adm} isAdmin={isAdmin} renderRef={link} onChanged={load} onRegenerateArea={(a) => { setModal(null); generate(a) }} />}
        </InsightModal>
      )}
    </>
  )
}
