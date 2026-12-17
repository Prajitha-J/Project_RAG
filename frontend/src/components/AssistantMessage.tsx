import { useEffect, useId, useMemo, useState } from 'react'
import type { ChatPayload, Source, StepUsage, TokenSummary } from '../api'
import { AnswerMarkdown } from './AnswerMarkdown'
import { citedSources, copyableAnswer, sourceName, type CitedSource } from './citations'
import { corpusInfo } from './corpus'
import { ArrowUpRightIcon, CheckIcon, CopyIcon, RetryIcon } from './Icons'

interface Props {
  payload: ChatPayload
  isAdmin: boolean
  onOpenSource: (s: Source) => void
  isOpenable: (s: Source) => boolean
  /** Resends the question this answers; only passed for the latest answer while idle. */
  onRetry?: () => void
  /** Sends a suggested follow-up question; only passed for the latest answer while idle. */
  onAsk?: (question: string) => void
}

// navigator.clipboard only exists on secure origins (https / localhost); the
// app is often opened over plain http on the LAN, so fall back to execCommand.
async function copyText(text: string): Promise<boolean> {
  try {
    if (navigator.clipboard && window.isSecureContext) {
      await navigator.clipboard.writeText(text)
      return true
    }
  } catch { /* fall through to the legacy path */ }
  const area = document.createElement('textarea')
  area.value = text
  area.setAttribute('readonly', '')
  area.style.position = 'fixed'
  area.style.opacity = '0'
  document.body.appendChild(area)
  area.select()
  let ok = false
  try { ok = document.execCommand('copy') } catch { ok = false }
  area.remove()
  return ok
}

function MessageActions({ text, onRetry }: { text?: string; onRetry?: () => void }) {
  const [copied, setCopied] = useState(false)
  useEffect(() => {
    if (!copied) return
    const t = setTimeout(() => setCopied(false), 1600)
    return () => clearTimeout(t)
  }, [copied])

  if (!text && !onRetry) return null
  return (
    <div className="msg-actions">
      {text && (
        <button type="button" className="msg-action" onClick={async () => setCopied(await copyText(text))}>
          {copied ? <CheckIcon className="icon small" /> : <CopyIcon className="icon small" />}
          {copied ? 'Copied' : 'Copy'}
        </button>
      )}
      {onRetry && (
        <button type="button" className="msg-action" onClick={onRetry}>
          <RetryIcon className="icon small" /> Retry
        </button>
      )}
    </div>
  )
}

/** Numbered list of the sources an answer cites, under the answer -- the footnotes of the "report". */
function References({ cited, idPrefix, flash, onOpen, isOpenable }: {
  cited: CitedSource[]
  idPrefix: string
  flash: number | null
  onOpen: (s: Source) => void
  isOpenable: (s: Source) => boolean
}) {
  return (
    <section className="references" aria-label="References">
      <h4 className="references-title">References</h4>
      <ol>
        {cited.map(({ n, source: s }) => {
          const corpus = corpusInfo(s.corpus)
          const meta = [corpus.key ? corpus.label : null, s.country, s.page ? `p. ${s.page}` : null].filter(Boolean)
          return (
            <li key={n} id={`${idPrefix}-${n}`} className={flash === n ? 'flash' : undefined}>
              <span className="ref-num">{n}</span>
              <span className="ref-body">
                <span className="ref-title">{sourceName(s)}</span>
                <span className="ref-meta">
                  <span className="corpus-dot" style={{ background: corpus.color }} aria-hidden="true" />
                  {meta.join(' · ')}
                </span>
              </span>
              {isOpenable(s) && (
                <button type="button" className="ref-open" onClick={() => onOpen(s)}>
                  Open <ArrowUpRightIcon className="icon small" />
                </button>
              )}
            </li>
          )
        })}
      </ol>
    </section>
  )
}

/** Suggested next questions under the latest answer: one click asks it. */
function FollowUps({ questions, onAsk }: { questions: string[]; onAsk: (q: string) => void }) {
  return (
    <section className="followups" aria-label="Suggested follow-up questions">
      <p className="eyebrow">Ask next</p>
      <ul>
        {questions.map((q) => (
          <li key={q}>
            <button type="button" className="followup" onClick={() => onAsk(q)}>
              <span>{q}</span>
              <ArrowUpRightIcon className="icon small" />
            </button>
          </li>
        ))}
      </ul>
    </section>
  )
}

export function AssistantMessage({ payload, isAdmin, onOpenSource, isOpenable, onRetry, onAsk }: Props) {
  const refId = useId()
  const [flash, setFlash] = useState<number | null>(null)
  const cited = useMemo(() => citedSources(payload.answer ?? '', payload.sources), [payload.answer, payload.sources])
  useEffect(() => {
    if (flash == null) return
    const t = setTimeout(() => setFlash(null), 1600)
    return () => clearTimeout(t)
  }, [flash])

  // A footnote number in the text points at its entry in the References list.
  function jumpToReference(s: Source) {
    const c = cited.find((x) => x.source.citation_index === s.citation_index)
    if (!c) return
    document.getElementById(`${refId}-${c.n}`)?.scrollIntoView({ block: 'nearest', behavior: 'smooth' })
    setFlash(c.n)
  }

  if (!payload.ok) {
    return (
      <div className="msg msg-assistant msg-error">
        <div className="bubble">Error: {payload.error || 'Unknown error'}</div>
        <MessageActions onRetry={onRetry} />
        {payload.traceback && (
          <details className="card detail-card">
            <summary>Traceback</summary>
            <pre>{payload.traceback}</pre>
          </details>
        )}
      </div>
    )
  }

  const tokens = payload.token_summary?.total_tokens
  const meta = [
    payload.elapsed_seconds != null ? `${payload.elapsed_seconds}s` : null,
    isAdmin && tokens != null ? `${tokens.toLocaleString()} tokens` : null,
    payload.retrieval_mode ? `mode: ${payload.retrieval_mode}` : null,
  ].filter(Boolean)

  return (
    <div className="msg msg-assistant">
      <div className="bubble">
        <AnswerMarkdown answer={payload.answer ?? ''} sources={payload.sources} onCite={jumpToReference} />
      </div>
      {cited.length > 0 && (
        <References cited={cited} idPrefix={refId} flash={flash} onOpen={onOpenSource} isOpenable={isOpenable} />
      )}
      <div className="msg-footer">
        <MessageActions text={payload.answer ? copyableAnswer(payload.answer, payload.sources) : undefined} onRetry={onRetry} />
        {meta.length > 0 && <div className="msg-meta">{meta.join(' · ')}</div>}
      </div>
      {onAsk && payload.followups && payload.followups.length > 0 && <FollowUps questions={payload.followups} onAsk={onAsk} />}
      {isAdmin && (
        <>
          <DecisionLog payload={payload} />
          {payload.guardrail !== 'needs_clarification' && payload.sources && payload.sources.length > 0 && (
            <SourcesPanel sources={payload.sources} onOpen={onOpenSource} isOpenable={isOpenable} />
          )}
          {payload.token_summary?.steps && <TokenPanel summary={payload.token_summary} />}
        </>
      )}
    </div>
  )
}

function Value({ value }: { value: unknown }) {
  if (value == null || value === '') return <span className="muted">—</span>
  if (Array.isArray(value)) {
    if (value.length === 0) return <span className="muted">—</span>
    return (
      <ol className="kv-list">
        {value.map((v, i) => (
          <li key={i}>{typeof v === 'object' ? JSON.stringify(v) : String(v)}</li>
        ))}
      </ol>
    )
  }
  if (typeof value === 'object') return <code>{JSON.stringify(value)}</code>
  return <>{String(value)}</>
}

function DecisionLog({ payload }: { payload: ChatPayload }) {
  const understanding = Object.entries(payload.understanding ?? {})
  const filters = Object.entries(payload.norm_filters ?? {}).filter(([, v]) => v != null && v !== '')
  return (
    <details className="card detail-card">
      <summary>Decision log</summary>
      <dl className="kv">
        {payload.query_type && (<><dt>Query type</dt><dd>{payload.query_type}</dd></>)}
        {payload.generated_queries && (<><dt>Generated queries</dt><dd><Value value={payload.generated_queries} /></dd></>)}
        {payload.completeness_revised && (<><dt>Completeness</dt><dd>Answer revised to cover missed documents</dd></>)}
        {payload.output_leak_revised && (<><dt>Output check</dt><dd>Answer revised to fill a placeholder gap or remove leaked markup</dd></>)}
        {payload.numbers_revised && (<><dt>Numbers check</dt><dd>Answer revised so its figures match its sources</dd></>)}
        {!!payload.numbers_unsupported?.length && (
          <><dt>Unverified figures</dt><dd>{payload.numbers_unsupported.map((p) => `${p.number}${p.cited.length ? ` [${p.cited.join(', ')}]` : ''}`).join(' · ')}</dd></>
        )}
        {understanding.map(([k, v]) => (
          <div key={k} className="kv-row"><dt>{k}</dt><dd><Value value={v} /></dd></div>
        ))}
        <dt>Normalized filters</dt>
        <dd>{filters.length ? <code>{JSON.stringify(Object.fromEntries(filters))}</code> : <span className="muted">No filters applied — searched the whole corpus.</span>}</dd>
        {payload.tool_calls && payload.tool_calls.length > 0 && (
          <>
            <dt>Tool calls</dt>
            <dd>
              <ul className="tool-calls">
                {payload.tool_calls.map((t, i) => (
                  <li key={i} className={t.success === false ? 'fail' : 'ok'}>
                    <span>{t.success === false ? '✗' : '✓'}</span> <strong>{t.tool}</strong>{' '}
                    <span className="muted">
                      {Object.entries(t.arguments ?? {}).map(([k, v]) => `${k}=${JSON.stringify(v)}`).join(' ')}
                    </span>
                  </li>
                ))}
              </ul>
            </dd>
          </>
        )}
        {payload.evidence_summary && (<><dt>Evidence</dt><dd><code>{JSON.stringify(payload.evidence_summary)}</code></dd></>)}
      </dl>
    </details>
  )
}

function SourcesPanel({ sources, onOpen, isOpenable }: { sources: Source[]; onOpen: (s: Source) => void; isOpenable: (s: Source) => boolean }) {
  return (
    <details className="card detail-card">
      <summary>Sources ({sources.length})</summary>
      <ul className="source-list">
        {sources.map((s) => {
          const openable = isOpenable(s)
          const content = s.content && s.content.length > 500 ? `${s.content.slice(0, 500)}…` : s.content
          return (
            <li key={`${s.doc_id}-${s.chunk_id}-${s.citation_index}`}>
              <div
                className={`source${openable ? ' openable' : ''}`}
                role={openable ? 'button' : undefined}
                tabIndex={openable ? 0 : undefined}
                onClick={openable ? () => onOpen(s) : undefined}
                onKeyDown={openable ? (e) => { if (e.key === 'Enter' || e.key === ' ') { e.preventDefault(); onOpen(s) } } : undefined}
              >
                <div className="source-head">
                  <span className="source-index">[{s.citation_index}]</span>
                  <span className="corpus-dot" style={{ background: corpusInfo(s.corpus).color }} title={corpusInfo(s.corpus).label} />
                  <span className="source-name">{sourceName(s)}</span>
                  {s.chunk_id && <span className="muted mono">§{s.chunk_id}</span>}
                  {s.score != null && <span className="muted mono">score {s.score.toFixed(3)}</span>}
                  {openable && <span className="muted" aria-label="opens document">⧉</span>}
                  <span className="badge">{s.diverted_to_full_text ? 'diverted → full text' : s.has_key_summary ? 'key-summary only' : 'excerpt'}</span>
                </div>
                {(s.country || s.title) && (
                  <div className="source-sub muted">{[s.country, s.title].filter(Boolean).join(' · ')}</div>
                )}
                {content && <p className="source-content">{content}</p>}
              </div>
            </li>
          )
        })}
      </ul>
    </details>
  )
}

// One row per pipeline stage. A stage's tokens are every call made while it ran (its own agent and the single-shot checks it
// runs), so the tokens and the seconds on a row describe the same work. The pipeline stage order is fixed.
const TOKEN_STAGES: [string, string][] = [
  ['understand', 'Understanding the question'],
  ['execute', 'Searching the library'],
  ['synthesize', 'Writing the answer'],
  ['verify', 'Checking the answer'],
  ['other', 'Other'],
]

function tokenRows(steps: Record<string, StepUsage>): [string, StepUsage][] {
  return TOKEN_STAGES.filter(([k]) => steps[k] && (steps[k].total_tokens > 0 || steps[k].elapsed_seconds > 0)).map(([k, label]) => [label, steps[k]])
}

function callsTitle(u: StepUsage): string {
  const share = u.share_pct != null ? `${u.share_pct}% of this answer's tokens` : ''
  const calls = (u.calls ?? []).filter(c => c.total_tokens > 0).map(c => `${c.label}: ${c.total_tokens.toLocaleString()}`).join('\n')
  return [share, `${u.prompt_tokens.toLocaleString()} in · ${u.completion_tokens.toLocaleString()} out`, calls].filter(Boolean).join('\n')
}

function TokenPanel({ summary }: { summary: TokenSummary }) {
  return (
    <details className="card detail-card">
      <summary>Token &amp; timing</summary>
      <div className="token-bars">
        {tokenRows(summary.steps ?? {}).map(([label, u]) => (
          <div key={label} className="token-row">
            <span className="token-step" title={callsTitle(u)}>{label}</span>
            <div className="token-bar" title={callsTitle(u)}>
              <div style={{ width: `${Math.min(100, u.share_pct ?? u.context_pct)}%` }} />
            </div>
            <span className="mono muted">
              {u.total_tokens.toLocaleString()} tok{u.elapsed_seconds > 0 && ` · ${u.elapsed_seconds.toFixed(1)}s`}
            </span>
          </div>
        ))}
      </div>
      <p className="mono muted token-total">
        Total {summary.total_tokens?.toLocaleString() ?? '—'} tokens
        {summary.total_elapsed_seconds != null && ` · ${summary.total_elapsed_seconds.toFixed(1)}s`}
        {summary.context_window && ` · window ${summary.context_window.toLocaleString()}`}
      </p>
    </details>
  )
}
