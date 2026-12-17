import { useEffect, useState, type ComponentType } from 'react'
import { api, type CorpusStats } from '../api'
import { corpusInfo, MAIN_CORPORA } from './corpus'
import { ArrowUpRightIcon, BookIcon, BrandMark, LeafIcon, ReportIcon, ScaleIcon } from './Icons'

type IconC = ComponentType<{ className?: string }>

const ICONS: Record<string, IconC> = { ragcore: ReportIcon, standards: ScaleIcon, envaudit: LeafIcon, ragcore_manuals: BookIcon }

// One starter per corpus, so a first-time user sees the range of what can be asked.
const STARTERS: { corpus: string; question: string }[] = [
  { corpus: 'ragcore', question: 'What common problems do SAIs find when auditing large government IT projects?' },
  { corpus: 'standards', question: 'What does ISSAI 300 say about setting performance audit objectives?' },
  { corpus: 'envaudit', question: 'How have SAIs audited government action on climate change adaptation?' },
  { corpus: 'ragcore_manuals', question: "What does CAG's IS Audit Manual say about reviewing access controls?" },
]

interface Props {
  onAsk: (question: string) => void
}

/** First screen of a new chat, laid out like a report's cover: title, the collection in figures, suggested questions. */
export function EmptyState({ onAsk }: Props) {
  const [stats, setStats] = useState<CorpusStats | null>(null)
  useEffect(() => {
    let live = true
    api.corpusStats().then((r) => { if (live) setStats(r.corpora) }).catch(() => {})
    return () => { live = false }
  }, [])

  return (
    <div className="empty-state">
      <BrandMark className="brand-mark-lg" />
      <p className="eyebrow">Audit knowledge base</p>
      <h2 className="empty-title">What would you like to know?</h2>
      <p className="empty-sub">Ask about audit findings, auditing standards or methodology. Every answer cites the document and page it comes from.</p>

      <dl className="figures" aria-label="What can be searched">
        {MAIN_CORPORA.map((key) => {
          const c = corpusInfo(key)
          const s = stats?.[key]
          return (
            <div key={key} className="figure">
              <dt className="figure-label">
                <span className="corpus-dot" style={{ background: c.color }} aria-hidden="true" />
                <span title={c.label}>{c.short}</span>
              </dt>
              <dd className="figure-value">{s?.documents != null ? s.documents.toLocaleString() : '—'}</dd>
              <dd className="figure-sub">{s?.countries ? `${s.countries} countries` : 'documents'}</dd>
            </div>
          )
        })}
      </dl>

      <section className="starters" aria-label="Suggested questions">
        <p className="eyebrow">Start with a question</p>
        <ul>
          {STARTERS.map(({ corpus, question }) => {
            const Icon = ICONS[corpus]
            return (
              <li key={corpus}>
                <button type="button" className="starter" onClick={() => onAsk(question)}>
                  <Icon className="icon small starter-icon" />
                  <span className="starter-q">{question}</span>
                  <span className="starter-corpus">{corpusInfo(corpus).label}</span>
                  <ArrowUpRightIcon className="icon small starter-go" />
                </button>
              </li>
            )
          })}
        </ul>
      </section>
    </div>
  )
}
