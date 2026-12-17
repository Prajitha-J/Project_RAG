import type { LiveDoc } from '../api'
import { STATUS_LABEL } from '../hooks/useLiveDocs'
import { CloseIcon } from './Icons'

interface Props {
  docs: LiveDoc[]
  onView: (doc: LiveDoc) => void
  onAdm: (doc: LiveDoc) => void
  onRemove: (doc: LiveDoc) => void
}

/** The chat's attached documents, shown above the composer: status while ingesting, then view / ADM / remove. */
export function LiveDocChips({ docs, onView, onAdm, onRemove }: Props) {
  if (docs.length === 0) return null
  return (
    <div className="doc-chips" aria-label="Documents in this chat">
      {docs.map((d) => {
        const ready = d.status === 'ready'
        const failed = d.status === 'failed'
        const label = STATUS_LABEL[d.status] ?? d.status
        return (
          <span key={d.doc_id} className={`doc-chip status-${d.status}`} title={failed && d.status_detail ? `${d.filename}: ${d.status_detail}` : undefined}>
            <span className="status-dot" aria-hidden="true" />
            <button type="button" className="doc-chip-name" disabled={!ready} onClick={() => onView(d)} title={ready ? `View ${d.filename}` : `${d.filename}: ${label}`}>
              {d.filename}
            </button>
            {!ready && <span className="muted small">{label}</span>}
            {ready && <button type="button" className="doc-chip-action" onClick={() => onAdm(d)}>ADM</button>}
            <button
              type="button"
              className="doc-chip-remove"
              aria-label={`Remove ${d.filename}`}
              title="Remove from this chat"
              onClick={() => { if (confirm(`Remove "${d.filename}" from this chat?`)) onRemove(d) }}
            >
              <CloseIcon className="icon small" />
            </button>
          </span>
        )
      })}
    </div>
  )
}
