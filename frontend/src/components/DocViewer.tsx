import { useEffect } from 'react'
import type { Source } from '../api'
import { sourceName } from './citations'
import { CloseIcon } from './Icons'

/** Right-side drawer showing a corpus PDF at the cited page. */
export function DocViewer({ source, onClose }: { source: Source; onClose: () => void }) {
  useEffect(() => {
    const onKey = (e: KeyboardEvent) => { if (e.key === 'Escape') onClose() }
    window.addEventListener('keydown', onKey)
    return () => window.removeEventListener('keydown', onKey)
  }, [onClose])

  const src = `/api/document/${encodeURIComponent(source.doc_id)}${source.page ? `#page=${source.page}` : ''}`
  return (
    <>
      <div className="scrim" onClick={onClose} />
      <aside className="drawer doc-viewer" role="dialog" aria-label="Document viewer">
        <header className="drawer-head">
          <div className="drawer-title">
            <strong>{sourceName(source)}</strong>
            {source.page && <span className="muted"> · page {source.page}</span>}
          </div>
          <a className="muted small" href={src} target="_blank" rel="noopener noreferrer">Open in new tab</a>
          <button type="button" className="icon-btn" aria-label="Close" onClick={onClose}>
            <CloseIcon className="icon" />
          </button>
        </header>
        {/* key forces a fresh load when switching sources or pages */}
        <iframe key={src} className="doc-frame" src={src} title={sourceName(source)} />
      </aside>
    </>
  )
}
