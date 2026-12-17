import { useEffect, useState } from 'react'
import { api, livePageImage, type LivePageText } from '../api'
import { AnswerMarkdown } from './AnswerMarkdown'
import { ChevronIcon, CloseIcon } from './Icons'

interface Props {
  docId: string
  title: string
  page: number
  onClose: () => void
}

/** Right-side drawer for an uploaded document: page image or extracted text, page by page. */
export function LiveDocViewer({ docId, title, page: initialPage, onClose }: Props) {
  const [page, setPage] = useState(Math.max(1, initialPage || 1))
  const [pageCount, setPageCount] = useState<number | null>(null)
  const [view, setView] = useState<'image' | 'text'>('image')
  const [text, setText] = useState<LivePageText | null>(null)
  const [textError, setTextError] = useState(false)

  useEffect(() => { setPage(Math.max(1, initialPage || 1)) }, [docId, initialPage])

  useEffect(() => {
    api.liveStatus(docId).then((s) => setPageCount(s.page_count ?? null)).catch(() => setPageCount(null))
  }, [docId])

  useEffect(() => {
    if (view !== 'text') return
    let cancelled = false
    setText(null)
    setTextError(false)
    api.livePageText(docId, page)
      .then((t) => { if (!cancelled) setText(t) })
      .catch(() => { if (!cancelled) setTextError(true) })
    return () => { cancelled = true }
  }, [docId, page, view])

  const canPrev = page > 1
  const canNext = pageCount == null || page < pageCount

  useEffect(() => {
    const onKey = (e: KeyboardEvent) => {
      if (e.key === 'Escape') onClose()
      if ((e.target as HTMLElement)?.closest('input, textarea')) return
      if (e.key === 'ArrowLeft' && canPrev) setPage((p) => p - 1)
      if (e.key === 'ArrowRight' && canNext) setPage((p) => p + 1)
    }
    window.addEventListener('keydown', onKey)
    return () => window.removeEventListener('keydown', onKey)
  }, [onClose, canPrev, canNext])

  const imageUrl = livePageImage(docId, page)
  return (
    <>
      <div className="scrim" onClick={onClose} />
      <aside className="drawer doc-viewer" role="dialog" aria-label="Uploaded document viewer">
        <header className="drawer-head">
          <div className="drawer-title"><strong>{title}</strong></div>
          <div className="segmented" role="tablist" aria-label="View">
            <button type="button" role="tab" aria-selected={view === 'image'} className={view === 'image' ? 'on' : ''} onClick={() => setView('image')}>Page</button>
            <button type="button" role="tab" aria-selected={view === 'text'} className={view === 'text' ? 'on' : ''} onClick={() => setView('text')}>Text</button>
          </div>
          <a className="muted small" href={imageUrl} target="_blank" rel="noopener noreferrer">Open in new tab</a>
          <button type="button" className="icon-btn" aria-label="Close" onClick={onClose}>
            <CloseIcon className="icon" />
          </button>
        </header>

        <div className="live-doc-body">
          {view === 'image' ? (
            <div className="live-doc-image-wrap">
              <img key={imageUrl} src={imageUrl} alt={`${title}, page ${page}`} className="live-doc-image" />
            </div>
          ) : (
            <div className="live-doc-text">
              {textError && <p className="muted">Could not load this page's text.</p>}
              {!textError && !text && <div className="loading-row"><span className="spinner" aria-hidden="true" /> Loading…</div>}
              {text && (
                <>
                  {text.ocr_confidence != null && text.ocr_confidence < 0.8 && (
                    <p className="notice small">Scan quality is low on this page (OCR confidence {Math.round(text.ocr_confidence * 100)}%). Check the page image.</p>
                  )}
                  <pre className="page-text">{text.text || '(no text extracted for this page)'}</pre>
                  {text.assets.length > 0 && (
                    <section className="page-assets">
                      <h3>Tables and figures on this page</h3>
                      {text.assets.map((a) => (
                        <div key={a.asset_id} className="card page-asset">
                          <div className="muted small">{a.asset_type}{a.caption ? ` · ${a.caption}` : ''}</div>
                          {a.table_markdown ? (
                            <AnswerMarkdown answer={a.table_markdown} />
                          ) : (
                            <p>{a.narration || (a.narration_status === 'failed' ? 'Description unavailable.' : 'Description pending.')}</p>
                          )}
                        </div>
                      ))}
                    </section>
                  )}
                </>
              )}
            </div>
          )}
        </div>

        <footer className="pager">
          <button type="button" className="icon-btn" aria-label="Previous page" disabled={!canPrev} onClick={() => setPage((p) => p - 1)}>
            <ChevronIcon className="icon flip" />
          </button>
          <span className="mono small">Page {page}{pageCount ? ` of ${pageCount}` : ''}</span>
          <button type="button" className="icon-btn" aria-label="Next page" disabled={!canNext} onClick={() => setPage((p) => p + 1)}>
            <ChevronIcon className="icon" />
          </button>
        </footer>
      </aside>
    </>
  )
}
