import { useCallback, useEffect, useRef, useState } from 'react'
import { api, AuthError, type LiveDoc, type LiveStatus } from '../api'

export const STATUS_LABEL: Record<LiveStatus, string> = {
  queued: 'Queued',
  rendering: 'Rendering pages',
  converting: 'Reading content',
  describing: 'Describing figures',
  embedding: 'Indexing',
  ready: 'Ready',
  failed: 'Failed',
}

const isPending = (d: LiveDoc) => d.status !== 'ready' && d.status !== 'failed'
const POLL_MS = 3000

/**
 * Documents uploaded into the current chat. A live document belongs to the
 * session it was uploaded into, so the list is reloaded whenever the session
 * changes and polled while any document is still ingesting.
 */
export function useLiveDocs(sessionId: number | null) {
  const [docs, setDocs] = useState<LiveDoc[]>([])
  const [uploading, setUploading] = useState(false)
  const sessionRef = useRef(sessionId)
  sessionRef.current = sessionId

  useEffect(() => {
    if (sessionId == null) { setDocs([]); return }
    let cancelled = false
    api.liveDocuments(sessionId)
      .then(({ documents }) => { if (!cancelled) setDocs(documents) })
      .catch(() => { if (!cancelled) setDocs([]) })
    return () => { cancelled = true }
  }, [sessionId])

  const pending = docs.some(isPending)
  useEffect(() => {
    if (!pending) return
    const timer = window.setInterval(async () => {
      const current = docs.filter(isPending)
      const updates = await Promise.all(
        current.map((d) => api.liveStatus(d.doc_id).then((s) => s).catch(() => null)),
      )
      setDocs((prev) =>
        prev.map((d) => {
          const u = updates.find((x) => x?.doc_id === d.doc_id)
          return u ? { ...d, status: u.status, status_detail: u.status_detail, page_count: u.page_count } : d
        }),
      )
    }, POLL_MS)
    return () => window.clearInterval(timer)
  }, [pending, docs])

  /** Upload a PDF. Returns the session the server attached it to. */
  const upload = useCallback(async (file: File): Promise<number | null> => {
    setUploading(true)
    try {
      const res = await api.uploadLive(file, sessionRef.current)
      setDocs((prev) => [
        ...prev.filter((d) => d.doc_id !== res.doc_id),
        { doc_id: res.doc_id, filename: file.name, status: res.status, page_count: null, session_id: res.session_id },
      ])
      return res.session_id
    } catch (e) {
      if (!(e instanceof AuthError)) alert(e instanceof Error ? e.message : String(e))
      return null
    } finally {
      setUploading(false)
    }
  }, [])

  const remove = useCallback(async (docId: string) => {
    try {
      await api.liveDelete(docId)
    } catch (e) {
      if (!(e instanceof AuthError)) alert(`Could not remove document: ${e instanceof Error ? e.message : e}`)
      return
    }
    setDocs((prev) => prev.filter((d) => d.doc_id !== docId))
  }, [])

  return { docs, uploading, upload, remove }
}
