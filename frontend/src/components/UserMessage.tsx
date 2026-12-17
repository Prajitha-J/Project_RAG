import { useLayoutEffect, useRef, useState, type KeyboardEvent } from 'react'
import { EditIcon } from './Icons'

interface Props {
  text: string
  /** Hidden while a generation is in flight -- edit first, then Stop and correct it. */
  editable: boolean
  onSave: (text: string) => void
}

/** A user's own turn: plain text, or (Edit clicked) an inline textarea that resends on Save. */
export function UserMessage({ text, editable, onSave }: Props) {
  const [editing, setEditing] = useState(false)
  const [draft, setDraft] = useState(text)
  const areaRef = useRef<HTMLTextAreaElement>(null)

  function start() {
    setDraft(text)
    setEditing(true)
  }
  function save() {
    const next = draft.trim()
    if (!next || next === text) { setEditing(false); return }
    setEditing(false)
    onSave(next)
  }
  function onKeyDown(e: KeyboardEvent<HTMLTextAreaElement>) {
    if (e.key === 'Enter' && !e.shiftKey && !e.nativeEvent.isComposing) { e.preventDefault(); save() }
    if (e.key === 'Escape') { e.preventDefault(); setEditing(false) }
  }

  useLayoutEffect(() => {
    if (!editing) return
    const el = areaRef.current
    if (!el) return
    el.focus()
    el.setSelectionRange(el.value.length, el.value.length)
    el.style.height = 'auto'
    el.style.height = `${el.scrollHeight}px`
  }, [editing])

  if (editing) {
    return (
      <div className="msg msg-user msg-editing">
        <div className="bubble edit-bubble">
          <textarea
            ref={areaRef}
            value={draft}
            rows={1}
            onChange={(e) => { setDraft(e.target.value); e.target.style.height = 'auto'; e.target.style.height = `${e.target.scrollHeight}px` }}
            onKeyDown={onKeyDown}
          />
          <div className="edit-actions">
            <button type="button" className="btn small" onClick={() => setEditing(false)}>Cancel</button>
            <button type="button" className="btn-primary small" disabled={!draft.trim()} onClick={save}>Save &amp; resend</button>
          </div>
        </div>
      </div>
    )
  }

  return (
    <div className="msg msg-user">
      <div className="user-row">
        {editable && (
          <button type="button" className="icon-btn edit-trigger" aria-label="Edit this message" title="Edit and resend" onClick={start}>
            <EditIcon className="icon small" />
          </button>
        )}
        <div className="bubble">{text}</div>
      </div>
    </div>
  )
}
