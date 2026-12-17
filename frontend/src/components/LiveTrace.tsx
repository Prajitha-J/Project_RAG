import type { ProgressEvent } from '../api'

// What the user sees on the status line: plain words for what is happening, chosen from the stage and the
// kind of tool running, never a raw tool name.
function humanStatus(stage: string | undefined, tool: string | undefined, fallback: string | undefined): string {
  if (stage === 'synthesize') return 'Writing the answer…'
  if (stage === 'understand') return 'Understanding your question…'
  if (tool) {
    if (/^search_/.test(tool)) return 'Searching the documents…'
    if (/^(get_|list_)/.test(tool)) return 'Reading the documents…'
    if (/^calculate_/.test(tool)) return 'Working out the numbers…'
    if (/^(intersect_|plan_)/.test(tool)) return 'Putting the pieces together…'
  }
  return fallback ? `${fallback}…` : 'Finding sources…'
}

type ToolCall = { tool: string; args?: unknown; done: boolean; ok?: boolean; durationMs?: number }

export function LiveTrace({ events }: { events: ProgressEvent[] }) {
  const stages = events.filter((e): e is Extract<ProgressEvent, { type: 'stage' }> => e.type === 'stage')
  const errors = events.filter((e): e is Extract<ProgressEvent, { type: 'error' }> => e.type === 'error')
  const current = stages.at(-1)
  const failed = errors.length > 0

  // Real tool calls, grouped by the pipeline stage they ran in (each event
  // already carries its own stage -- see ragcore_callbacks.py's _emit).
  const toolsByStage = new Map<string, ToolCall[]>()
  for (const e of events) {
    if (e.type === 'tool_start') {
      const list = toolsByStage.get(e.stage) ?? []
      list.push({ tool: e.tool, args: e.args, done: false })
      toolsByStage.set(e.stage, list)
    } else if (e.type === 'tool_end') {
      const t = toolsByStage.get(e.stage)?.find((x) => x.tool === e.tool && !x.done)
      if (t) { t.done = true; t.ok = e.ok; t.durationMs = e.duration_ms }
    }
  }
  const running = [...toolsByStage.values()].flat().find((t) => !t.done)

  return (
    <div className="msg msg-assistant">
      <div className={`live-trace${failed ? ' failed' : ''}`}>
        <div className="trace-status">
          {failed
            ? <span className="trace-orb failed" aria-hidden="true" />
            : <span className="trace-dots" aria-hidden="true"><i /><i /><i /></span>}
          <span className="trace-status-text">{failed ? 'Something went wrong' : humanStatus(current?.stage, running?.tool, current?.label)}</span>
        </div>
        {!failed && (
          <div className="trace-skeleton" aria-hidden="true">
            <span style={{ width: '92%' }} /><span style={{ width: '84%' }} /><span style={{ width: '58%' }} />
          </div>
        )}
        {errors.map((e, i) => (
          <p key={i} className="trace-error">{e.message}</p>
        ))}
      </div>
    </div>
  )
}
