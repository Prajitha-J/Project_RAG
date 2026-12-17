import { memo, useMemo } from 'react'
import ReactMarkdown, { type Components } from 'react-markdown'
import remarkGfm from 'remark-gfm'
import remarkBreaks from 'remark-breaks'
import remarkMath from 'remark-math'
import rehypeRaw from 'rehype-raw'
import rehypeSanitize, { defaultSchema } from 'rehype-sanitize'
import rehypeKatex from 'rehype-katex'
import type { Source } from '../api'
import { citedSources, MARKER_RE, MARKER_RUN_RE, sourceName } from './citations'

// The model's own Markdown legitimately includes raw HTML sometimes -- most
// commonly a <br> inside a table cell, the standard GFM workaround for a
// line break a pipe-table row can't otherwise contain (confirmed live: this
// showed up as literal, unrendered "<br>" text before rehypeRaw/
// rehypeSanitize were added here, since react-markdown drops raw HTML
// entirely by default rather than rendering or escaping it -- see the
// backend's ragcore_agents.detect_output_leak_llm for the other half of this
// fix, which still catches genuinely broken/malformed/leaked markup that
// isn't legitimate HTML like this). rehypeRaw parses that embedded HTML into
// real nodes; rehypeSanitize (the standard GitHub-derived default schema)
// runs right after it, before rehypeKatex, to strip anything actually
// dangerous (script/style/iframe tags, on* event-handler attributes,
// javascript: URLs) while still letting safe formatting tags like <br>
// through untouched. Sanitizing BEFORE rehypeKatex matters: rehypeKatex's
// own generated markup (KaTeX's <span class="katex">... tree, MathML,
// inline sizing styles) runs afterward and is never passed through the
// sanitizer, so its own trusted output can't be stripped by a schema that
// was only ever meant to police the model's raw HTML, not this library's.

const CITE_PREFIX = '#cite-'

/**
 * Prepare model output for markdown parsing:
 * - [N] citation markers that resolve to a source become links to #cite-N,
 *   rendered as superscript footnote numbers. Done before parsing because
 *   adjacent markers like [1][2] are otherwise read as a markdown reference
 *   link. Markers with no matching source are left as plain text.
 * - Single newlines are real line breaks (remark-breaks): the model's output
 *   relies on them, e.g. a bold label on one line and its text on the next.
 * - A $...$ span only counts as math when it contains \, ^ or _ (same rule
 *   as the previous UI), so dollar amounts like "$5 and $10" stay text.
 */
function prepare(answer: string, numberOf: Map<number, number>): string {
  let text = answer.replace(/\$([^$\n]+?)\$/g, (m, inner: string) =>
    /[\\^_]/.test(inner) ? m : `\\$${inner}\\$`,
  )
  // Runs like [1][2] become ¹,² -- without the comma two adjacent superscripts
  // read as "12". The space the model puts before a marker is dropped, so the
  // footnote number sits against its word the way it would in a report.
  text = text.replace(MARKER_RUN_RE, (run) => {
    const idxs = [...run.matchAll(MARKER_RE)].map((m) => Number(m[1]))
    if (!idxs.some((i) => numberOf.has(i))) return run
    return idxs
      .map((idx, k) => {
        const num = numberOf.get(idx)
        if (!num) return `[${idx}]`
        const sep = k < idxs.length - 1 && numberOf.has(idxs[k + 1]) ? ',' : ''
        return `[${num}${sep}](${CITE_PREFIX}${idx})`
      })
      .join('')
  })
  return text
}

interface Props {
  answer: string
  sources?: Source[]
  /** A footnote number was clicked: receives the source it points at. */
  onCite?: (source: Source) => void
}

function AnswerMarkdownInner({ answer, sources = [], onCite }: Props) {
  const byIndex = useMemo(() => new Map(sources.map((s) => [s.citation_index, s])), [sources])
  const numberOf = useMemo(
    () => new Map(citedSources(answer, sources).map((c) => [c.source.citation_index, c.n])),
    [answer, sources],
  )
  const text = useMemo(() => prepare(answer, numberOf), [answer, numberOf])

  const components = useMemo<Components>(
    () => ({
      a({ href, children }) {
        if (href?.startsWith(CITE_PREFIX)) {
          const s = byIndex.get(Number(href.slice(CITE_PREFIX.length)))
          return (
            <sup className="fn-ref">
              <button
                type="button"
                title={s ? `${sourceName(s)}${s.page ? `, page ${s.page}` : ''}` : undefined}
                onClick={s && onCite ? () => onCite(s) : undefined}
              >
                {children}
              </button>
            </sup>
          )
        }
        return (
          <a href={href} target="_blank" rel="noopener noreferrer">
            {children}
          </a>
        )
      },
      table({ children }) {
        return (
          <div className="msg-table-wrap">
            <table>{children}</table>
          </div>
        )
      },
    }),
    [byIndex, onCite],
  )

  return (
    <div className="markdown">
      <ReactMarkdown
        remarkPlugins={[remarkGfm, remarkBreaks, remarkMath]}
        rehypePlugins={[rehypeRaw, [rehypeSanitize, defaultSchema], rehypeKatex]}
        components={components}
      >
        {text}
      </ReactMarkdown>
    </div>
  )
}

export const AnswerMarkdown = memo(AnswerMarkdownInner)
