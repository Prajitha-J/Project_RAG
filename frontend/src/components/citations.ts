import type { Source } from '../api'

// Citation markers the synthesizer writes into answers: [N], where N is a
// source's citation_index. "(?!\()" skips real markdown links like [1](url).
export const MARKER_RE = /\[(\d{1,3})\](?!\()/g
// A run of adjacent markers plus any spaces before it ("text [1][2]").
export const MARKER_RUN_RE = /[ \t]*(?:\[\d{1,3}\](?!\())+/g

export function sourceName(s: Source): string {
  return s.doc_title || s.title || s.doc_id
}

export interface CitedSource {
  /** Footnote number shown to the reader: 1..N in order of first appearance. */
  n: number
  source: Source
}

/**
 * The sources an answer actually cites, numbered like report footnotes in the
 * order they first appear. The pipeline's own citation_index can skip (3, 7,
 * 12...) because it numbers every retrieved chunk, cited or not.
 */
export function citedSources(answer: string, sources: Source[] = []): CitedSource[] {
  const byIndex = new Map(sources.map((s) => [s.citation_index, s]))
  const out: CitedSource[] = []
  const seen = new Set<number>()
  for (const m of answer.matchAll(MARKER_RE)) {
    const idx = Number(m[1])
    const s = byIndex.get(idx)
    if (!s || seen.has(idx)) continue
    seen.add(idx)
    out.push({ n: out.length + 1, source: s })
  }
  return out
}

/** "Title, p.N" -- the short reference line used in the list and the clipboard. */
export function referenceLine(s: Source): string {
  return `${sourceName(s)}${s.page ? `, p.${s.page}` : ''}`
}

/** The answer as plain text for the clipboard: footnote numbers in the text, then the numbered reference list. */
export function copyableAnswer(answer: string, sources: Source[] = []): string {
  const cited = citedSources(answer, sources)
  if (cited.length === 0) return answer
  const numberOf = new Map(cited.map((c) => [c.source.citation_index, c.n]))
  const body = answer.replace(MARKER_RE, (m, n: string) => {
    const num = numberOf.get(Number(n))
    return num ? `[${num}]` : m
  })
  return `${body}\n\nReferences\n${cited.map((c) => `[${c.n}] ${referenceLine(c.source)}`).join('\n')}`
}
