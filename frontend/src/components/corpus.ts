// One place that names and colours each corpus. Colours are CSS variables
// (index.css, per theme) so dark mode can lighten them without touching this.

export interface CorpusInfo {
  key: string
  label: string
  /** Compact label for tight spaces (home-screen figures). */
  short: string
  /** CSS colour value, e.g. var(--c-wgita). */
  color: string
}

const KNOWN: Record<string, Omit<CorpusInfo, 'key'>> = {
  wgita: { label: 'SAI audit reports', short: 'Audit reports', color: 'var(--c-wgita)' },
  intosai: { label: 'INTOSAI standards', short: 'INTOSAI standards', color: 'var(--c-intosai)' },
  wgea: { label: 'WGEA environmental audits', short: 'WGEA audits', color: 'var(--c-wgea)' },
  wgita_manuals: { label: 'CAG audit manuals', short: 'CAG manuals', color: 'var(--c-manuals)' },
}

/** The four corpora shown on the home screen, in display order. */
export const MAIN_CORPORA = Object.keys(KNOWN)

export function corpusInfo(key?: string | null): CorpusInfo {
  if (!key) return { key: '', label: 'Source', short: 'Source', color: 'var(--c-neutral)' }
  const known = KNOWN[key]
  if (known) return { key, ...known }
  // Remaining keys are INTOSAI working groups (ksc, wgbd, wgpd, ...).
  const label = `${key.toUpperCase()} working group`
  return { key, label, short: key.toUpperCase(), color: 'var(--c-group)' }
}
