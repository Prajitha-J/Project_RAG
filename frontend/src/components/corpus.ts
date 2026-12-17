// One place that names and colours each corpus. Colours are CSS variables
// (index.css, per theme) so dark mode can lighten them without touching this.

export interface CorpusInfo {
  key: string
  label: string
  /** Compact label for tight spaces (home-screen figures). */
  short: string
  /** CSS colour value, e.g. var(--c-ragcore). */
  color: string
}

const KNOWN: Record<string, Omit<CorpusInfo, 'key'>> = {
  ragcore: { label: 'SAI audit reports', short: 'Audit reports', color: 'var(--c-ragcore)' },
  standards: { label: 'STANDARDS standards', short: 'STANDARDS standards', color: 'var(--c-standards)' },
  envaudit: { label: 'ENVAUDIT environmental audits', short: 'ENVAUDIT audits', color: 'var(--c-envaudit)' },
  ragcore_manuals: { label: 'CAG audit manuals', short: 'CAG manuals', color: 'var(--c-manuals)' },
}

/** The four corpora shown on the home screen, in display order. */
export const MAIN_CORPORA = Object.keys(KNOWN)

export function corpusInfo(key?: string | null): CorpusInfo {
  if (!key) return { key: '', label: 'Source', short: 'Source', color: 'var(--c-neutral)' }
  const known = KNOWN[key]
  if (known) return { key, ...known }
  // Remaining keys are STANDARDS working groups (groupa, groupb, groupf, ...).
  const label = `${key.toUpperCase()} working group`
  return { key, label, short: key.toUpperCase(), color: 'var(--c-group)' }
}
