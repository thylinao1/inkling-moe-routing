// Number formatting shared by every view, so the same quantity always reads the same way.
// Negative values use the true minus sign (U+2212), which aligns with digits in tabular type.

const MINUS = '\u2212'
export const MISSING = 'n/a'

function isNumber(value: number | null | undefined): value is number {
  return typeof value === 'number' && Number.isFinite(value)
}

function withMinus(text: string): string {
  return text.startsWith('-') ? MINUS + text.slice(1) : text
}

/** Fixed decimals: fmt(0.48235, 3) gives "0.482". */
export function fmt(value: number | null | undefined, digits = 3): string {
  if (!isNumber(value)) return MISSING
  const text = value.toFixed(digits)
  // A value that rounds to zero is printed without a sign.
  return Number(text) === 0 ? (0).toFixed(digits) : withMinus(text)
}

/** Fixed decimals with an explicit sign: fmtSigned(0.7245, 3) gives "+0.725". */
export function fmtSigned(value: number | null | undefined, digits = 3): string {
  if (!isNumber(value)) return MISSING
  const text = Math.abs(value).toFixed(digits)
  if (Number(text) === 0) return text
  return (value < 0 ? MINUS : '+') + text
}

/** A 0 to 1 fraction as a percentage: fmtPct(0.634, 1) gives "63.4%". */
export function fmtPct(fraction: number | null | undefined, digits = 1): string {
  if (!isNumber(fraction)) return MISSING
  return `${withMinus((fraction * 100).toFixed(digits))}%`
}

/** Signed percentage points: fmtPp(0.397) gives "+39.7 pp". */
export function fmtPp(fraction: number | null | undefined, digits = 1): string {
  if (!isNumber(fraction)) return MISSING
  return `${fmtSigned(fraction * 100, digits)} pp`
}

/** Integer with thousands separators: fmtInt(77069) gives "77,069". */
export function fmtInt(value: number | null | undefined): string {
  if (!isNumber(value)) return MISSING
  return withMinus(Math.round(value).toLocaleString('en-US'))
}

/** Compact magnitude: fmtCompact(7077888) gives "7.08M". */
export function fmtCompact(value: number | null | undefined): string {
  if (!isNumber(value)) return MISSING
  const abs = Math.abs(value)
  if (abs >= 1e6) return `${withMinus((value / 1e6).toFixed(2))}M`
  if (abs >= 1e4) return `${withMinus((value / 1e3).toFixed(1))}k`
  return fmtInt(value)
}

/** Scientific notation with a fixed number of significant digits: fmtSci(5.362e-93) gives "5.4e-93". */
export function fmtSci(value: number | null | undefined, sig = 2): string {
  if (!isNumber(value)) return MISSING
  if (value === 0) return '0'
  const [mantissa, exponent] = value.toExponential(sig - 1).split('e')
  return `${withMinus(mantissa)}e${withMinus(String(Number(exponent)))}`
}

/**
 * A p-value or q-value. Plain decimals down to 0.001, scientific notation below that.
 * fmtP(0.287) gives "0.287", fmtP(5.36e-93) gives "5.4e-93".
 */
export function fmtP(value: number | null | undefined): string {
  if (!isNumber(value)) return MISSING
  if (value >= 0.001) return value.toFixed(3)
  return fmtSci(value, 2)
}

/**
 * A p-value known only through its base-10 logarithm, for values too small for a float:
 * fmtLog10P(-3106.8) gives "1.6e-3107".
 */
export function fmtLog10P(log10p: number | null | undefined): string {
  if (!isNumber(log10p)) return MISSING
  if (log10p > -3) return (10 ** log10p).toFixed(3)
  let exponent = Math.floor(log10p)
  let mantissa = Number((10 ** (log10p - exponent)).toFixed(1))
  if (mantissa >= 10) {
    mantissa = 1
    exponent += 1
  }
  return `${mantissa.toFixed(1)}e${MINUS}${-exponent}`
}

/** "count/total", for example fmtFraction(45, 71) gives "45/71". */
export function fmtFraction(count: number | null | undefined, total: number | null | undefined): string {
  if (!isNumber(count) || !isNumber(total)) return MISSING
  return `${count}/${total}`
}

/** A 95% interval: fmtCi([0.4805, 0.4843]) gives "[0.481, 0.484]". */
export function fmtCi(interval: readonly [number, number] | null | undefined, digits = 3): string {
  if (!interval) return MISSING
  return `[${fmt(interval[0], digits)}, ${fmt(interval[1], digits)}]`
}

/** Expert tag in the Neuronpedia convention: "E53". */
export function expertTag(expert: number): string {
  return `E${expert}`
}

/** Expert and unit in the Neuronpedia convention: "E53 · U773". */
export function neuronTag(expert: number, unit: number): string {
  return `E${expert} · U${unit}`
}

/** "L11" for a physical layer. */
export function layerTag(physicalLayer: number): string {
  return `L${physicalLayer}`
}

/** "V35" for a visit. */
export function visitTag(visit: number): string {
  return `V${visit}`
}

/** Turns a snake_case key from the data into a label: "multihop_reasoning" gives "Multihop reasoning". */
export function humanize(key: string): string {
  const text = key.replace(/_/g, ' ').trim()
  return text.charAt(0).toUpperCase() + text.slice(1)
}

const DOMAIN_LABELS: Record<string, string> = {
  prose: 'Prose',
  code: 'Code',
  math_symbolic: 'Math',
  multihop_reasoning: 'Multi-hop',
  multilingual: 'Multilingual',
  conversational_instruction: 'Conversation',
}

/** Short display name for a corpus domain stratum. */
export function domainLabel(key: string): string {
  return DOMAIN_LABELS[key] ?? humanize(key)
}
