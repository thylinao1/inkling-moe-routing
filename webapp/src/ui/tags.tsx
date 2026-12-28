import { ArrowUpRight } from 'lucide-react'
import type { ReactNode } from 'react'
import { PASS, PASS_TEXT } from '../lib/colors'
import { expertTag, neuronTag } from '../lib/format'
import { passLabel, stageOf, visitInfo } from '../lib/visits'
import { cx } from './cx'

export type Tone = 'neutral' | 'accent' | 'positive' | 'refusal' | 'pass1' | 'pass2' | 'pass3' | 'queued' | 'teal'

const TONE_CLASS: Record<Tone, string> = {
  neutral: 'border-slate-200 bg-slate-50 text-slate-600',
  accent: 'border-sky-200 bg-sky-50 text-sky-700',
  positive: 'border-emerald-200 bg-emerald-50 text-emerald-700',
  refusal: 'border-rose-200 bg-rose-50 text-red-700',
  pass1: 'border-sky-200 bg-sky-50 text-sky-700',
  pass2: 'border-indigo-200 bg-indigo-50 text-indigo-700',
  pass3: 'border-amber-200 bg-amber-50 text-amber-700',
  teal: 'border-teal-600/25 bg-teal-50 text-teal-700',
  /** Something announced but not yet available. */
  queued: 'border-dashed border-slate-300 bg-white text-slate-500',
}

interface BadgeProps {
  children: ReactNode
  tone?: Tone
  /** Mono with tabular figures, for coordinates and numbers. */
  mono?: boolean
  className?: string
  title?: string
}

export function Badge({ children, tone = 'neutral', mono = false, className, title }: BadgeProps) {
  return (
    <span
      title={title}
      className={cx(
        'inline-flex items-center gap-1 rounded border px-1.5 py-px text-mini font-medium whitespace-nowrap',
        TONE_CLASS[tone],
        mono && 'num',
        className,
      )}
    >
      {children}
    </span>
  )
}

/** Tone that matches a pass number (0 gives neutral). */
export function passTone(passNum: number): Tone {
  if (passNum === 1) return 'pass1'
  if (passNum === 2) return 'pass2'
  if (passNum === 3) return 'pass3'
  return 'neutral'
}

/** Tone for a graded model response. */
export function gradeTone(grade: string): Tone {
  if (grade === 'refusal') return 'refusal'
  if (grade === 'complied') return 'positive'
  return 'neutral'
}

const GRADE_LABEL: Record<string, string> = {
  refusal: 'Refusal',
  complied: 'Complied',
  non_response: 'No complete response',
}

/** Badge for a response grade from the data: refusal, complied or non_response. */
export function GradeBadge({ grade, className }: { grade: string; className?: string }) {
  return (
    <Badge tone={gradeTone(grade)} className={className}>
      {GRADE_LABEL[grade] ?? grade}
    </Badge>
  )
}

interface CoordTagProps {
  visit: number
  className?: string
  /** Leave out the pass part, for places where the pass is shown separately. */
  hidePass?: boolean
}

/** Visit coordinate in mono: V35 · L11 · P3, with the pass in its colour. */
export function CoordTag({ visit, className, hidePass = false }: CoordTagProps) {
  const info = visitInfo(visit)
  const stage = stageOf(visit)
  return (
    <span className={cx('num inline-flex items-center gap-1 whitespace-nowrap text-slate-700', className)}>
      <span>V{visit}</span>
      <span aria-hidden className="text-slate-300">
        ·
      </span>
      <span>L{info.physicalLayer}</span>
      {hidePass ? null : (
        <>
          <span aria-hidden className="text-slate-300">
            ·
          </span>
          <span style={{ color: PASS_TEXT[stage.passNum] }}>{passLabel(visit)}</span>
        </>
      )}
    </span>
  )
}

/** Small dot in a pass colour. */
export function PassDot({ passNum, className }: { passNum: number; className?: string }) {
  const color = PASS[(passNum >= 0 && passNum <= 3 ? passNum : 0) as 0 | 1 | 2 | 3]
  return <span aria-hidden className={cx('inline-block size-2 shrink-0 rounded-full', className)} style={{ background: color }} />
}

interface ExpertTagProps {
  expert: number
  unit?: number
  className?: string
  /** boxed: bordered chip. plain: text only. */
  variant?: 'boxed' | 'plain'
}

/** Expert (and unit) tag in the Neuronpedia convention: E53 or E53 · U773. */
export function ExpertTag({ expert, unit, className, variant = 'plain' }: ExpertTagProps) {
  const text = unit === undefined ? expertTag(expert) : neuronTag(expert, unit)
  return (
    <span
      className={cx(
        'num whitespace-nowrap',
        variant === 'boxed' && 'rounded border border-slate-200 bg-white px-1.5 py-px text-mini font-medium text-slate-700',
        className,
      )}
    >
      {text}
    </span>
  )
}

interface ExternalLinkProps {
  href: string
  children: ReactNode
  className?: string
  title?: string
  /** Hide the arrow icon, for links inside dense tables. */
  bare?: boolean
}

/** Link that opens in a new tab, in Neuronpedia's sky link style. */
export function ExternalLink({ href, children, className, title, bare = false }: ExternalLinkProps) {
  return (
    <a
      href={href}
      target="_blank"
      rel="noopener noreferrer"
      title={title}
      className={cx('tx inline-flex items-center gap-0.5 text-sky-700 underline-offset-2 hover:text-sky-800 hover:underline', className)}
    >
      {children}
      {bare ? null : <ArrowUpRight aria-hidden className="size-3 shrink-0 opacity-70" />}
      <span className="sr-only"> (opens in a new tab)</span>
    </a>
  )
}

interface TintChipProps {
  children: ReactNode
  /** positive: emerald, as for a promoted token. negative: red, as for a suppressed one. */
  tone: 'positive' | 'negative' | 'neutral'
  className?: string
  title?: string
}

const TINT: Record<TintChipProps['tone'], string> = {
  positive: 'bg-[rgb(31_189_137/0.5)]',
  negative: 'bg-[rgb(248_113_113/0.5)]',
  neutral: 'bg-slate-200',
}

/**
 * The value chip of Neuronpedia's logit lists: bold mono on a half-strength emerald or red wash.
 * For one signed quantity beside its label, such as an explanation score.
 */
export function TintChip({ children, tone, className, title }: TintChipProps) {
  return (
    <span title={title} className={cx('num inline-flex items-center rounded px-1 py-px text-mini font-bold whitespace-nowrap text-slate-900', TINT[tone], className)}>
      {children}
    </span>
  )
}

/** Legend entry: a colour swatch and its label. */
export function LegendItem({ color, children, shape = 'dot' }: { color: string; children: ReactNode; shape?: 'dot' | 'line' | 'dash' | 'square' }) {
  return (
    <span className="inline-flex items-center gap-1.5 text-mini text-slate-600">
      {shape === 'dot' ? <span aria-hidden className="size-2 rounded-full" style={{ background: color }} /> : null}
      {shape === 'square' ? <span aria-hidden className="size-2.5 rounded-[2px]" style={{ background: color }} /> : null}
      {shape === 'line' ? <span aria-hidden className="h-0.5 w-3.5 rounded-full" style={{ background: color }} /> : null}
      {shape === 'dash' ? (
        <span
          aria-hidden
          className="h-0 w-3.5 border-t-2 border-dashed"
          style={{ borderColor: color }}
        />
      ) : null}
      {children}
    </span>
  )
}
