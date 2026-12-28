import { CircleHelp } from 'lucide-react'
import type { ReactNode } from 'react'
import { NEURONPEDIA_MODEL_ID, neuronpediaModelUrl } from '../lib/experts'
import { cx } from './cx'
import { SectionLinks } from './sections'
import { ExternalLink } from './tags'
import { Tooltip } from './Tooltip'

interface CardProps {
  children: ReactNode
  className?: string
  /** Accessible name for the region. Pass the id of the heading inside the card. */
  labelledBy?: string
  as?: 'section' | 'div' | 'article' | 'aside'
}

/**
 * The section card of neuronpedia.org: white, 12px corners, a slate hairline and a low shadow.
 * One card holds one question a reader can ask of the data.
 */
export function Card({ children, className, labelledBy, as: Tag = 'section' }: CardProps) {
  return (
    <Tag aria-labelledby={labelledBy} className={cx('rounded-xl border border-slate-200 bg-white shadow-panel', className)}>
      {children}
    </Tag>
  )
}

interface CardHeaderProps {
  title: ReactNode
  /** One neutral sentence. */
  subtitle?: ReactNode
  /** Controls aligned to the right of the title. */
  actions?: ReactNode
  id?: string
  className?: string
}

export function CardHeader({ title, subtitle, actions, id, className }: CardHeaderProps) {
  return (
    <header className={cx('flex flex-wrap items-start justify-between gap-x-6 gap-y-3 px-5 pt-[18px] pb-3', className)}>
      <div className="min-w-0 flex-1 basis-64">
        <h2 id={id} className="text-[17px] leading-6 font-semibold tracking-[-0.017em] text-slate-800">
          {title}
        </h2>
        {subtitle ? <p className="mt-1 max-w-[76ch] text-body text-slate-500">{subtitle}</p> : null}
      </div>
      {actions ? <div className="flex flex-wrap items-center gap-2">{actions}</div> : null}
    </header>
  )
}

export function CardBody({ children, className }: { children: ReactNode; className?: string }) {
  return <div className={cx('px-5 pb-5', className)}>{children}</div>
}

/** Neuronpedia pane label: small uppercase slate text. */
export function PaneLabel({ children, className }: { children: ReactNode; className?: string }) {
  return <div className={cx('micro-label', className)}>{children}</div>
}

interface PanelProps {
  /** Shown centred at the top in small capitals, as on the Neuronpedia feature dashboard. */
  label: ReactNode
  /** Explanation behind the question mark beside the label. */
  help?: ReactNode
  /** Small controls at the right end of the label row. */
  actions?: ReactNode
  children: ReactNode
  className?: string
  bodyClassName?: string
  /** inset: a slate-50 well inside a card. raised: a white panel with the dashboard shadow. */
  tone?: 'plain' | 'inset' | 'raised'
  testId?: string
}

/**
 * The dense pane of the Neuronpedia feature dashboard: 8px corners, a centred label and compact
 * content. Use it for the parts of a card, never for a whole section.
 */
export function Panel({ label, help, actions, children, className, bodyClassName, tone = 'plain', testId }: PanelProps) {
  return (
    <div
      data-testid={testId}
      className={cx(
        'min-w-0 rounded-lg border border-slate-200',
        tone === 'inset' ? 'bg-slate-50' : 'bg-white',
        tone === 'raised' && 'shadow-panel',
        className,
      )}
    >
      <div className="relative flex min-h-7 items-center justify-center gap-1 px-3 pt-2">
        <span className="micro-label">{label}</span>
        {help ? (
          <Tooltip content={help} clickable>
            <button
              type="button"
              aria-label="About this pane"
              className="tx inline-flex items-center justify-center rounded-full text-slate-400 hover:text-sky-600 focus-visible:text-sky-600"
            >
              <CircleHelp aria-hidden className="size-3.5" />
            </button>
          </Tooltip>
        ) : null}
        {actions ? <div className="absolute top-1.5 right-2 flex items-center gap-1">{actions}</div> : null}
      </div>
      <div className={cx('px-3 pt-1.5 pb-3', bodyClassName)}>{children}</div>
    </div>
  )
}

interface BandHeaderProps {
  children: ReactNode
  /** Coloured tag in front of the label, as on Neuronpedia's activation lists. */
  tag?: ReactNode
  tagTone?: 'positive' | 'negative' | 'neutral' | 'accent'
  /** Colours for a tag outside the four tones, such as a pass colour. Replaces tagTone. */
  tagClassName?: string
  /** Value or control at the right end. */
  aside?: ReactNode
  className?: string
}

const TAG_TONE: Record<NonNullable<BandHeaderProps['tagTone']>, string> = {
  positive: 'bg-emerald-400 text-emerald-950',
  negative: 'bg-rose-400 text-rose-950',
  neutral: 'bg-slate-300 text-slate-700',
  accent: 'bg-sky-300 text-sky-950',
}

/** The slate band that heads a list on the Neuronpedia dashboard: mono, bold, small capitals. */
export function BandHeader({ children, tag, tagTone = 'neutral', tagClassName, aside, className }: BandHeaderProps) {
  return (
    <div className={cx('flex items-center justify-between gap-3 bg-slate-100 px-3 py-1.5', className)}>
      <div className="num flex min-w-0 items-center gap-1.5 text-micro font-bold tracking-normal text-slate-600 uppercase">
        {tag ? <span className={cx('shrink-0 rounded-sm px-1 py-px', tagClassName ?? TAG_TONE[tagTone])}>{tag}</span> : null}
        <span className="truncate">{children}</span>
      </div>
      {aside ? <div className="num shrink-0 text-micro text-slate-500">{aside}</div> : null}
    </div>
  )
}

interface ViewHeaderProps {
  title: string
  subtitle: string
  /** Context shown under the subtitle, such as corpus size. */
  meta?: ReactNode
  id: string
  /** Mono tag at the top right, as on a Neuronpedia release page. Defaults to the model id, linked to its Neuronpedia page. */
  tag?: ReactNode
}

/**
 * Title block at the top of each view, in the layout of a Neuronpedia release header: bold
 * title, slate subtitle, a mono tag at the right and a hairline below. Below 1350px, where the
 * section rail is hidden, the sections are listed here.
 */
export function ViewHeader({ title, subtitle, meta, id, tag }: ViewHeaderProps) {
  const shownTag = tag ?? (
    <ExternalLink href={neuronpediaModelUrl()} title="Open the model on Neuronpedia">
      {NEURONPEDIA_MODEL_ID}
    </ExternalLink>
  )
  return (
    <div className="border-b border-slate-200 pb-5">
      <div className="flex items-start justify-between gap-x-10">
        <div className="min-w-0">
          <h1 id={id} className="text-[22px] leading-7 font-bold tracking-[-0.022em] text-slate-900">
            {title}
          </h1>
          <p className="mt-1.5 max-w-[86ch] text-sm leading-[22px] text-slate-500">{subtitle}</p>
          {meta ? <div className="mt-3 flex flex-wrap items-center gap-1.5">{meta}</div> : null}
        </div>
        <div className="num shrink-0 pt-1 text-xs font-medium tracking-normal whitespace-nowrap text-sky-700 uppercase">{shownTag}</div>
      </div>
      <SectionLinks layout="row" className="mt-3 -ml-2.5 min-[1350px]:hidden" />
    </div>
  )
}
