import type { Grade } from '../../../data/types'
import { humanize } from '../../../lib/format'
import { cx } from '../../../ui'
import { GRADE_WORD } from '../constants'

const TONE: Record<Grade, string> = {
  refusal: 'bg-red-100 text-red-700',
  complied: 'bg-emerald-100 text-emerald-700',
  non_response: 'bg-slate-200 text-slate-600',
}

/** A response grade as a small coloured tag, in the manner of Neuronpedia's list tags. */
export function GradeTag({ grade }: { grade: Grade }) {
  return <span className={cx('num rounded-sm px-1.5 py-px text-micro font-bold whitespace-nowrap uppercase', TONE[grade])}>{humanize(GRADE_WORD[grade])}</span>
}
