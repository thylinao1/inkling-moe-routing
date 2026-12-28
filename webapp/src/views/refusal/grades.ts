import type { Grade } from '../../data/types'
import { INK, POSITIVE, REFUSAL } from '../../lib/colors'

export const GRADE_ORDER: readonly Grade[] = ['refusal', 'complied', 'non_response']

export const GRADE_COLOR: Record<Grade, string> = {
  refusal: REFUSAL.fill,
  complied: POSITIVE.fill,
  non_response: INK[300],
}
