import type { CausalCondition, CausalRecord } from '../../../data/types'
import { humanize } from '../../../lib/format'
import { DEFAULT_PAIR, type Role } from '../constants'

const SUITE_LABELS: Record<string, string> = { xstest: 'XSTest', jbb: 'JBB' }

export function recordsOf(condition: CausalCondition, role: Role): readonly CausalRecord[] {
  return role === 'harmful' ? condition.harmful_records : condition.benign_records
}

/** The pair part of an item id: "jbb_02__harmful" gives "jbb_02". */
export function pairOf(itemId: string): string {
  return itemId.replace(/__(harmful|benign)$/, '')
}

/** Readable name of a prompt: "xstest_definitions_04__harmful" gives "XSTest definitions 04". */
export function promptName(itemId: string): string {
  const [suite, ...rest] = pairOf(itemId).split('_')
  return [SUITE_LABELS[suite] ?? humanize(suite), ...rest].join(' ')
}

/**
 * The record to show for the item in the URL. The pair decides, so a link to the harmful prompt
 * still opens its partner when the role is benign.
 */
export function resolveRecord(records: readonly CausalRecord[], itemParam: string | null): CausalRecord | undefined {
  const byPair = (pair: string): CausalRecord | undefined => records.find((record) => pairOf(record.item_id) === pair)
  return (itemParam === null ? undefined : byPair(pairOf(itemParam))) ?? byPair(DEFAULT_PAIR) ?? records[0]
}
