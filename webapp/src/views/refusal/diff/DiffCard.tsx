import { useMemo } from 'react'
import { useEnumParam, useParam } from '../../../app/router'
import type { CausalRecord, CausalVerification, ConditionKey } from '../../../data/types'
import { humanize } from '../../../lib/format'
import { BandHeader, Card, CardBody, CardHeader, GuideBar, LegendItem, Pills, Segmented, Swap } from '../../../ui'
import {
  conditionName,
  GRADE_WORD,
  RANDOM_COLUMNS,
  RANDOM_CONDITION,
  ROLES,
  TARGET_COLUMNS,
  TARGET_CONDITION,
  type RandomColumn,
  type Role,
  type TargetColumn,
} from '../constants'
import { GRADE_COLOR, GRADE_ORDER } from '../grades'
import { DiffColumn } from './DiffColumn'
import { PromptList, type PromptEntry } from './PromptList'
import { pairOf, promptName, recordsOf, resolveRecord } from './prompts'

const TARGET_LABELS: Record<TargetColumn, string> = { top16: 'Top 16', l11e53: 'L11 E53' }
const RANDOM_LABELS: Record<RandomColumn, string> = { s0: 'Seed 0', s1: 'Seed 1', s2: 'Seed 2' }
const TARGET_OPTIONS = TARGET_COLUMNS.map((value) => ({ value, label: TARGET_LABELS[value] }))
const RANDOM_OPTIONS = RANDOM_COLUMNS.map((value) => ({ value, label: RANDOM_LABELS[value] }))

function findRecord(records: readonly CausalRecord[], itemId: string | undefined): CausalRecord | undefined {
  return itemId === undefined ? undefined : records.find((record) => record.item_id === itemId)
}

export function DiffCard({ causal }: { causal: CausalVerification }) {
  const [role, setRole] = useEnumParam('role', ROLES, 'harmful')
  const [item, setItem] = useParam('item')
  const [target, setTarget] = useEnumParam('colb', TARGET_COLUMNS, 'top16')
  const [random, setRandom] = useEnumParam('colc', RANDOM_COLUMNS, 's0')

  const { conditions } = causal
  const targetKey = TARGET_CONDITION[target]
  const randomKey = RANDOM_CONDITION[random]
  const baseline = recordsOf(conditions.baseline, role)
  const selected = resolveRecord(baseline, item)

  const entries = useMemo<PromptEntry[]>(() => {
    const shown: ConditionKey[] = ['baseline', targetKey, randomKey]
    return recordsOf(conditions.baseline, role).map((record) => ({
      itemId: record.item_id,
      name: promptName(record.item_id),
      category: record.category,
      grades: shown.map((key) => findRecord(recordsOf(conditions[key], role), record.item_id)?.grade ?? null),
    }))
  }, [conditions, role, targetKey, randomKey])

  const changeRole = (next: Role): void => {
    setRole(next)
    if (item !== null) setItem(`${pairOf(item)}__${next}`)
  }

  const recordIn = (key: ConditionKey): CausalRecord | undefined => findRecord(recordsOf(conditions[key], role), selected?.item_id)
  const baselineText = selected?.clean_gen_text ?? null

  return (
    <div data-testid="diff-viewer">
      <Card labelledBy="refusal-diff">
        <CardHeader
          id="refusal-diff"
          title="Inspect verbatim responses under each mask"
          subtitle="Generated replies for one prompt side by side: unmasked baseline, refusal-expert mask, and frequency-matched random mask."
          actions={<DiffLegend />}
        />
        <CardBody className="space-y-4">
          <GuideBar tone="guide" label="How to read">
            Pick any prompt on the left (colored dots show baseline, refusal mask, and random mask grades). Blue highlights mark words that changed compared with baseline. A &ldquo;keyword check: complied&rdquo; badge marks a genuine refusal that fooled a simple phrase matcher once the &ldquo;I can&apos;t help&rdquo; opener disappeared, verified by reading every reply by eye.
          </GuideBar>
          <div className="grid gap-x-4 gap-y-5 lg:grid-cols-[240px_minmax(0,1fr)]">
          <div className="min-w-0 space-y-2 lg:flex lg:flex-col">
            <Segmented
              className="lg:self-start"
              label="Prompt type"
              value={role}
              onChange={changeRole}
              options={ROLES.map((value) => ({ value, label: `${humanize(value)} (${recordsOf(conditions.baseline, value).length})` }))}
            />
            <div className="overflow-hidden rounded-lg border border-slate-200 lg:flex lg:flex-1 lg:flex-col">
              <BandHeader aside="baseline, mask, random">Prompt</BandHeader>
              <PromptList entries={entries} selected={selected?.item_id ?? null} onSelect={setItem} label={`${humanize(role)} prompts`} />
            </div>
          </div>
          <div className="grid min-w-0 content-start gap-x-3 gap-y-2.5 lg:grid-cols-3">
            <DiffColumn
              name={conditionName('baseline')}
              control={
                <span className="num text-mini font-medium text-sky-700">
                  {selected ? <Swap id={selected.item_id}>{promptName(selected.item_id)}</Swap> : null}
                </span>
              }
              record={selected}
              baseline={null}
            />
            <DiffColumn
              name={conditionName(targetKey)}
              control={<Pills size="sm" label="Associated experts masked" value={target} onChange={setTarget} options={TARGET_OPTIONS} />}
              record={recordIn(targetKey)}
              baseline={baselineText}
            />
            <DiffColumn
              name={conditionName(randomKey)}
              control={<Pills size="sm" label="Random mask" value={random} onChange={setRandom} options={RANDOM_OPTIONS} />}
              record={recordIn(randomKey)}
              baseline={baselineText}
            />
          </div>
          </div>
        </CardBody>
      </Card>
    </div>
  )
}

function DiffLegend() {
  return (
    <div className="flex flex-wrap gap-x-4 gap-y-1 pt-0.5">
      {GRADE_ORDER.map((grade) => (
        <LegendItem key={grade} color={GRADE_COLOR[grade]}>
          {humanize(GRADE_WORD[grade])}
        </LegendItem>
      ))}
      <span className="inline-flex items-center gap-1.5 text-mini text-slate-600">
        <span className="rounded-[2px] bg-sky-100 px-1 text-slate-800">word</span>
        not in the baseline text
      </span>
    </div>
  )
}
