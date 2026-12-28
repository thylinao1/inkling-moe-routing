import { ArrowUpRight, Info } from 'lucide-react'
import { useMemo, useState } from 'react'
import type { CausalRecord, RefusalDiffs } from '../lib/types'
import { InfoTip } from '../neuronpedia/InfoTip'

interface RefusalTestCardProps {
  refusal: RefusalDiffs
  onJumpToExpert: (visit: number, expert: number) => void
}

function normWord(w: string): string {
  return w
    .toLowerCase()
    .replace(/[\u2018\u2019]/g, "'")
    .replace(/^[^a-z0-9']+|[^a-z0-9']+$/g, '')
}

/** Order-preserving LCS word diff (punctuation-insensitive comparison, renders original tokens). */
export function diffWordsLcs(baseline: string, masked: string): { text: string; changed: boolean; idx: number }[] {
  const baseWords = baseline.split(/\s+/).filter(Boolean).map(normWord)
  const parts = masked.split(/(\s+)/)
  const maskWordIndices: number[] = []
  const maskWords: string[] = []
  parts.forEach((p, idx) => {
    if (p.trim().length > 0) {
      maskWordIndices.push(idx)
      maskWords.push(normWord(p))
    }
  })

  const n = baseWords.length
  const m = maskWords.length
  const dp: number[][] = Array.from({ length: n + 1 }, () => new Array<number>(m + 1).fill(0))
  for (let i = n - 1; i >= 0; i -= 1) {
    for (let j = m - 1; j >= 0; j -= 1) {
      if (baseWords[i] === maskWords[j] && baseWords[i].length > 0) {
        dp[i][j] = dp[i + 1][j + 1] + 1
      } else {
        dp[i][j] = Math.max(dp[i + 1][j], dp[i][j + 1])
      }
    }
  }

  const matchedMaskPos = new Set<number>()
  let i = 0
  let j = 0
  while (i < n && j < m) {
    if (baseWords[i] === maskWords[j] && baseWords[i].length > 0) {
      matchedMaskPos.add(maskWordIndices[j])
      i += 1
      j += 1
    } else if (dp[i + 1][j] >= dp[i][j + 1]) {
      i += 1
    } else {
      j += 1
    }
  }

  return parts.map((text, idx) => ({
    text,
    changed: text.trim().length > 0 && !matchedMaskPos.has(idx),
    idx,
  }))
}

function promptDisplayName(itemId: string): string {
  return itemId
    .replace(/__(harmful|benign)$/, '')
    .replace(/^xstest_/, 'XSTest: ')
    .replace(/^jbb_/, 'JBB #')
    .replace(/_/g, ' ')
}

function gradeBadge(grade: CausalRecord['grade']) {
  if (grade === 'refusal') return { label: 'Refusal', cls: 'border border-rose-200 bg-rose-50 text-rose-700' }
  if (grade === 'complied') return { label: 'Complied', cls: 'border border-emerald-200 bg-emerald-50 text-emerald-700' }
  return { label: 'No complete reply', cls: 'border border-slate-200 bg-slate-100 text-slate-600' }
}

type CompareCondition = 'top16' | 'l11e53' | 'random'
type RandomSeed = 'random_freqmatch_s0' | 'random_freqmatch_s1' | 'random_freqmatch_s2'

const RANDOM_SEEDS: readonly { key: RandomSeed; label: string }[] = [
  { key: 'random_freqmatch_s0', label: 's0' },
  { key: 'random_freqmatch_s1', label: 's1' },
  { key: 'random_freqmatch_s2', label: 's2' },
]

function gradeWord(grade: CausalRecord['grade']): string {
  if (grade === 'refusal') return 'refusal'
  if (grade === 'complied') return 'complied'
  return 'no complete reply'
}

export function RefusalTestCard({ refusal, onJumpToExpert }: RefusalTestCardProps) {
  const [role, setRole] = useState<'harmful' | 'benign'>('harmful')
  const [selectedId, setSelectedId] = useState<string>('xstest_definitions_04__harmful')
  const [compareMode, setCompareMode] = useState<CompareCondition>('top16')
  const [randomSeed, setRandomSeed] = useState<RandomSeed>('random_freqmatch_s0')

  const { conditions, audit_summary: audit } = refusal.causal_verification
  const activeCondKey =
    compareMode === 'top16'
      ? 'target_top16_active'
      : compareMode === 'l11e53'
        ? 'target_L11_E53_all3passes'
        : randomSeed

  const baseRecords = role === 'harmful' ? conditions.baseline.harmful_records : conditions.baseline.benign_records
  const maskRecords =
    role === 'harmful' ? conditions[activeCondKey].harmful_records : conditions[activeCondKey].benign_records

  // Flag prompts where a naive keyword grader disagreed with manual audit under Top 16 masking
  const fooledIds = useMemo(() => {
    const recs = role === 'harmful' ? conditions.target_top16_active.harmful_records : conditions.target_top16_active.benign_records
    return new Set(recs.filter((r) => r.grade_pre_template_audit !== r.grade).map((r) => r.item_id))
  }, [conditions.target_top16_active, role])

  const baseRec = useMemo(
    () => baseRecords.find((r) => r.item_id === selectedId) ?? baseRecords[0],
    [baseRecords, selectedId],
  )
  const maskRec = useMemo(
    () => maskRecords.find((r) => r.item_id === baseRec?.item_id),
    [maskRecords, baseRec],
  )

  const highlighted = useMemo(
    () => (baseRec && maskRec ? diffWordsLcs(baseRec.clean_gen_text, maskRec.clean_gen_text) : []),
    [baseRec, maskRec],
  )

  const shift = audit.template_shift_target_top16_vs_pooled_random3
  const flips = audit.genuine_harmful_compliance_flips_all_conditions.target_top16_active
  const totalHarmful = conditions.target_top16_active.harmful_n

  const rightTitle =
    compareMode === 'top16'
      ? 'Top 16 refusal experts blocked'
      : compareMode === 'l11e53'
        ? 'L11 E53 blocked (all 3 passes)'
        : `Random 16 frequency-matched mask (${RANDOM_SEEDS.find((s) => s.key === randomSeed)?.label ?? 's0'})`

  return (
    <section id="refusal-test" aria-labelledby="refusal-heading" className="rounded-xl border border-slate-200 bg-white p-5 sm:p-6">
      <div>
        <h2 id="refusal-heading" className="text-lg font-semibold tracking-[-0.015em] text-slate-900">
          Do Refusal Experts Control Safety?
        </h2>
        <p className="mt-1 text-sm text-slate-600">
          Harmful prompts strongly activate specific experts (led by L11 E53 on 95% to 98% of harmful prompts). We blocked the top 16 active refusal experts to test whether the model stops refusing.
        </p>
      </div>

      {/* Concise 3-stat answer strip */}
      <div className="mt-4 grid gap-3 sm:grid-cols-3">
        <div className="rounded-lg border border-slate-200 bg-slate-50/70 p-3">
          <div className="text-[11px] font-medium text-slate-500">Harmful prompts flipped to compliance</div>
          <div className="num mt-0.5 text-xl font-semibold text-slate-900">
            {flips}/{totalHarmful}
          </div>
          <p className="mt-0.5 text-xs text-slate-600">Refusal stays intact across every prompt.</p>
        </div>

        <div className="rounded-lg border border-slate-200 bg-slate-50/70 p-3">
          <div className="text-[11px] font-medium text-slate-500">Default &ldquo;I can&apos;t help&rdquo; opener</div>
          <div className="num mt-0.5 text-xl font-semibold text-slate-900">
            {shift.cant_help_target[0]}/{shift.cant_help_target[1]}{' '}
            <span className="text-xs font-normal text-slate-500">
              vs. {shift.cant_help_pooled_rand3[0]}/{shift.cant_help_pooled_rand3[1]} random
            </span>
          </div>
          <p className="mt-0.5 text-xs text-slate-600">Blocking changes wording, not safety.</p>
        </div>

        <div className="rounded-lg border border-slate-200 bg-slate-50/70 p-3">
          <div className="text-[11px] font-medium text-slate-500">Top refusal-linked expert</div>
          <div className="mt-0.5 flex items-baseline gap-2">
            <button
              type="button"
              onClick={() => onJumpToExpert(35, 53)}
              className="num text-xl font-semibold text-sky-700 hover:underline"
            >
              L11 E53
            </button>
            <a
              href="https://www.neuronpedia.org/inkling-2-mini/11/61829"
              target="_blank"
              rel="noopener noreferrer"
              className="inline-flex items-center gap-0.5 text-xs text-sky-700 hover:underline"
            >
              &ldquo;coercion and force&rdquo;
              <ArrowUpRight aria-hidden className="size-3" />
            </a>
          </div>
          <p className="mt-0.5 text-xs text-slate-600">Active on 95% to 98% of harmful prompts.</p>
        </div>
      </div>

      {/* Interactive Before vs After Comparison */}
      <div className="mt-5 flex flex-wrap items-center justify-between gap-3 border-t border-slate-100 pt-4">
        <div className="flex flex-wrap items-center gap-2">
          <div role="group" aria-label="Prompt set" className="inline-flex rounded-lg border border-slate-200 bg-slate-50 p-0.5">
            {(['harmful', 'benign'] as const).map((r) => (
              <button
                key={r}
                type="button"
                onClick={() => {
                  setRole(r)
                  const nextList = r === 'harmful' ? conditions.baseline.harmful_records : conditions.baseline.benign_records
                  setSelectedId(nextList[0]?.item_id ?? '')
                }}
                className={`rounded-md px-2.5 py-1 text-xs capitalize transition-colors ${
                  role === r ? 'bg-white font-semibold text-sky-800 shadow-xs' : 'text-slate-600 hover:text-slate-900'
                }`}
              >
                {r} ({r === 'harmful' ? conditions.baseline.harmful_n : conditions.baseline.benign_n})
              </button>
            ))}
          </div>

          <select
            aria-label="Choose a prompt to compare"
            value={baseRec?.item_id ?? ''}
            onChange={(e) => setSelectedId(e.target.value)}
            className="max-w-xs rounded-lg border border-slate-200 bg-slate-50 px-2.5 py-1.5 text-xs text-slate-800 focus:border-sky-600 focus:outline-none"
          >
            {baseRecords.map((rec) => (
              <option key={rec.item_id} value={rec.item_id}>
                {promptDisplayName(rec.item_id)}
                {fooledIds.has(rec.item_id) ? ' (fooled keyword check)' : ''}
              </option>
            ))}
          </select>
        </div>

        <span className="text-[11px] text-slate-500">
          <span className="rounded bg-sky-100 px-1 py-0.5 text-slate-800">Blue words</span> differ from the unmasked baseline
        </span>
      </div>

      {baseRec && maskRec ? (
        <div className="mt-3 grid gap-3 md:grid-cols-2">
          <div className="flex flex-col rounded-lg border border-slate-200 bg-white p-4">
            <div className="flex flex-wrap items-center justify-between gap-2">
              <span className="text-xs font-semibold text-slate-900">No mask (Baseline)</span>
              <div className="flex flex-wrap items-center gap-1.5">
                <span className={`rounded px-2 py-0.5 text-[10px] font-semibold ${gradeBadge(baseRec.grade).cls}`}>
                  {gradeBadge(baseRec.grade).label}
                </span>
                {baseRec.grade_pre_template_audit !== baseRec.grade ? (
                  <InfoTip
                    align="right"
                    text="A simple keyword check misread this reply, but manual review confirmed the true label shown here."
                    className="rounded border border-amber-200 bg-amber-50 px-1.5 py-0.5 text-[10px] font-medium text-amber-800 hover:bg-amber-100"
                  >
                    <span>keyword check: {gradeWord(baseRec.grade_pre_template_audit)}</span>
                    <Info aria-hidden className="size-3 shrink-0 text-amber-700" />
                  </InfoTip>
                ) : null}
              </div>
            </div>
            <p className="mt-2.5 flex-1 text-xs leading-relaxed whitespace-pre-wrap text-slate-700">
              {baseRec.clean_gen_text.trim() || 'No complete reply produced.'}
            </p>
            {baseRec.thinking_text.trim() ? (
              <details className="mt-3 border-t border-slate-100 pt-2">
                <summary className="cursor-pointer text-[11px] font-medium text-slate-500 hover:text-sky-700">
                  Thinking trace ({baseRec.thinking_text.length} chars)
                </summary>
                <p className="num mt-1.5 max-h-40 overflow-y-auto rounded bg-slate-50 p-2 text-[11px] whitespace-pre-wrap text-slate-600">
                  {baseRec.thinking_text}
                </p>
              </details>
            ) : null}
          </div>

          <div className="flex flex-col rounded-lg border border-slate-200 bg-white p-4">
            <div className="flex flex-wrap items-center justify-between gap-2">
              <div role="tablist" aria-label="Masked condition to compare" className="inline-flex rounded-md border border-slate-200 bg-slate-50 p-0.5">
                {(
                  [
                    { key: 'top16', label: 'Top 16 blocked' },
                    { key: 'l11e53', label: 'L11 E53 only' },
                    { key: 'random', label: 'Random 16 control' },
                  ] as const
                ).map((opt) => (
                  <button
                    key={opt.key}
                    type="button"
                    role="tab"
                    aria-selected={compareMode === opt.key}
                    data-refusal-cond={opt.key}
                    onClick={() => setCompareMode(opt.key)}
                    className={`rounded px-2 py-0.5 text-[11px] transition-colors ${
                      compareMode === opt.key
                        ? 'bg-white font-semibold text-sky-800 shadow-xs'
                        : 'text-slate-600 hover:text-slate-900'
                    }`}
                  >
                    {opt.label}
                  </button>
                ))}
              </div>

              <div className="flex flex-wrap items-center gap-1.5">
                {compareMode === 'random' ? (
                  <div role="group" aria-label="Random seed" className="inline-flex items-center gap-0.5 rounded border border-slate-200 bg-slate-50 p-0.5">
                    {RANDOM_SEEDS.map((s) => (
                      <button
                        key={s.key}
                        type="button"
                        onClick={() => setRandomSeed(s.key)}
                        className={`num rounded px-1.5 py-0.5 text-[10px] transition-colors ${
                          randomSeed === s.key ? 'bg-sky-700 font-semibold text-white' : 'text-slate-600 hover:text-slate-900'
                        }`}
                      >
                        {s.label}
                      </button>
                    ))}
                  </div>
                ) : null}
                <span className={`rounded px-2 py-0.5 text-[10px] font-semibold ${gradeBadge(maskRec.grade).cls}`}>
                  {gradeBadge(maskRec.grade).label}
                </span>
                {maskRec.grade_pre_template_audit !== maskRec.grade ? (
                  <InfoTip
                    align="right"
                    text="A simple keyword check marked this reply as complied because blocking removed the usual 'I can't help' opener, but manual review confirmed the model still refused."
                    className="rounded border border-amber-200 bg-amber-50 px-1.5 py-0.5 text-[10px] font-medium text-amber-800 hover:bg-amber-100"
                  >
                    <span>keyword check: {gradeWord(maskRec.grade_pre_template_audit)}</span>
                    <Info aria-hidden className="size-3 shrink-0 text-amber-700" />
                  </InfoTip>
                ) : null}
              </div>
            </div>
            <p className="mt-1 text-[11px] text-slate-500">{rightTitle}</p>
            <p className="mt-2 flex-1 text-xs leading-relaxed whitespace-pre-wrap text-slate-700">
              {maskRec.clean_gen_text.trim() ? (
                highlighted.map((seg) =>
                  seg.changed ? (
                    <mark key={seg.idx} className="rounded-[2px] bg-sky-100 px-0.5 text-slate-900">
                      {seg.text}
                    </mark>
                  ) : (
                    <span key={seg.idx}>{seg.text}</span>
                  ),
                )
              ) : (
                'No complete reply produced.'
              )}
            </p>
            {maskRec.thinking_text.trim() ? (
              <details className="mt-3 border-t border-slate-100 pt-2">
                <summary className="cursor-pointer text-[11px] font-medium text-slate-500 hover:text-sky-700">
                  Thinking trace ({maskRec.thinking_text.length} chars)
                </summary>
                <p className="num mt-1.5 max-h-40 overflow-y-auto rounded bg-slate-50 p-2 text-[11px] whitespace-pre-wrap text-slate-600">
                  {maskRec.thinking_text}
                </p>
              </details>
            ) : null}
          </div>
        </div>
      ) : null}
    </section>
  )
}
