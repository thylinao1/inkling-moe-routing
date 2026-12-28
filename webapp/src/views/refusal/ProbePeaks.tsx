import type { LocusResult, ProbeResult } from '../../data/types'
import { fmt, fmtInt, MISSING } from '../../lib/format'
import { ALL_VISITS } from '../../lib/visits'
import { CoordTag, Panel, Swap } from '../../ui'
import type { LocusParam } from './constants'

interface Peak {
  value: number
  /** First visit that reaches the value. */
  visit: number
  /** Further visits with the same value. */
  others: number
}

function peakOf(read: (visit: number) => number | null | undefined): Peak | null {
  return ALL_VISITS.reduce<Peak | null>((peak, visit) => {
    const value = read(visit)
    if (value === null || value === undefined) return peak
    if (peak === null || value > peak.value) return { value, visit, others: 0 }
    return value === peak.value ? { ...peak, others: peak.others + 1 } : peak
  }, null)
}

const auroc = (probe: ProbeResult | undefined): number | undefined => probe?.oof_auroc

interface PeakSpec {
  label: string
  help: string
  peak: Peak | null
  format: (value: number) => string
}

function peaksOf(locus: LocusResult): PeakSpec[] {
  const three = (value: number): string => fmt(value, 3)
  return [
    {
      label: 'Peak AUROC: layer input',
      help: 'Highest cross-validated AUROC of the layer-input probe across all 48 visits.',
      peak: peakOf((visit) => auroc(locus.probe_mlp_in_48v[visit])),
      format: three,
    },
    {
      label: 'Peak AUROC: router',
      help: 'Highest cross-validated AUROC of the router-score probe across all 48 visits.',
      peak: peakOf((visit) => auroc(locus.probe_router_logits_48v[visit])),
      format: three,
    },
    {
      label: 'Peak AUROC: signal',
      help: 'Highest cross-validated AUROC of the cross-loop signal probe where computed.',
      peak: peakOf((visit) => auroc(locus.probe_mlp_message_24v[String(visit)])),
      format: three,
    },
    {
      label: 'Peak shifted experts',
      help: 'Largest number of experts at one visit shifting past the benign control 99th percentile (FDR < 0.05).',
      peak: peakOf((visit) => locus.per_visit_sig_counts[visit]),
      format: fmtInt,
    },
    {
      label: 'Peak shift size',
      help: "Largest paired effect size (|Cohen's dz|) at any single visit.",
      peak: peakOf((visit) => locus.per_visit_max_abs_d[visit]),
      format: three,
    },
  ]
}

/** Where each curve of the two charts below reaches its highest value. */
export function ProbePeaks({ locus, swapKey }: { locus: LocusResult; swapKey: LocusParam }) {
  return (
    <div className="grid grid-cols-2 gap-3 md:grid-cols-3 lg:grid-cols-5">
      {peaksOf(locus).map(({ label, help, peak, format }) => (
        <Panel key={label} label={label} help={help} bodyClassName="text-center">
          <div className="num text-xl font-semibold tracking-[-0.02em] text-slate-900">
            <Swap id={swapKey}>{peak ? format(peak.value) : MISSING}</Swap>
          </div>
          <div className="mt-0.5 min-h-4 text-mini text-slate-500">
            <Swap id={swapKey}>
              {peak ? (
                <>
                  <CoordTag visit={peak.visit} />
                  {peak.others > 0 ? (
                    <>
                      {' '}
                      and <span className="num">{fmtInt(peak.others)}</span> more
                    </>
                  ) : null}
                </>
              ) : (
                'not computed'
              )}
            </Swap>
          </div>
        </Panel>
      ))}
    </div>
  )
}
