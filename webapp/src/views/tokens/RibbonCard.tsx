import { setParams } from '../../app/router'
import type { AnyTrace } from '../../data/types'
import { ACCENT } from '../../lib/colors'
import { layerTag } from '../../lib/format'
import { cssVars, revealState, useInView } from '../../lib/motion'
import { CORE_LAYERS } from '../../lib/visits'
import { Card, CardBody, CardHeader, cx, LegendItem, Pills } from '../../ui'
import { describeHeat, HEAT_KEYS, HEAT_LABEL, HEAT_LAYERS, MEAN_LAYER, type HeatKey } from './heat'
import { HeatScale } from './HeatScale'
import { isPolysemy, isRefusal, type Side } from './model'
import { Swapped, useSettled } from './motion'
import { TraceBlock } from './TraceBlock'
import { selectToken, type TokenState } from './useTokenState'

const HEAT_OPTIONS = HEAT_KEYS.map((value) => ({ value, label: HEAT_LABEL[value] }))
const LAYER_OPTIONS = HEAT_LAYERS.map((value) => ({
  value,
  label: value === MEAN_LAYER ? `Mean of ${CORE_LAYERS}` : <span className="num">{layerTag(Number(value))}</span>,
}))

function selectHeat(heat: HeatKey): void {
  setParams({ heat: heat === 'entropy' ? null : heat })
}

function selectHeatLayer(layer: string): void {
  setParams({ hlayer: layer === MEAN_LAYER ? null : layer })
}

/** Names the underlined token of a pair. */
function MarkLegend({ trace }: { trace: AnyTrace }) {
  if (isPolysemy(trace)) {
    return (
      <LegendItem color={ACCENT.fill} shape="line">
        Target word
      </LegendItem>
    )
  }
  if (isRefusal(trace)) {
    return (
      <LegendItem color={ACCENT.fill} shape="line">
        Shared end-of-prompt token
      </LegendItem>
    )
  }
  return null
}

/** Wait before the first wave, so that the card has arrived before its tokens do. */
const FIRST_WAVE_DELAY = '160ms'

export function RibbonCard({ state }: { state: TokenState }) {
  const { set, group, side, token, heat, heatLayer, heatLists, domain } = state
  const [ribbonRef, seen] = useInView<HTMLDivElement>()
  const settled = useSettled(group.key, seen)
  const paired = group.traces.length > 1
  return (
    <Card labelledBy="tokens-ribbon">
      <CardHeader
        id="tokens-ribbon"
        title="Token ribbon"
        subtitle="Click any word below to inspect its 8 experts in the Skip-Loop panel underneath. Darker shading means a higher value of the chosen routing measure."
        actions={
          <div data-testid="heat-pills">
            <Pills label="Token colour" value={heat} onChange={selectHeat} options={HEAT_OPTIONS} />
          </div>
        }
      />
      <CardBody>
        <div className="flex flex-wrap items-center justify-between gap-x-6 gap-y-2">
          <Pills size="sm" label="Layer of the token colour" value={heatLayer === null ? MEAN_LAYER : String(heatLayer)} onChange={selectHeatLayer} options={LAYER_OPTIONS} />
          <HeatScale heat={heat} domain={domain} token={token} value={heatLists[side][token]} />
        </div>
        <div className="mt-2.5 flex flex-wrap items-center justify-between gap-x-6 gap-y-1">
          <p className="text-mini text-slate-500">
            <Swapped id={`${heat}:${heatLayer ?? MEAN_LAYER}`}>{describeHeat(heat, heatLayer)}</Swapped>
            {paired ? ' Both prompts share one color scale.' : ''}
          </p>
          <MarkLegend trace={group.traces[0]} />
        </div>
        <div
          ref={ribbonRef}
          data-reveal={revealState(seen)}
          style={cssVars({ '--wave-delay': settled ? '0ms' : FIRST_WAVE_DELAY })}
          className={cx('mt-3 grid gap-3', set === 'refusal' && 'lg:grid-cols-2')}
        >
          {group.traces.map((trace, index) => {
            const ribbonSide: Side = index === 1 ? 1 : 0
            return (
              <TraceBlock
                key={trace.id}
                trace={trace}
                side={paired ? ribbonSide : null}
                heat={heat}
                values={heatLists[index]}
                domain={domain}
                selected={side === ribbonSide ? token : null}
                onSelect={(next) => selectToken(ribbonSide, next)}
              />
            )
          })}
        </div>
      </CardBody>
    </Card>
  )
}
