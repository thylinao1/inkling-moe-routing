import { useState, type ReactNode } from 'react'
import { useEnumParam } from '../../../app/router'
import type { LoopOverview } from '../../../data/types'
import { lastInputWasKeyboard } from '../../../lib/motion'
import { visitInfo } from '../../../lib/visits'
import { Card, CardBody, CardHeader, GuideBar, Segmented, Swap } from '../../../ui'
import { JaccardPanel } from './JaccardPanel'
import { MessagePanel } from './MessagePanel'

const CORE_MODES = ['jaccard', 'msg'] as const
type CoreMode = (typeof CORE_MODES)[number]

const MODE_OPTIONS: { value: CoreMode; label: string }[] = [
  { value: 'jaccard', label: 'Top-8 overlap' },
  { value: 'msg', label: 'Cross-loop signal' },
]

const TITLE: Record<CoreMode, string> = {
  jaccard: 'Do core layers settle or switch experts across passes?',
  msg: 'Does the cross-loop signal directly steer expert switches?',
}

const SUBTITLE: Record<CoreMode, string> = {
  jaccard: 'Share of a token\'s 8 chosen experts kept between passes of the same physical layer (1.0 = identical 8 experts, 0.0 = all 8 changed; random pairs average 0.08).',
  msg: 'Passes the cross-loop signal from the prior pass through router weights to see how much of the next pass\'s routing change it explains.',
}

const TAKEAWAY: Record<CoreMode, string> = {
  jaccard:
    'Early core layers (L6 to L9, indigo) settle slightly on Pass 3, keeping more experts than on Pass 2. Late core layers (L10 to L17, amber) switch much more on Pass 3, especially at loop exit L17.',
  msg: 'At loop entry L6 (shaded blue), the cross-loop signal strongly predicts Pass 1 to 2 router-score changes (cosine +0.725, R² 0.573). Removing it reverses 18.4% of expert switches.',
}

/** A panel that replaced another one fades in. Decided when it is mounted, so it runs once. */
function ModePane({ replaces, children }: { replaces: boolean; children: ReactNode }) {
  const [fades] = useState(() => replaces && !lastInputWasKeyboard())
  return <div className={fades ? 'fade-in' : undefined}>{children}</div>
}

export function CoreLayersCard({ overview, pinned }: { overview: LoopOverview; pinned: number | null }) {
  const [mode, setMode] = useEnumParam('core', CORE_MODES, 'jaccard')
  const [switched, setSwitched] = useState(false)
  const changeMode = (next: CoreMode): void => {
    setSwitched(true)
    setMode(next)
  }
  const info = pinned === null ? null : visitInfo(pinned)
  const pinnedLayer = info?.isCore ? info.physicalLayer : null
  return (
    <Card labelledBy="core-title" className="h-full">
      <CardHeader
        id="core-title"
        title={<Swap id={mode}>{TITLE[mode]}</Swap>}
        subtitle={<Swap id={mode}>{SUBTITLE[mode]}</Swap>}
        actions={
          <div data-testid="core-mode">
            <Segmented label="Measure by core layer" options={MODE_OPTIONS} value={mode} onChange={changeMode} />
          </div>
        }
      />
      <CardBody>
        <GuideBar tone="finding" label="Takeaway" swapKey={mode} className="mb-3">
          {TAKEAWAY[mode]}
        </GuideBar>
        <ModePane key={mode} replaces={switched}>
          {mode === 'jaccard' ? (
            <JaccardPanel layers={overview.core_layers_12} convergence={overview.global_convergence} pinnedLayer={pinnedLayer} entrance={!switched} />
          ) : (
            <MessagePanel layers={overview.core_layers_12} pinnedLayer={pinnedLayer} entrance={!switched} />
          )}
        </ModePane>
      </CardBody>
    </Card>
  )
}
