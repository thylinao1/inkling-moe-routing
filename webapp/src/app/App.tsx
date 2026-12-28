import { Suspense, useCallback, useEffect } from 'react'
import { Drawer, SectionsProvider, Skeleton, ViewSkeleton } from '../ui'
import { ContextBand } from './ContextBand'
import { setParams, useRoute } from './router'
import { SectionRail } from './SectionRail'
import { TopNav } from './TopNav'
import { ViewBoundary } from './ViewBoundary'
import { useViewLinks } from './links'
import { PARITY_PANEL, ParityPanel, VIEWS } from './views'

const APP_NAME = 'Inkling 2 Mini · MoE Routing Explorer'

export default function App() {
  const route = useRoute()
  const entry = VIEWS.find((candidate) => candidate.id === route.view) ?? VIEWS[0]
  const View = entry.component
  const panelOpen = route.params.panel === PARITY_PANEL

  const openPanel = useCallback(() => setParams({ panel: PARITY_PANEL }), [])
  const closePanel = useCallback(() => setParams({ panel: null }), [])
  useViewLinks()

  useEffect(() => {
    document.title = `${entry.label} · ${APP_NAME}`
  }, [entry.label])

  return (
    <SectionsProvider>
      <div className="flex min-h-screen flex-col">
        <a
          href="#main"
          onClick={(event) => {
            event.preventDefault()
            document.getElementById('main')?.focus()
          }}
          className="sr-only focus:not-sr-only focus:fixed focus:top-2 focus:left-2 focus:z-50 focus:rounded-md focus:bg-white focus:px-3 focus:py-2 focus:text-xs focus:font-medium focus:text-sky-700 focus:ring-1 focus:ring-slate-200"
        >
          Skip to content
        </a>
        <header className="shell-bar fixed inset-x-0 top-0 z-30">
          <TopNav view={entry.id} panelOpen={panelOpen} onOpenPanel={openPanel} />
          <ContextBand view={entry} />
        </header>
        <div className="mx-auto flex w-full max-w-[1640px] flex-1 gap-5 px-5 pt-(--shell-top)">
          <SectionRail />
          <main id="main" tabIndex={-1} data-view={entry.id} className="min-w-0 flex-1 pt-7 pb-20 outline-none">
            <ViewBoundary key={entry.id}>
              <Suspense fallback={<ViewSkeleton />}>
                <View />
              </Suspense>
            </ViewBoundary>
          </main>
        </div>
        <Drawer
          open={panelOpen}
          onClose={closePanel}
          title="Parity & Caveats"
          subtitle="How the routing numbers were checked, and what they do not show."
        >
          <ViewBoundary>
            <Suspense fallback={<Skeleton className="h-64 w-full" />}>
              <ParityPanel />
            </Suspense>
          </ViewBoundary>
        </Drawer>
      </div>
    </SectionsProvider>
  )
}
