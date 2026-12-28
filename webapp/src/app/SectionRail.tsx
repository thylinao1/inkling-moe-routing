import { SectionLinks } from '../ui'

/**
 * The section list at the left of the page, shown from 1350px as on a Neuronpedia release page.
 * Below that width the same list sits under the view title. The column keeps its width while a
 * view loads, so the page does not shift when the list arrives.
 */
export function SectionRail() {
  return (
    <aside className="hidden w-[148px] shrink-0 min-[1350px]:block">
      <SectionLinks layout="rail" className="sticky top-[calc(var(--shell-top)+28px)]" />
    </aside>
  )
}
