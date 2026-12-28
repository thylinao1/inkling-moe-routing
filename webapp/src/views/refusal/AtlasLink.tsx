import type { MouseEvent, ReactNode } from 'react'
import { hrefFor } from '../../app/router'
import { goToView } from '../../app/transition'
import { cx } from '../../ui'

interface AtlasLinkProps {
  visit: number
  expert: number
  children: ReactNode
  className?: string
  ariaLabel?: string
}

/** In-app link to one expert in the atlas. Modified clicks keep the browser behaviour. */
export function AtlasLink({ visit, expert, children, className, ariaLabel }: AtlasLinkProps) {
  const onClick = (event: MouseEvent<HTMLAnchorElement>): void => {
    if (event.button !== 0 || event.metaKey || event.ctrlKey || event.shiftKey || event.altKey) return
    event.preventDefault()
    goToView('atlas', { params: { visit, expert }, instant: event.detail === 0 })
  }
  return (
    <a
      href={hrefFor('atlas', { visit, expert })}
      onClick={onClick}
      aria-label={ariaLabel}
      className={cx('tx text-sky-700 underline-offset-2 hover:text-sky-800 hover:underline', className)}
    >
      {children}
    </a>
  )
}
