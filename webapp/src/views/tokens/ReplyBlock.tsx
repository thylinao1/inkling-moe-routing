import { useId, useLayoutEffect, useRef, useState } from 'react'
import { useMeasure } from '../../charts'
import { fmtInt } from '../../lib/format'
import { Button, cx } from '../../ui'

/** The generated reply, cut to three lines until it is expanded. Short replies have no toggle. */
export function ReplyBlock({ text }: { text: string }) {
  const id = useId()
  const textRef = useRef<HTMLParagraphElement>(null)
  const [measureRef, width] = useMeasure<HTMLDivElement>()
  const [open, setOpen] = useState(false)
  const [clipped, setClipped] = useState(false)

  useLayoutEffect(() => {
    const node = textRef.current
    // An expanded paragraph never overflows, so the last clamped measurement is kept.
    if (!node || open) return
    setClipped(node.scrollHeight > node.clientHeight + 1)
  }, [open, text, width])

  const action = open ? 'Show less' : 'Show more'
  return (
    <div ref={measureRef} className="mt-auto border-t border-slate-200 bg-slate-50 px-3 pt-1.5 pb-2.5">
      <div className="flex min-h-6 items-center gap-2">
        <span className="text-mini font-bold tracking-[0.02em] text-slate-500 uppercase">Reply</span>
        <span className="text-mini text-slate-500">
          <span className="num">{fmtInt(text.length)}</span> characters stored
        </span>
        {clipped ? (
          <Button tone="quiet" size="sm" className="-mr-2 ml-auto" ariaExpanded={open} ariaControls={id} ariaLabel={`${action} of the reply`} onClick={() => setOpen((value) => !value)}>
            {action}
          </Button>
        ) : null}
      </div>
      <p ref={textRef} id={id} className={cx('text-xs leading-5! whitespace-pre-wrap text-slate-700', !open && 'line-clamp-3')}>
        {text === '' ? 'n/a' : text}
      </p>
    </div>
  )
}
