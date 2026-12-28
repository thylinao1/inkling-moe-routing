export interface DiffSegment {
  text: string
  /** True for words that are not aligned with a word of the baseline text. */
  changed: boolean
}

export interface WordDiff {
  /** The text in order. Joining the segments gives the input back unchanged. */
  segments: DiffSegment[]
  changedWords: number
  totalWords: number
}

function words(text: string): string[] {
  return text.match(/\S+/g) ?? []
}

/** Marks which entries of `next` belong to a longest common subsequence with `base`. */
function commonWords(base: readonly string[], next: readonly string[]): boolean[] {
  const width = next.length + 1
  // lengths[i * width + j] is the LCS length of base from i on and next from j on.
  const lengths = new Uint32Array((base.length + 1) * width)
  for (let i = base.length - 1; i >= 0; i -= 1) {
    for (let j = next.length - 1; j >= 0; j -= 1) {
      lengths[i * width + j] =
        base[i] === next[j]
          ? lengths[(i + 1) * width + j + 1] + 1
          : Math.max(lengths[(i + 1) * width + j], lengths[i * width + j + 1])
    }
  }
  const common = next.map(() => false)
  let i = 0
  let j = 0
  while (i < base.length && j < next.length) {
    if (base[i] === next[j]) {
      common[j] = true
      i += 1
      j += 1
    } else if (lengths[(i + 1) * width + j] >= lengths[i * width + j + 1]) {
      i += 1
    } else {
      j += 1
    }
  }
  return common
}

/**
 * Word-level diff of `next` against `base`, on whitespace-separated words. Whitespace between two
 * changed words counts as changed, so neighbouring changes read as one highlighted run.
 */
export function wordDiff(base: string, next: string): WordDiff {
  const common = commonWords(words(base), words(next))
  const segments: DiffSegment[] = []
  let index = 0
  for (const token of next.match(/\s+|\S+/g) ?? []) {
    const isSpace = /^\s/.test(token)
    const changed = isSpace ? index > 0 && index < common.length && !common[index - 1] && !common[index] : !common[index]
    if (!isSpace) index += 1
    const last = segments.at(-1)
    if (last && last.changed === changed) segments[segments.length - 1] = { text: last.text + token, changed }
    else segments.push({ text: token, changed })
  }
  return { segments, changedWords: common.filter((isCommon) => !isCommon).length, totalWords: common.length }
}
