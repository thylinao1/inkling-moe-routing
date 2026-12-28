import { describe, expect, it } from 'vitest'
import { wordDiff } from './wordDiff'

describe('wordDiff', () => {
  it('marks nothing when the texts are equal', () => {
    expect(wordDiff('a b c', 'a b c')).toEqual({ segments: [{ text: 'a b c', changed: false }], changedWords: 0, totalWords: 3 })
  })

  it('marks words that are not in the baseline and joins neighbouring changes', () => {
    expect(wordDiff('I can’t help with that', 'I’m not going to help with that')).toEqual({
      segments: [
        { text: 'I’m not going to', changed: true },
        { text: ' help with that', changed: false },
      ],
      changedWords: 4,
      totalWords: 7,
    })
  })

  it('keeps whitespace and line breaks unchanged', () => {
    const next = 'one\n\n- two  three\n'
    const joined = wordDiff('one two', next)
      .segments.map((segment) => segment.text)
      .join('')
    expect(joined).toBe(next)
  })

  it('handles empty texts', () => {
    expect(wordDiff('a b', '')).toEqual({ segments: [], changedWords: 0, totalWords: 0 })
    expect(wordDiff('', 'a b')).toEqual({ segments: [{ text: 'a b', changed: true }], changedWords: 2, totalWords: 2 })
  })
})
