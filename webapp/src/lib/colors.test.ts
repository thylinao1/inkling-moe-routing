import { describe, expect, test } from 'vitest'
import { median, mix, normalize, passColor, PASS, SCORE_FULL_COLOR_DISTANCE, scoreColor, tint, visitColor } from './colors'

describe('mix', () => {
  test('returns the end colours at 0 and 1', () => {
    expect(mix('#ffffff', '#000000', 0)).toBe('rgb(255, 255, 255)')
    expect(mix('#ffffff', '#000000', 1)).toBe('rgb(0, 0, 0)')
  })

  test('clamps the amount', () => {
    expect(mix('#ffffff', '#000000', 4)).toBe('rgb(0, 0, 0)')
    expect(tint('#0284c7', -1)).toBe('rgb(255, 255, 255)')
  })
})

describe('scoreColor', () => {
  test('is white at the median', () => {
    expect(scoreColor(0.4, 0.4)).toBe('rgb(255, 255, 255)')
  })

  test('reaches full emerald one colour distance above the median', () => {
    expect(scoreColor(0.4 + SCORE_FULL_COLOR_DISTANCE, 0.4)).toBe('rgb(110, 231, 183)')
    expect(scoreColor(0.9, 0.4)).toBe('rgb(110, 231, 183)')
  })

  test('reaches full rose one colour distance below the median', () => {
    expect(scoreColor(0.4 - SCORE_FULL_COLOR_DISTANCE, 0.4)).toBe('rgb(253, 164, 175)')
  })
})

describe('median', () => {
  test('handles odd and even counts', () => {
    expect(median([3, 1, 2])).toBe(2)
    expect(median([4, 1, 3, 2])).toBe(2.5)
  })

  test('is NaN for an empty list', () => {
    expect(Number.isNaN(median([]))).toBe(true)
  })
})

describe('normalize', () => {
  test('maps the range to 0..1 and clamps outside it', () => {
    expect(normalize(5, 0, 10)).toBe(0.5)
    expect(normalize(-2, 0, 10)).toBe(0)
    expect(normalize(20, 0, 10)).toBe(1)
  })

  test('returns 0 for an empty range', () => {
    expect(normalize(5, 3, 3)).toBe(0)
  })
})

describe('pass colours', () => {
  test('follow the stage of a visit', () => {
    expect(visitColor(2)).toBe(PASS[0])
    expect(visitColor(11)).toBe(PASS[1])
    expect(visitColor(23)).toBe(PASS[2])
    expect(visitColor(35)).toBe(PASS[3])
    expect(visitColor(45)).toBe(PASS[0])
  })

  test('fall back to the neutral colour for an unknown pass', () => {
    expect(passColor(7)).toBe(PASS[0])
  })
})
