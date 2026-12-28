import { describe, expect, test } from 'vitest'
import { clipFor, insetWithin, pickActiveSection, staggerDelay } from './motion'

describe('staggerDelay', () => {
  test('gives no delay to the first item', () => {
    expect(staggerDelay(0)).toBe(0)
  })

  test('grows by the step for each item', () => {
    expect(staggerDelay(1)).toBe(55)
    expect(staggerDelay(3, 40)).toBe(120)
  })

  test('stops at the cap so a long list does not keep the reader waiting', () => {
    expect(staggerDelay(50)).toBe(330)
    expect(staggerDelay(50, 10, 200)).toBe(200)
  })

  test('treats a negative or invalid index as the first item', () => {
    expect(staggerDelay(-2)).toBe(0)
    expect(staggerDelay(Number.NaN)).toBe(0)
  })
})

describe('pickActiveSection', () => {
  test('returns -1 when there are no sections', () => {
    expect(pickActiveSection([], 100)).toBe(-1)
  })

  test('is the first section while every section is still below the line', () => {
    expect(pickActiveSection([300, 900, 1500], 120)).toBe(0)
  })

  test('is the last section whose top has passed the line', () => {
    expect(pickActiveSection([-800, 40, 700], 120)).toBe(1)
    expect(pickActiveSection([-1400, -600, 110], 120)).toBe(2)
  })

  test('counts a section whose top sits exactly on the line', () => {
    expect(pickActiveSection([-500, 120, 800], 120)).toBe(1)
  })

  test('is the last section at the end of the page even if its top never reaches the line', () => {
    expect(pickActiveSection([-900, -200, 400], 120, true)).toBe(2)
  })
})

describe('insetWithin', () => {
  test('measures an inner box as insets from the outer edges', () => {
    const outer = { left: 100, top: 50, right: 500, bottom: 90 }
    const inner = { left: 180, top: 54, right: 260, bottom: 86 }
    expect(insetWithin(outer, inner)).toEqual({ left: 80, top: 4, right: 240, bottom: 4 })
  })

  test('never returns a negative inset for a box that sticks out', () => {
    const outer = { left: 100, top: 50, right: 500, bottom: 90 }
    const inner = { left: 90, top: 40, right: 510, bottom: 100 }
    expect(insetWithin(outer, inner)).toEqual({ left: 0, top: 0, right: 0, bottom: 0 })
  })
})

describe('clipFor', () => {
  test('clips everything away before a box is known', () => {
    expect(clipFor(null)).toBe('inset(50%)')
  })

  test('writes the insets in clip-path order: top, right, bottom, left', () => {
    expect(clipFor({ left: 80, top: 4, right: 240, bottom: 6 }, 6)).toBe('inset(4px 240px 6px 80px round 6px)')
  })

  test('rounds to hundredths of a pixel and accepts a radius string', () => {
    expect(clipFor({ left: 1.23456, top: 0, right: 2.5, bottom: 0 }, '50%')).toBe('inset(0px 2.5px 0px 1.23px round 50%)')
  })
})
