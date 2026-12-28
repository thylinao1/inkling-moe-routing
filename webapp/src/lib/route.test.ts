import { describe, expect, test } from 'vitest'
import { formatHash, parseHash, patchParams, readEnumParam, readIntParam } from './route'

describe('parseHash', () => {
  test('reads the view and its params', () => {
    expect(parseHash('#/atlas?visit=35&expert=53')).toEqual({ view: 'atlas', params: { visit: '35', expert: '53' } })
  })

  test('falls back to the overview for an empty or unknown view', () => {
    expect(parseHash('').view).toBe('overview')
    expect(parseHash('#/nowhere?visit=3')).toEqual({ view: 'overview', params: { visit: '3' } })
  })

  test('drops empty values', () => {
    expect(parseHash('#/tokens?prompt=&layer=11').params).toEqual({ layer: '11' })
  })
})

describe('formatHash', () => {
  test('sorts keys so equal states give equal links', () => {
    expect(formatHash({ view: 'atlas', params: { visit: '35', expert: '53' } })).toBe('#/atlas?expert=53&visit=35')
  })

  test('omits the query when there are no params', () => {
    expect(formatHash({ view: 'refusal', params: {} })).toBe('#/refusal')
  })

  test('round-trips through parseHash', () => {
    const route = { view: 'tokens' as const, params: { prompt: 'code_000', token: '12' } }
    expect(parseHash(formatHash(route))).toEqual(route)
  })
})

describe('patchParams', () => {
  test('sets, replaces and removes keys without changing the input', () => {
    const before = { visit: '11', expert: '53' }
    const after = patchParams(before, { visit: 23, expert: null, panel: 'parity' })
    expect(after).toEqual({ visit: '23', panel: 'parity' })
    expect(before).toEqual({ visit: '11', expert: '53' })
  })
})

describe('param readers', () => {
  test('accept whole numbers inside the range', () => {
    expect(readIntParam('35', 0, 0, 47)).toBe(35)
  })

  test('fall back on missing, malformed or out-of-range input', () => {
    expect(readIntParam(undefined, 16, 0, 47)).toBe(16)
    expect(readIntParam('48', 16, 0, 47)).toBe(16)
    expect(readIntParam('3.5', 16, 0, 47)).toBe(16)
    expect(readIntParam('abc', 16, 0, 47)).toBe(16)
  })

  test('accept only listed enum values', () => {
    const modes = ['a', 'b'] as const
    expect(readEnumParam('b', modes, 'a')).toBe('b')
    expect(readEnumParam('c', modes, 'a')).toBe('a')
    expect(readEnumParam(undefined, modes, 'a')).toBe('a')
  })
})
