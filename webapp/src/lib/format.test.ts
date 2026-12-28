import { describe, expect, test } from 'vitest'
import {
  domainLabel,
  expertTag,
  fmt,
  fmtCi,
  fmtCompact,
  fmtFraction,
  fmtInt,
  fmtLog10P,
  fmtP,
  fmtPct,
  fmtPp,
  fmtSci,
  fmtSigned,
  humanize,
  MISSING,
  neuronTag,
} from './format'

describe('fmt', () => {
  test('rounds to fixed decimals', () => {
    expect(fmt(0.48235, 3)).toBe('0.482')
    expect(fmt(4, 1)).toBe('4.0')
  })

  test('uses the true minus sign for negative values', () => {
    expect(fmt(-0.1402, 4)).toBe('\u22120.1402')
  })

  test('prints a value that rounds to zero without a sign', () => {
    expect(fmt(-0.0004, 2)).toBe('0.00')
    expect(fmt(-0, 1)).toBe('0.0')
    expect(fmt(-0.006, 2)).toBe('\u22120.01')
  })

  test('returns the missing marker for null, undefined and non-finite input', () => {
    expect(fmt(null)).toBe(MISSING)
    expect(fmt(undefined)).toBe(MISSING)
    expect(fmt(Number.NaN)).toBe(MISSING)
  })
})

describe('signed and percentage formats', () => {
  test('adds an explicit sign', () => {
    expect(fmtSigned(0.7245, 3)).toBe('+0.725')
    expect(fmtSigned(-0.3, 1)).toBe('\u22120.3')
    expect(fmtSigned(0.0001, 2)).toBe('0.00')
  })

  test('formats fractions as percentages and percentage points', () => {
    expect(fmtPct(0.634)).toBe('63.4%')
    expect(fmtPct(1, 0)).toBe('100%')
    expect(fmtPp(0.397)).toBe('+39.7 pp')
  })
})

describe('counts', () => {
  test('groups thousands', () => {
    expect(fmtInt(77069)).toBe('77,069')
  })

  test('abbreviates large magnitudes', () => {
    expect(fmtCompact(48 * 128 * 1152)).toBe('7.08M')
    expect(fmtCompact(77069)).toBe('77.1k')
    expect(fmtCompact(600)).toBe('600')
  })

  test('writes count over total', () => {
    expect(fmtFraction(45, 71)).toBe('45/71')
    expect(fmtFraction(null, 71)).toBe(MISSING)
  })
})

describe('p-values', () => {
  test('keeps plain decimals down to 0.001', () => {
    expect(fmtP(0.287)).toBe('0.287')
    expect(fmtP(0.001)).toBe('0.001')
  })

  test('switches to scientific notation below 0.001', () => {
    expect(fmtP(5.362e-93)).toBe('5.4e\u221293')
    expect(fmtSci(1.26e-8, 3)).toBe('1.26e\u22128')
    expect(fmtSci(0)).toBe('0')
  })

  test('reads a p-value from its base-10 logarithm', () => {
    expect(fmtLog10P(-3106.8)).toBe('1.6e\u22123107')
    expect(fmtLog10P(-300)).toBe('1.0e\u2212300')
    expect(fmtLog10P(-1)).toBe('0.100')
  })
})

describe('intervals and tags', () => {
  test('formats a confidence interval', () => {
    expect(fmtCi([0.4806, 0.4843])).toBe('[0.481, 0.484]')
    expect(fmtCi(null)).toBe(MISSING)
  })

  test('formats expert and neuron tags in the Neuronpedia convention', () => {
    expect(expertTag(53)).toBe('E53')
    expect(neuronTag(53, 773)).toBe('E53 · U773')
  })

  test('turns data keys into labels', () => {
    expect(humanize('multihop_reasoning')).toBe('Multihop reasoning')
    expect(domainLabel('math_symbolic')).toBe('Math')
    expect(domainLabel('something_new')).toBe('Something new')
  })
})
