// Lazy-loading data hooks for the Inkling 2 Mini MoE static bundle.
// Mirrors upstream Neuronpedia's `useMoeNeuronInfo` + lazy `LoopedAttentionVisualizer` pattern:
// - `useMoeIndex` fetches `moe_index_48v.json` once (~750 KB, cached in memory).
// - `useMoeVisitDetail` fetches `visits/v{00..47}.json` on demand (~45 KB per visit, cached in memory).

import { useEffect, useState } from 'react'
import type { MoeIndex48v, MoeVisitDetail } from './types'

const indexCache = new Map<string, Promise<MoeIndex48v>>()
const visitCache = new Map<string, Promise<MoeVisitDetail>>()

function trimSlash(url: string): string {
  return url.replace(/\/+$/, '')
}

export function fetchMoeIndex(baseUrl: string): Promise<MoeIndex48v> {
  const url = `${trimSlash(baseUrl)}/moe_index_48v.json`
  let pending = indexCache.get(url)
  if (!pending) {
    pending = fetch(url).then(async (res) => {
      if (!res.ok) throw new Error(`Could not load ${url} (HTTP ${res.status})`)
      return (await res.json()) as MoeIndex48v
    })
    pending.catch(() => indexCache.delete(url))
    indexCache.set(url, pending)
  }
  return pending
}

export function fetchMoeVisitDetail(baseUrl: string, visit: number): Promise<MoeVisitDetail> {
  const pad = String(visit).padStart(2, '0')
  const url = `${trimSlash(baseUrl)}/visits/v${pad}.json`
  let pending = visitCache.get(url)
  if (!pending) {
    pending = fetch(url).then(async (res) => {
      if (!res.ok) throw new Error(`Could not load ${url} (HTTP ${res.status})`)
      return (await res.json()) as MoeVisitDetail
    })
    pending.catch(() => visitCache.delete(url))
    visitCache.set(url, pending)
  }
  return pending
}

export function useMoeIndex(baseUrl: string): {
  index: MoeIndex48v | null
  loading: boolean
  error: string | null
} {
  const [state, setState] = useState<{ index: MoeIndex48v | null; loading: boolean; error: string | null }>({
    index: null,
    loading: true,
    error: null,
  })

  useEffect(() => {
    let active = true
    setState((prev) => ({ ...prev, loading: true, error: null }))
    fetchMoeIndex(baseUrl)
      .then((index) => {
        if (active) setState({ index, loading: false, error: null })
      })
      .catch((err: unknown) => {
        if (active) {
          setState({
            index: null,
            loading: false,
            error: err instanceof Error ? err.message : 'Failed to load MoE index',
          })
        }
      })
    return () => {
      active = false
    }
  }, [baseUrl])

  return state
}

export function useMoeVisitDetail(
  baseUrl: string | null,
  visit: number | null,
): {
  detail: MoeVisitDetail | null
  loading: boolean
  error: string | null
} {
  const [result, setResult] = useState<{
    key: string
    detail: MoeVisitDetail | null
    error: string | null
  } | null>(null)

  const targetKey = baseUrl && visit !== null ? `${trimSlash(baseUrl)}:${visit}` : null

  useEffect(() => {
    if (!baseUrl || visit === null || !targetKey) return
    let active = true
    fetchMoeVisitDetail(baseUrl, visit)
      .then((detail) => {
        if (active) setResult({ key: targetKey, detail, error: null })
      })
      .catch((err: unknown) => {
        if (active) {
          setResult({
            key: targetKey,
            detail: null,
            error: err instanceof Error ? err.message : 'Failed to load visit routing data',
          })
        }
      })
    return () => {
      active = false
    }
  }, [baseUrl, visit, targetKey])

  if (!targetKey) return { detail: null, loading: false, error: null }
  if (!result || result.key !== targetKey) return { detail: null, loading: true, error: null }
  return { detail: result.detail, loading: false, error: result.error }
}
