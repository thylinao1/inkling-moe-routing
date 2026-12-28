// Copies the verified JSON bundles from ../data/webapp_bundle and ../data/neuronpedia_moe_bundle
// into public/data so the app always serves the current verified analysis output.
import { copyFile, mkdir, readdir, stat, writeFile } from 'node:fs/promises'
import { dirname, join, resolve } from 'node:path'
import { fileURLToPath } from 'node:url'

const here = dirname(fileURLToPath(import.meta.url))
const legacySource = resolve(here, '../../data/webapp_bundle')
const moeSource = resolve(here, '../../data/neuronpedia_moe_bundle')
const target = resolve(here, '../public/data')
const moeTarget = join(target, 'moe')
const visitsTarget = join(moeTarget, 'visits')

const REQUIRED_LEGACY = [
  'loop_overview_48visits.json',
  'showcase_token_traces.json',
  'expert_atlas.json',
  'refusal_diffs.json',
  'parity_and_controls.json',
]

async function main() {
  const legacyNames = (await readdir(legacySource)).filter((name) => name.endsWith('.json'))
  const missingLegacy = REQUIRED_LEGACY.filter((name) => !legacyNames.includes(name))
  if (missingLegacy.length > 0) {
    throw new Error(`Legacy data bundle incomplete. Missing: ${missingLegacy.join(', ')}`)
  }
  await mkdir(target, { recursive: true })
  const files = []
  for (const name of legacyNames) {
    await copyFile(join(legacySource, name), join(target, name))
    const info = await stat(join(legacySource, name))
    files.push({ name, bytes: info.size, modified: info.mtime.toISOString() })
  }

  // Sync all-48 Neuronpedia MoE bundle (index + 48 lazy visit chunks)
  await mkdir(visitsTarget, { recursive: true })
  const moeIndexSrc = join(moeSource, 'moe_index_48v.json')
  await copyFile(moeIndexSrc, join(moeTarget, 'moe_index_48v.json'))
  const idxInfo = await stat(moeIndexSrc)
  let moeBytes = idxInfo.size

  const visitFiles = (await readdir(join(moeSource, 'visits'))).filter((n) => /^v\d\d\.json$/.test(n)).sort()
  if (visitFiles.length !== 48) {
    throw new Error(`Expected 48 visit chunks in ${moeSource}/visits, found ${visitFiles.length}`)
  }
  for (const vf of visitFiles) {
    const src = join(moeSource, 'visits', vf)
    await copyFile(src, join(visitsTarget, vf))
    moeBytes += (await stat(src)).size
  }

  await writeFile(
    join(target, 'manifest.json'),
    `${JSON.stringify({ files, moe_bundle: { index_bytes: idxInfo.size, visit_chunks: visitFiles.length, total_bytes: moeBytes } }, null, 2)}\n`,
  )
  const legacyMb = files.reduce((sum, file) => sum + file.bytes, 0) / 1e6
  console.log(
    `sync-data: copied ${files.length} legacy bundles (${legacyMb.toFixed(2)} MB) + MoE 48v bundle (${(moeBytes / 1e6).toFixed(2)} MB, 48 chunks)`,
  )
}

main().catch((error) => {
  console.error(`sync-data failed: ${error.message}`)
  process.exit(1)
})
