// Copies the verified JSON bundles from ../data/webapp_bundle into public/data so the app
// always serves the current analysis output. Runs before `dev` and `build`.
import { copyFile, mkdir, readdir, stat, writeFile } from 'node:fs/promises'
import { dirname, join, resolve } from 'node:path'
import { fileURLToPath } from 'node:url'

const here = dirname(fileURLToPath(import.meta.url))
const source = resolve(here, '../../data/webapp_bundle')
const target = resolve(here, '../public/data')

const REQUIRED = [
  'loop_overview_48visits.json',
  'showcase_token_traces.json',
  'expert_atlas.json',
  'refusal_diffs.json',
  'parity_and_controls.json',
]

async function main() {
  let names
  try {
    names = (await readdir(source)).filter((name) => name.endsWith('.json'))
  } catch (error) {
    throw new Error(`Cannot read the data bundle directory ${source}: ${error.message}`)
  }
  const missing = REQUIRED.filter((name) => !names.includes(name))
  if (missing.length > 0) {
    throw new Error(`Data bundle is incomplete. Missing: ${missing.join(', ')}`)
  }
  await mkdir(target, { recursive: true })
  const files = []
  for (const name of names) {
    await copyFile(join(source, name), join(target, name))
    const info = await stat(join(source, name))
    files.push({ name, bytes: info.size, modified: info.mtime.toISOString() })
  }
  await writeFile(join(target, 'manifest.json'), `${JSON.stringify({ files }, null, 2)}\n`)
  const totalMb = files.reduce((sum, file) => sum + file.bytes, 0) / 1e6
  console.log(`sync-data: copied ${files.length} bundles (${totalMb.toFixed(2)} MB) into public/data`)
}

main().catch((error) => {
  console.error(`sync-data failed: ${error.message}`)
  process.exit(1)
})
