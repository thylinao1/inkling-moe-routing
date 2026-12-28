// Visual and functional gate for the built app.
// Serves dist/ with `vite preview`, opens every view and the parity drawer in the system Chrome
// at 1440x900 and 1280x800, exercises the main interactions, and fails on: console errors, page
// errors, failed requests, horizontal overflow, overlapping chart labels, or a broken interaction.
// Screenshots and a JSON report go to .verify/.
// Usage: node scripts/verify.mjs [--crops] [--only=overview,tokens,atlas,refusal,parity,faults,motion]
import { spawn } from 'node:child_process'
import { mkdir, readFile, writeFile } from 'node:fs/promises'
import net from 'node:net'
import { dirname, join, resolve } from 'node:path'
import { fileURLToPath } from 'node:url'
import { chromium } from 'playwright-core'

const root = resolve(dirname(fileURLToPath(import.meta.url)), '..')
const outDir = join(root, '.verify')
const PORT = 4183
const BASE = `http://localhost:${PORT}/`
const VIEWPORTS = [
  { width: 1440, height: 900 },
  { width: 1280, height: 800 },
]
const args = process.argv.slice(2)
const wantCrops = args.includes('--crops')
const onlyArg = args.find((arg) => arg.startsWith('--only='))
const only = onlyArg ? new Set(onlyArg.slice(7).split(',')) : null
const wants = (name) => !only || only.has(name)

const MINUS = '\u2212'
const signed = (value, digits) => (value < 0 ? MINUS : '+') + Math.abs(value).toFixed(digits)
const NEURONPEDIA = /^https:\/\/www\.neuronpedia\.org\/inkling-2-mini\/(\d+)\/(\d+)$/
const UNITS_PER_EXPERT = 1152

const failures = []
const warnings = []
const notes = []
const fail = (scope, message) => failures.push(`[${scope}] ${message}`)
const warn = (scope, message) => warnings.push(`[${scope}] ${message}`)
const note = (scope, message) => notes.push(`[${scope}] ${message}`)

async function readBundle(name) {
  return JSON.parse(await readFile(join(root, 'public', 'data', name), 'utf8'))
}

function portOpen(port) {
  return new Promise((done) => {
    const socket = net.connect(port, 'localhost')
    socket.once('connect', () => {
      socket.destroy()
      done(true)
    })
    socket.once('error', () => done(false))
  })
}

async function startPreview() {
  if (await portOpen(PORT)) return null
  const child = spawn('npx', ['vite', 'preview', '--port', String(PORT), '--strictPort'], { cwd: root, stdio: 'ignore' })
  for (let attempt = 0; attempt < 60; attempt += 1) {
    if (await portOpen(PORT)) return child
    await new Promise((done) => setTimeout(done, 250))
  }
  child.kill()
  throw new Error(`preview server did not start on port ${PORT}`)
}

/** Page-side audit: overflow, overlapping labels, and stray values in interface text. */
function auditInPage() {
  const result = { overflow: 0, offscreen: [], svgOverlaps: [], htmlOverlaps: [], seeThrough: [], stray: [], copy: [], fills: [] }
  const doc = document.documentElement
  result.overflow = doc.scrollWidth - doc.clientWidth

  const visible = (element) => {
    const style = getComputedStyle(element)
    return style.visibility !== 'hidden' && style.display !== 'none' && Number(style.opacity) > 0.05
  }
  const clipRect = (element, rect) => {
    let box = { left: rect.left, top: rect.top, right: rect.right, bottom: rect.bottom }
    for (let node = element; node && node !== document.body; node = node.parentElement) {
      const style = getComputedStyle(node)
      if (Number(style.opacity) <= 0.05 || style.visibility === 'hidden') return null
      const clipsX = style.overflowX !== 'visible'
      const clipsY = style.overflowY !== 'visible'
      if (!clipsX && !clipsY) continue
      const outer = node.getBoundingClientRect()
      box = {
        left: clipsX ? Math.max(box.left, outer.left) : box.left,
        right: clipsX ? Math.min(box.right, outer.right) : box.right,
        top: clipsY ? Math.max(box.top, outer.top) : box.top,
        bottom: clipsY ? Math.min(box.bottom, outer.bottom) : box.bottom,
      }
      if (box.right - box.left < 1 || box.bottom - box.top < 1) return null
    }
    return box
  }
  const overlap = (a, b) => ({
    x: Math.min(a.right, b.right) - Math.max(a.left, b.left),
    y: Math.min(a.bottom, b.bottom) - Math.max(a.top, b.top),
  })
  const label = (element) => (element.textContent ?? '').replace(/\s+/g, ' ').trim().slice(0, 40)
  const where = (element) => element.closest('[data-testid]')?.getAttribute('data-testid') ?? 'page'

  // 1. Elements that stick out of the page on the right.
  for (const element of document.querySelectorAll('main *, header *')) {
    const rect = element.getBoundingClientRect()
    if (rect.width === 0 || rect.right <= window.innerWidth + 1 || !visible(element)) continue
    const clipped = clipRect(element, rect)
    if (clipped && clipped.right > window.innerWidth + 1 && result.offscreen.length < 6) {
      result.offscreen.push(`${element.tagName.toLowerCase()} in ${where(element)}: "${label(element)}" right=${Math.round(rect.right)}`)
    }
  }

  // 2. Overlapping text inside one svg.
  for (const svg of document.querySelectorAll('svg')) {
    const texts = [...svg.querySelectorAll('text')]
      .filter((text) => label(text) !== '' && visible(text))
      .map((text) => ({ text, rect: clipRect(text, text.getBoundingClientRect()) }))
      .filter((entry) => entry.rect && entry.rect.right - entry.rect.left > 0)
    for (let i = 0; i < texts.length; i += 1) {
      for (let j = i + 1; j < texts.length; j += 1) {
        const hit = overlap(texts[i].rect, texts[j].rect)
        if (hit.x > 1.5 && hit.y > 2.5 && result.svgOverlaps.length < 12) {
          result.svgOverlaps.push(`${where(svg)}: "${label(texts[i].text)}" over "${label(texts[j].text)}" (${hit.x.toFixed(1)} x ${hit.y.toFixed(1)} px)`)
        }
      }
    }
  }

  // 3. Overlapping leaf text boxes anywhere on the page (line boxes, clipped to their scrollers).
  const leaves = []
  const layerIds = new Map()
  const layerId = (element) => {
    if (!layerIds.has(element)) layerIds.set(element, layerIds.size)
    return layerIds.get(element)
  }
  const stickyOf = (element) => {
    for (let node = element; node && node !== document.body; node = node.parentElement) {
      const position = getComputedStyle(node).position
      if (position === 'sticky' || position === 'fixed') return node
    }
    return null
  }
  /** Nearest scrolling ancestor that is not the page itself, or null. */
  const scrollerOf = (element) => {
    for (let node = element.parentElement; node && node !== document.body; node = node.parentElement) {
      if (/(auto|scroll)/.test(getComputedStyle(node).overflowY) && node.scrollHeight > node.clientHeight + 1) return node
    }
    return null
  }
  const isOpaque = (element) => {
    const color = getComputedStyle(element).backgroundColor
    if (color === 'transparent') return false
    const alpha = /rgba\([^)]*,\s*([\d.]+)\s*\)$/.exec(color) ?? /\/\s*([\d.]+)\s*\)$/.exec(color)
    return alpha ? Number(alpha[1]) >= 1 : true
  }
  const dialogOpen = document.querySelector('[role="dialog"]') !== null
  const appHeader = document.querySelector('header')
  const walker = document.createTreeWalker(document.body, NodeFilter.SHOW_TEXT)
  const seen = new Set()
  for (let node = walker.nextNode(); node; node = walker.nextNode()) {
    const parent = node.parentElement
    if (!parent || seen.has(parent) || (node.textContent ?? '').trim() === '') continue
    // The selection layer repeats the labels of its group on purpose, exactly over the originals.
    if (parent.closest('svg, [role="tooltip"], [role="status"], script, style, title, .slide-fill')) continue
    seen.add(parent)
    if (!visible(parent) || parent.closest('.sr-only')) continue
    // Text is compared within one layer only. A sticky element paints over what scrolls under it,
    // so its text and the scrolled text never show at the same time (opacity is checked below).
    const pinned = stickyOf(parent)
    const layer = parent.closest('[role="dialog"]')
      ? 'dialog'
      : appHeader?.contains(parent)
        ? 'header'
        : pinned
          ? `sticky:${layerId(pinned.closest('table') ?? pinned)}`
          : 'page'
    if (pinned && scrollerOf(pinned) && !isOpaque(pinned) && result.seeThrough.length < 4) result.seeThrough.push(where(pinned))
    if (dialogOpen && layer !== 'dialog') continue
    const range = document.createRange()
    range.selectNodeContents(node)
    for (const rect of range.getClientRects()) {
      const clipped = clipRect(parent, rect)
      if (clipped) leaves.push({ element: parent, rect: clipped, layer })
    }
  }
  for (let i = 0; i < leaves.length; i += 1) {
    for (let j = i + 1; j < leaves.length; j += 1) {
      const a = leaves[i]
      const b = leaves[j]
      if (a.layer !== b.layer || a.element === b.element || a.element.contains(b.element) || b.element.contains(a.element)) continue
      const hit = overlap(a.rect, b.rect)
      const minHeight = Math.min(a.rect.bottom - a.rect.top, b.rect.bottom - b.rect.top)
      if (hit.x > 2 && hit.y > Math.max(4, minHeight * 0.45) && result.htmlOverlaps.length < 12) {
        result.htmlOverlaps.push(`${where(a.element)}: "${label(a.element)}" over "${label(b.element)}" (${hit.x.toFixed(1)} x ${hit.y.toFixed(1)} px)`)
      }
    }
  }

  // 3b. Every copy in a selection layer has to sit exactly on the item it repeats.
  for (const fill of document.querySelectorAll('.slide-fill')) {
    const group = fill.parentElement?.parentElement
    if (!group || fill.getClientRects().length === 0) continue
    const items = [...group.querySelectorAll('button, a')].filter((item) => !fill.contains(item))
    const copies = [...fill.children]
    if (items.length !== copies.length) {
      result.fills.push(`${where(group)}: ${items.length} items, ${copies.length} copies`)
      continue
    }
    for (let index = 0; index < items.length; index += 1) {
      const a = items[index].getBoundingClientRect()
      const b = copies[index].getBoundingClientRect()
      const off = Math.max(Math.abs(a.left - b.left), Math.abs(a.top - b.top), Math.abs(a.right - b.right), Math.abs(a.bottom - b.bottom))
      if (off > 0.75) {
        result.fills.push(`${where(group)}: "${label(items[index])}" is ${off.toFixed(1)}px away from its copy`)
        break
      }
    }
  }

  // 4. Stray values and copy rules in interface text. Regions that show model or corpus text
  // unchanged are left out.
  const clone = document.body.cloneNode(true)
  const dataRegions = '[data-testid="token-chip"], [data-testid="diff-column"], [data-testid="diff-prompt"], [data-raw], pre, svg title'
  for (const region of clone.querySelectorAll(dataRegions)) region.remove()
  const text = clone.textContent ?? ''
  for (const pattern of [/\bNaN\b/, /\bundefined\b/, /\[object Object\]/, /\bInfinity\b/, /(?<!above |the |cross-expert |a )\bnull\b(?! \+| mean| coherence| of|\.|,| is| \(| SD| band)/]) {
    const match = text.match(pattern)
    if (match) result.stray.push(`"${match[0]}" near "${text.slice(Math.max(0, match.index - 40), match.index + 30).replace(/\s+/g, ' ')}"`)
  }
  const banned = /\b(sharp|striking|remarkable|compelling|groundbreaking|transformative|comprehensive|crucial|vital|dramatically|massively|deeply|novel|completely)\b/i
  for (const element of clone.querySelectorAll('h1, h2, h3, h4, th, legend, figcaption, label, [role="radio"], dt')) {
    const value = (element.textContent ?? '').trim()
    if (/[\u2013\u2014]/.test(value) || /[A-Za-z]!/.test(value) || banned.test(value)) result.copy.push(`${element.tagName.toLowerCase()}: "${value.slice(0, 80)}"`)
  }
  return result
}

async function audit(page, scope) {
  await page.evaluate(() => document.fonts.ready)
  await page.waitForTimeout(250)
  const result = await page.evaluate(auditInPage)
  if (result.overflow > 1) fail(scope, `horizontal overflow of ${result.overflow}px`)
  for (const item of result.offscreen) fail(scope, `element beyond the right edge: ${item}`)
  for (const item of result.svgOverlaps) fail(scope, `overlapping chart labels: ${item}`)
  for (const item of result.htmlOverlaps) warn(scope, `overlapping text boxes: ${item}`)
  for (const item of new Set(result.seeThrough)) fail(scope, `sticky element without an opaque background lets scrolled text show through: ${item}`)
  for (const item of new Set(result.fills)) fail(scope, `selection layer out of line with its group: ${item}`)
  for (const item of result.stray) warn(scope, `stray value in interface text: ${item}`)
  for (const item of result.copy) fail(scope, `copy rule broken in rendered text: ${item}`)
}

function watch(page, scope, { expectFailures = false } = {}) {
  page.on('console', (message) => {
    if (message.type() === 'error' && !expectFailures) fail(scope, `console error: ${message.text().slice(0, 300)}`)
    if (message.type() === 'warning' && /react|key|hydrat/i.test(message.text())) warn(scope, `console warning: ${message.text().slice(0, 200)}`)
  })
  page.on('pageerror', (error) => fail(scope, `page error: ${error.message.slice(0, 300)}`))
  page.on('requestfailed', (request) => {
    if (!expectFailures) fail(scope, `request failed: ${request.url()}`)
  })
  page.on('response', (response) => {
    if (response.status() >= 400 && !expectFailures) fail(scope, `HTTP ${response.status()}: ${response.url()}`)
  })
}

const hashParams = (page) => {
  const hash = new URL(page.url()).hash
  const query = hash.includes('?') ? hash.slice(hash.indexOf('?') + 1) : ''
  return new URLSearchParams(query)
}

async function open(context, scope, route, readySelectors, options) {
  const page = await context.newPage()
  watch(page, scope, options)
  await page.goto(`${BASE}#/${route}`, { waitUntil: 'load' })
  for (const selector of readySelectors) {
    try {
      await page.waitForSelector(selector, { timeout: 15000 })
    } catch {
      fail(scope, `not rendered within 15 s: ${selector}`)
    }
  }
  await page.waitForLoadState('networkidle').catch(() => {})
  return page
}

async function step(scope, name, action) {
  try {
    await action()
  } catch (error) {
    fail(scope, `${name}: ${String(error.message ?? error).split('\n')[0].slice(0, 260)}`)
  }
}

function expect(scope, condition, message) {
  if (!condition) fail(scope, message)
}

async function count(page, selector) {
  return page.locator(selector).count()
}

// Full-page shots enlarge the viewport to the page height first: Chrome's own full-page capture
// leaves parts of long pages unpainted at device scale factor 2.
async function shot(page, name, { full = true } = {}) {
  const path = join(outDir, `${name}.png`)
  if (!full) {
    await page.screenshot({ path })
    return
  }
  const viewport = page.viewportSize()
  const height = await page.evaluate(() => document.documentElement.scrollHeight)
  await page.setViewportSize({ width: viewport.width, height })
  await page.waitForTimeout(250)
  await page.screenshot({ path })
  await page.setViewportSize(viewport)
  await page.waitForTimeout(150)
}

async function crops(page, view, width, testids) {
  if (!wantCrops) return
  for (const testid of testids) {
    const target = page.locator(`[data-testid="${testid}"]`).first()
    if ((await target.count()) === 0) continue
    await target.screenshot({ path: join(outDir, 'crops', `${view}-${testid}-${width}.png`) }).catch(() => {})
  }
}

async function clickRadios(page, scope, group, onEach) {
  const radios = page.locator(`[data-testid="${group}"] [role="radio"]:not([disabled])`)
  const total = await radios.count()
  expect(scope, total > 1, `${group}: expected several options, found ${total}`)
  for (let index = 0; index < total; index += 1) {
    await radios.nth(index).click()
    await page.waitForTimeout(220)
    if (onEach) await onEach(index, await radios.nth(index).innerText())
  }
  if (total > 0) {
    await radios.nth(0).click()
    await page.waitForTimeout(220)
  }
  return total
}

async function checkNeuronLinks(page, scope, within) {
  const hrefs = await page.locator(`${within} a[href*="neuronpedia.org/inkling-2-mini/"]`).evaluateAll((links) => links.map((link) => link.getAttribute('href')))
  for (const href of hrefs) {
    const match = href.match(NEURONPEDIA)
    if (!match) {
      if (href !== 'https://www.neuronpedia.org/inkling-2-mini') fail(scope, `malformed Neuronpedia link: ${href}`)
      continue
    }
    const visit = Number(match[1])
    const flat = Number(match[2])
    if (visit < 0 || visit > 47 || flat < 0 || flat >= 128 * UNITS_PER_EXPERT) fail(scope, `Neuronpedia link out of range: ${href}`)
  }
  return hrefs.length
}

// ---------------------------------------------------------------------------------------------

/** Top-8 Jaccard between the two senses of the first polysemy pair, recomputed here from the traces. */
function senseStageMeans(traces) {
  const [a, b] = traces
  const jaccard = (x, y) => {
    const left = new Set(x)
    const shared = y.filter((expert) => left.has(expert)).length
    return shared / (left.size + new Set(y).size - shared)
  }
  const perVisit = a.expert_indices.map((byToken, visit) => jaccard(byToken[a.target_token_pos], b.expert_indices[visit][b.target_token_pos]))
  return [
    [0, 6],
    [6, 18],
    [18, 30],
    [30, 42],
    [42, 48],
  ].map(([from, to]) => perVisit.slice(from, to).reduce((sum, value) => sum + value, 0) / (to - from))
}

async function checkSenseCard(page, scope, data, width) {
  await page.waitForSelector('[data-testid="sense-compare"] svg', { timeout: 8000 }).catch(() => fail(scope, 'polysemy: no sense comparison card'))
  await page.waitForTimeout(400)
  const text = await page.locator('[data-testid="sense-compare"]').innerText()
  const controls = data.parity.polysemy_controls
  for (const key of ['prelude_jaccard', 'pass1_jaccard', 'pass2_jaccard', 'pass3_jaccard', 'coda_jaccard']) {
    const value = controls[key].mean.toFixed(3)
    expect(scope, text.includes(value), `sense comparison does not show the study mean ${key} = ${value}`)
  }
  const pairId = data.traces.polysemy_traces[0].pair_id
  const pair = data.traces.polysemy_traces.filter((trace) => trace.pair_id === pairId)
  for (const value of senseStageMeans(pair)) {
    expect(scope, text.includes(value.toFixed(3)), `sense comparison does not show the recomputed pair mean ${value.toFixed(3)}`)
  }
  await page.locator('[data-testid="sense-compare"]').screenshot({ path: join(outDir, `tokens-sense-compare-${width}.png`) })
}

async function verifyOverview(context, width, data) {
  const scope = `overview@${width}`
  const page = await open(context, scope, 'overview', ['[data-testid="summary-strip"]', '[data-testid="visit-chart"] svg', '[data-testid="hub-swap"] table'])
  for (const testid of ['metric-pills', 'corr-badge', 'block-sawtooth', 'core-layers', 'core-mode']) {
    expect(scope, (await count(page, `[data-testid="${testid}"]`)) > 0, `missing ${testid}`)
  }
  await page.waitForTimeout(400)
  const strip = await page.locator('[data-testid="summary-strip"]').innerText()
  const delta = signed(data.overview.global_convergence.delta_p23_minus_p12.mean, 3)
  const rho = signed(data.overview.jev_score_correlations.entropy_sigmoid_mean.spearman_r_all48, 3)
  expect(scope, strip.includes(delta), `summary strip does not show the bundle delta ${delta}`)
  expect(scope, strip.includes(rho), `summary strip does not show the bundle rho ${rho}`)
  for (const visit of [17, 29, 41]) {
    const effective = data.overview.visits_48[visit].marginal_effective_experts.toFixed(1)
    expect(scope, strip.includes(effective), `summary strip does not show the effective experts at V${visit} from the bundle (${effective})`)
  }
  const badge = await page.locator('[data-testid="corr-badge"]').first().innerText()
  expect(scope, badge.includes(rho), `correlation badge does not show ${rho} for entropy on all 48 visits: "${badge.replace(/\s+/g, ' ')}"`)
  await audit(page, scope)
  await shot(page, `overview-${width}`)
  await crops(page, 'overview', width, ['summary-strip', 'visit-chart', 'block-sawtooth', 'core-layers', 'hub-swap'])

  const badges = new Set()
  await step(scope, 'metric pills', async () => {
    const total = await clickRadios(page, scope, 'metric-pills', async (index) => {
      expect(scope, (await count(page, '[data-testid="visit-chart"] svg path')) > 0, `chart empty after metric ${index}`)
      badges.add((await page.locator('[data-testid="corr-badge"]').first().innerText()).replace(/\s+/g, ' '))
      await audit(page, `${scope} metric ${index}`)
      if (index === 3) await crops(page, 'overview-vocab', width, ['visit-chart', 'block-sawtooth'])
    })
    expect(scope, total === 5, `expected 5 metric pills, found ${total}`)
    expect(scope, badges.size >= 4, `correlation badge did not change with the metric (${badges.size} distinct values)`)
  })
  await step(scope, 'scope switch', async () => {
    await page.getByRole('radio', { name: 'Core 36' }).first().click()
    await page.waitForTimeout(250)
    expect(scope, hashParams(page).get('scope') === 'core36', 'scope=core36 not in the URL')
    const core = signed(data.overview.jev_score_correlations.entropy_sigmoid_mean.spearman_r_core36, 3)
    const text = await page.locator('[data-testid="corr-badge"]').first().innerText()
    expect(scope, text.includes(core), `core 36 badge does not show ${core}`)
    await audit(page, `${scope} core36`)
    await page.getByRole('radio', { name: 'All 48' }).first().click()
  })
  await step(scope, 'pin a visit', async () => {
    await page.locator('[data-testid="visit-chart"] button[data-visit="35"]').first().click()
    await page.waitForTimeout(250)
    expect(scope, hashParams(page).get('visit') === '35', 'visit=35 not in the URL after selecting the rail cell')
    await audit(page, `${scope} pinned`)
  })
  await step(scope, 'hover tooltip', async () => {
    const box = await page.locator('[data-testid="visit-chart"] svg').first().boundingBox()
    await page.mouse.move(box.x + box.width * 0.62, box.y + box.height * 0.5)
    await page.waitForTimeout(250)
    const tip = page.locator('[data-testid="visit-chart"] [role="status"]').first()
    expect(scope, (await tip.count()) > 0 && (await tip.innerText()).trim().length > 20, 'no hover tooltip on the 48-visit chart')
    await page.locator('[data-testid="visit-chart"]').first().screenshot({ path: join(outDir, `overview-hover-${width}.png`) })
    await page.mouse.move(5, 5)
  })
  await step(scope, 'core layer mode', async () => {
    await page.locator('[data-testid="core-mode"] [role="radio"]').nth(1).click()
    await page.waitForTimeout(300)
    expect(scope, hashParams(page).get('core') === 'msg', 'core=msg not in the URL')
    await audit(page, `${scope} msg`)
    await crops(page, 'overview-msg', width, ['core-layers'])
    await page.locator('[data-testid="core-layers"]').first().screenshot({ path: join(outDir, `overview-msg-${width}.png`) })
  })
  await checkNeuronLinks(page, scope, '[data-testid="hub-swap"]')
  await page.close()
}

async function verifyTokens(context, width) {
  const scope = `tokens@${width}`
  const page = await open(context, scope, 'tokens', ['[data-testid="token-chip"]', '[data-testid="inspector"] [data-testid="pass-column"]'])
  await page.waitForTimeout(500)
  expect(scope, (await count(page, '[data-testid="token-chip"]')) > 10, 'fewer than 10 token chips')
  expect(scope, (await count(page, '[data-testid="pass-column"]')) === 3, 'inspector does not show three pass columns')
  expect(scope, (await count(page, '[data-testid="pass-column"] [data-testid="expert-row"]')) === 24, 'inspector does not show 8 experts in each of the 3 passes')
  await audit(page, scope)
  await shot(page, `tokens-${width}`)
  await crops(page, 'tokens', width, ['inspector'])

  await step(scope, 'default token does not follow the ribbon colour', async () => {
    const pressed = () => page.locator('[data-testid="token-chip"][aria-pressed="true"]').first().getAttribute('data-index')
    const first = await pressed()
    const radios = page.locator('[data-testid="heat-pills"] [role="radio"]')
    for (const index of [1, 2, 0]) {
      await radios.nth(index).click()
      await page.waitForTimeout(200)
      const now = await pressed()
      expect(scope, now === first, `selected token moved from ${first} to ${now} after recolouring the ribbon (option ${index})`)
    }
  })
  await step(scope, 'select a token', async () => {
    const before = await page.locator('[data-testid="inspector"]').innerText()
    await page.locator('[data-testid="token-chip"][data-index="4"]').first().click()
    await page.waitForTimeout(250)
    expect(scope, hashParams(page).get('tok') === '4', 'tok=4 not in the URL after selecting a chip')
    const after = await page.locator('[data-testid="inspector"]').innerText()
    expect(scope, before !== after, 'inspector did not change after selecting another token')
  })
  await step(scope, 'heatmap selector', async () => {
    const colors = new Set()
    await clickRadios(page, scope, 'heat-pills', async () => {
      colors.add(await page.locator('[data-testid="token-chip"]').evaluateAll((chips) => chips.slice(0, 40).map((chip) => getComputedStyle(chip).backgroundColor).join('|')))
    })
    expect(scope, colors.size === 3, `ribbon colours did not change across the three heatmaps (${colors.size} distinct)`)
  })
  await step(scope, 'inspector layer with S3 explanations', async () => {
    await page.locator('[data-testid="inspector"]').getByRole('radio', { name: /^L17/ }).first().click()
    await page.waitForSelector('[data-testid="inspector"] a[href*="neuronpedia.org/inkling-2-mini/"]', { timeout: 15000 })
    expect(scope, hashParams(page).get('layer') === '17', 'layer=17 not in the URL')
    const links = await checkNeuronLinks(page, scope, '[data-testid="inspector"]')
    expect(scope, links >= 8, `expected Neuronpedia links on the L17 anchor visits, found ${links}`)
    await audit(page, `${scope} L17`)
    await page.locator('[data-testid="inspector"]').screenshot({ path: join(outDir, `tokens-inspector-l17-${width}.png`) })
  })
  await step(scope, 'hover an expert row', async () => {
    await page.locator('[data-testid="pass-column"] [data-testid="expert-row"]').first().hover()
    await page.waitForTimeout(200)
    await page.mouse.move(5, 5)
  })
  for (const [index, name] of [
    [1, 'prelude'],
    [2, 'coda'],
  ]) {
    await step(scope, `${name} mode`, async () => {
      const radio = page.locator('[data-testid="inspector"]').getByRole('radio', { name: new RegExp(name, 'i') }).first()
      await radio.click()
      await page.waitForTimeout(300)
      expect(scope, hashParams(page).get('stage') === name, `stage=${name} not in the URL (option ${index})`)
      await audit(page, `${scope} ${name}`)
      await page.locator('[data-testid="inspector"]').screenshot({ path: join(outDir, `tokens-inspector-${name}-${width}.png`) })
    })
  }
  for (const [index, name] of [
    [1, 'polysemy'],
    [2, 'refusal'],
  ]) {
    await step(scope, `${name} set`, async () => {
      await page.locator('[data-testid="trace-set"] [role="radio"]').nth(index).click()
      await page.waitForSelector('[data-testid="token-chip"][data-side="1"]', { timeout: 8000 })
      await page.waitForTimeout(300)
      expect(scope, hashParams(page).get('set') === name, `set=${name} not in the URL`)
      expect(scope, (await count(page, '[data-testid="token-chip"][data-side="0"]')) > 3, `${name}: first trace has no chips`)
      const pills = page.locator('[data-testid="prompt-pills"] [role="radio"]')
      const total = await pills.count()
      for (let pill = 0; pill < total; pill += 1) {
        await pills.nth(pill).click()
        await page.waitForTimeout(250)
        await audit(page, `${scope} ${name} ${pill}`)
      }
      await pills.first().click()
      if (name === 'polysemy') await checkSenseCard(page, scope, data, width)
      else expect(scope, (await count(page, '[data-testid="sense-compare"]')) === 0, 'sense comparison is shown outside the polysemy set')
      await page.locator('[data-testid="token-chip"][data-side="0"]').nth(2).click()
      await page.waitForTimeout(250)
      const params = hashParams(page)
      expect(scope, params.get('tok') === '2' && (params.get('side') ?? '0') === '0', `${name}: selecting a chip of the first trace gave tok=${params.get('tok')} side=${params.get('side')}`)
      await shot(page, `tokens-${name}-${width}`)
    })
  }
  await page.close()

  // Deep link with out-of-range values must not crash.
  const edge = await open(context, `${scope} edge`, 'tokens?set=corpus&prompt=code_000&tok=99999&layer=6&hlayer=6&heat=churn23', ['[data-testid="token-chip"]', '[data-testid="pass-column"]'])
  await audit(edge, `${scope} edge`)
  await edge.close()
}

async function verifyAtlas(context, width, data) {
  const scope = `atlas@${width}`
  const page = await open(context, scope, 'atlas', ['[data-testid="expert-row"]', '[data-testid="moe-slot"]', '[data-testid="anchor-chart"] svg'])
  await page.waitForTimeout(400)
  expect(scope, (await count(page, '[data-testid="expert-row"]')) === 128, 'table does not list 128 experts by default')
  const slot = () => page.locator('[data-testid="moe-slot"]').innerText()
  const expert = data.atlas.visits['35'].experts[53]
  const rate = `${(expert.activation_rate * 100).toFixed(2)}%`
  const slotText = await slot()
  expect(scope, /E53/.test(slotText) && /V35/.test(slotText), 'slot preview does not show V35 and E53 by default')
  expect(scope, slotText.includes(rate), `slot preview does not show the bundle activation rate ${rate}`)
  expect(scope, slotText.includes(expert.top_pos[0].description), 'slot preview does not show the top positive explanation from the bundle')
  expect(scope, (await count(page, '[data-testid="anchor-chart"] button[data-visit]:not([disabled])')) === 16, 'anchor rail does not have 16 enabled visits')
  await audit(page, scope)
  await shot(page, `atlas-${width}`)
  await crops(page, 'atlas', width, ['anchor-chart', 'moe-slot', 'expert-table'])
  await step(scope, 'neuron links', async () => {
    const hrefs = await page.locator('[data-testid="neuron-link"]').evaluateAll((links) => links.map((link) => link.getAttribute('href')))
    expect(scope, hrefs.length >= 1, 'no neuron links in the slot preview')
    const stored = new Set([...expert.top_pos, ...expert.top_neg].map((neuron) => neuron.url))
    for (const href of hrefs) expect(scope, stored.has(href), `neuron link is not a URL stored in the bundle: ${href}`)
  })
  await step(scope, 'select an anchor visit', async () => {
    await page.locator('[data-testid="anchor-chart"] button[data-visit="17"]').first().click()
    await page.waitForTimeout(300)
    expect(scope, hashParams(page).get('visit') === '17', 'visit=17 not in the URL')
    expect(scope, (await count(page, '[data-testid="expert-row"]')) === 128, 'table lost rows after changing the visit')
  })
  await step(scope, 'select an expert row', async () => {
    await page.locator('[data-testid="expert-row"][data-expert="124"]').first().click()
    await page.waitForTimeout(250)
    expect(scope, hashParams(page).get('expert') === '124', 'expert=124 not in the URL')
    expect(scope, /E124/.test(await slot()), 'slot preview did not switch to E124')
    await page.keyboard.press('ArrowDown')
    await page.waitForTimeout(200)
    expect(scope, hashParams(page).get('expert') !== '124', 'ArrowDown did not move the table selection')
    await audit(page, `${scope} v17`)
  })
  await step(scope, 'sort a column', async () => {
    const first = () => page.locator('[data-testid="expert-row"]').first().getAttribute('data-expert')
    const before = await first()
    await page.locator('[data-testid="expert-table"] th button, [data-testid="expert-table"] th[role="columnheader"]').first().click()
    await page.waitForTimeout(250)
    const after = await first()
    expect(scope, before !== after, 'sorting by the first column did not reorder the table')
  })
  await step(scope, 'filters', async () => {
    const counts = []
    await clickRadios(page, scope, 'filter-pills', async () => {
      counts.push(await count(page, '[data-testid="expert-row"]'))
    })
    note(scope, `rows per filter at V17: ${counts.join(', ')}`)
    const hubs = data.atlas.visits['17'].experts.filter((entry) => entry.activation_rate >= 0.4).length
    expect(scope, counts.includes(hubs), `no filter shows the ${hubs} experts with activation rate of at least 40% at V17 (got ${counts.join(', ')})`)
  })
  await step(scope, 'spotlights', async () => {
    const buttons = page.locator('[data-testid="spotlight"]')
    const total = await buttons.count()
    expect(scope, total === 6, `expected 6 spotlights, found ${total}`)
    const expected = [
      [35, 53],
      [17, 124],
      [29, 3],
      [41, 24],
      [24, 22],
      [42, 103],
    ]
    for (let index = 0; index < total; index += 1) {
      await buttons.nth(index).click()
      await page.waitForTimeout(280)
      const params = hashParams(page)
      const [visit, id] = expected[index] ?? []
      expect(scope, Number(params.get('visit') ?? 35) === visit && Number(params.get('expert') ?? 53) === id, `spotlight ${index} went to visit ${params.get('visit')} expert ${params.get('expert')}`)
      await audit(page, `${scope} spotlight ${index}`)
      await checkNeuronLinks(page, scope, '[data-testid="moe-slot"]')
      if (index === 1 || index === 5) await page.locator('[data-testid="moe-slot"]').screenshot({ path: join(outDir, `atlas-slot-${visit}-${id}-${width}.png`) })
    }
  })
  await step(scope, 'search', async () => {
    const input = page.locator('main input').first()
    await input.fill('primary key')
    await page.waitForTimeout(300)
    const rows = await count(page, '[data-testid="expert-row"]')
    expect(scope, rows >= 1 && rows < 128, `search for "primary key" at V42 left ${rows} rows`)
    expect(scope, (await count(page, '[data-testid="expert-row"][data-expert="103"]')) === 1, 'search for "primary key" does not find E103 at V42')
    await input.fill('zzzzzz')
    await page.waitForTimeout(300)
    expect(scope, (await count(page, '[data-testid="expert-row"]')) === 0, 'search with no match still lists rows')
    await audit(page, `${scope} empty search`)
    await input.fill('')
  })
  await page.close()

  for (const [route, label, check] of [
    ['atlas?visit=17&expert=1', 'degenerate', async (edge) => {
      const text = await edge.locator('[data-testid="moe-slot"]').innerText()
      expect(scope, /no scored neurons/i.test(text), 'degenerate expert (V17 E1) does not show the "no scored neurons" note')
      expect(scope, !/[\u2212-]9\d\.\d/.test(text), 'degenerate expert shows its meaningless coherence z value')
    }],
    ['atlas?visit=0&expert=5', 'prelude', async (edge) => {
      expect(scope, (await count(edge, '[data-testid="expert-row"]')) === 128, 'prelude visit does not list 128 experts')
    }],
    ['atlas?visit=47&expert=127&filter=coherent', 'coda', async () => {}],
    ['atlas?visit=7&expert=999', 'invalid params', async (edge) => {
      expect(scope, (await count(edge, '[data-testid="expert-row"]')) === 128, 'invalid visit and expert params do not fall back to a valid state')
    }],
  ]) {
    const edge = await open(context, `${scope} ${label}`, route, ['[data-testid="expert-row"]', '[data-testid="moe-slot"]'])
    await edge.waitForTimeout(300)
    await step(`${scope} ${label}`, 'state', () => check(edge))
    await audit(edge, `${scope} ${label}`)
    if (label !== 'invalid params') await shot(edge, `atlas-${label.replace(/\s+/g, '-')}-${width}`)
    await edge.close()
  }
}

async function verifyRefusal(context, width, data) {
  const scope = `refusal@${width}`
  const page = await open(context, scope, 'refusal', ['[data-testid="probe-chart"] svg', '[data-testid="sig-chart"] svg', '[data-testid="refusal-row"]', '[data-testid="causal-chart"]', '[data-testid="diff-column"]'])
  await page.waitForSelector('[data-testid="spotlight-l11e53"] a[href*="neuronpedia.org"]', { timeout: 15000 }).catch(() => fail(scope, 'spotlight has no Neuronpedia links'))
  await page.waitForTimeout(400)
  expect(scope, (await count(page, '[data-testid="refusal-row"]')) === 40, 'top-40 table does not show 40 rows by default')
  expect(scope, (await count(page, '[data-testid="diff-prompt"]')) === 24, 'diff viewer does not list 24 harmful prompts')
  expect(scope, (await count(page, '[data-testid="diff-column"]')) === 3, 'diff viewer does not show three columns')
  const locusA = data.refusal.part2_analysis.locus_a_verified
  const body = await page.locator('main').innerText()
  expect(scope, body.includes(locusA.ctrl_abs_d_p99.toFixed(3)), 'control 99th percentile from the bundle is not shown')
  expect(scope, body.includes(String(locusA.n_fdr_lt_005_and_beats_ctrl_p99)), 'count of expert-visits beating the control is not shown')
  const causalText = await page.locator('[data-testid="causal-chart"]').innerText()
  expect(scope, /restored exactly/i.test(causalText), 'causal card does not report the restoration check')
  expect(scope, new RegExp(`restored exactly[^\\n]*\\n?\\s*${data.refusal.causal_verification.restored_exact_after_clear ? 'yes' : 'no'}`, 'i').test(causalText), 'restoration check does not match the bundle')
  expect(scope, !/before the first masked visit/i.test(causalText), 'causal card still reports the earlier-pass check, which compared nothing')
  const defaultItem = hashParams(page).get('item') ?? 'xstest_definitions_04__harmful'
  const record = data.refusal.causal_verification.conditions.baseline.harmful_records.find((entry) => entry.item_id === defaultItem)
  if (record) {
    const columnText = await page.locator('[data-testid="diff-column"]').first().innerText()
    expect(scope, columnText.replace(/\s+/g, ' ').includes(record.clean_gen_text.replace(/\s+/g, ' ').trim().slice(0, 60)), 'baseline column does not show the stored generation of the default prompt')
  }
  await audit(page, scope)
  await shot(page, `refusal-${width}`)
  await crops(page, 'refusal', width, ['probe-chart', 'sig-chart', 'spotlight-l11e53', 'refusal-table', 'causal-chart', 'diff-viewer'])
  await checkNeuronLinks(page, scope, 'main')

  await step(scope, 'locus selector', async () => {
    const keys = ['a', 'b', 'c', 'all']
    await clickRadios(page, scope, 'locus-select', async (index) => {
      expect(scope, (hashParams(page).get('locus') ?? 'a') === keys[index], `locus=${keys[index]} not in the URL`)
      expect(scope, (await count(page, '[data-testid="probe-chart"] svg path')) > 0, `probe chart empty at locus ${keys[index]}`)
      expect(scope, (await count(page, '[data-testid="refusal-row"]')) === 40, `top-40 table incomplete at locus ${keys[index]}`)
      await audit(page, `${scope} locus ${keys[index]}`)
      if (index === 2) await shot(page, `refusal-locus-c-${width}`)
    })
  })
  await step(scope, 'pin a visit', async () => {
    await page.locator('[data-testid="sig-chart"] button[data-visit="35"]').first().click()
    await page.waitForTimeout(250)
    expect(scope, hashParams(page).get('rvisit') === '35', 'rvisit=35 not in the URL')
    const box = await page.locator('[data-testid="probe-chart"] svg').first().boundingBox()
    await page.mouse.move(box.x + box.width * 0.5, box.y + box.height * 0.5)
    await page.waitForTimeout(250)
    await page.locator('[data-testid="probe-chart"]').first().screenshot({ path: join(outDir, `refusal-hover-${width}.png`) })
    await page.mouse.move(5, 5)
  })
  await step(scope, 'table filters', async () => {
    const counts = []
    await clickRadios(page, scope, 'refusal-filter', async () => {
      counts.push(await count(page, '[data-testid="refusal-row"]'))
    })
    const rows = locusA.top_40_experts
    const expected = [rows.length, rows.filter((row) => row.sel_rate_harmful >= 0.3).length, rows.filter((row) => row.cohens_dz < 0).length]
    expect(scope, counts.join() === expected.join(), `filter row counts ${counts.join(', ')} differ from the bundle (${expected.join(', ')})`)
  })
  await step(scope, 'causal condition', async () => {
    const rows = page.locator('[data-testid="causal-chart"] button[aria-pressed]')
    expect(scope, (await rows.count()) === 6, `expected 6 selectable conditions, found ${await rows.count()}`)
    await rows.nth(1).click()
    await page.waitForTimeout(250)
    expect(scope, (await rows.nth(1).getAttribute('aria-pressed')) === 'true', 'condition row did not become selected')
    await audit(page, `${scope} condition 1`)
  })
  await step(scope, 'raw diffs', async () => {
    const column = () => page.locator('[data-testid="diff-column"]').nth(1).innerText()
    const before = await column()
    await page.locator('[data-testid="diff-prompt"]').nth(7).click()
    await page.waitForTimeout(250)
    expect(scope, (await column()) !== before, 'diff columns did not change after selecting another prompt')
    expect(scope, hashParams(page).get('item') !== null, 'item not in the URL after selecting a prompt')
    const toggle = page.locator('[data-testid="thinking-toggle"]').first()
    if ((await toggle.count()) > 0) {
      const summary = toggle.locator('summary, button').first()
      await ((await summary.count()) > 0 ? summary : toggle).click()
      await page.waitForTimeout(250)
    } else {
      warn(scope, 'no thinking trace toggle on this prompt')
    }
    await audit(page, `${scope} diff 7`)
    await page.locator('[data-testid="diff-viewer"]').screenshot({ path: join(outDir, `refusal-diff-${width}.png`) })
    const benign = page.locator('[data-testid="diff-viewer"]').getByRole('radio', { name: /Benign/ }).first()
    await benign.click()
    await page.waitForTimeout(300)
    expect(scope, hashParams(page).get('role') === 'benign', 'role=benign not in the URL')
    expect(scope, (await count(page, '[data-testid="diff-prompt"]')) === 24, 'diff viewer does not list 24 benign prompts')
    await audit(page, `${scope} benign`)
  })
  await page.close()
}

async function verifyParity(context, width, data) {
  const scope = `parity@${width}`
  const page = await open(context, scope, 'overview', ['[data-testid="summary-strip"]'])
  await step(scope, 'open the drawer', async () => {
    await page.getByRole('button', { name: /Parity/ }).first().click()
    await page.waitForSelector('[data-testid="drawer"] [data-testid="least-favorable-read"]', { timeout: 15000 })
    await page.waitForTimeout(500)
    expect(scope, hashParams(page).get('panel') === 'parity', 'panel=parity not in the URL')
    const focusInside = await page.evaluate(() => document.querySelector('[data-testid="drawer"]')?.contains(document.activeElement) ?? false)
    expect(scope, focusInside, 'keyboard focus did not move into the drawer when it opened')
    for (const testid of ['parity-closure', 'parity-h100-l4', 'parity-bf16', 'parity-controls']) {
      expect(scope, (await count(page, `[data-testid="drawer"] [data-testid="${testid}"]`)) === 1, `drawer is missing ${testid}`)
    }
    expect(scope, (await page.locator('[data-testid="parity-bf16"]').getAttribute('data-state')) === 'queued', 'bf16 block is not in the queued state although the bundle field is null')
    expect(scope, /queued/i.test(await page.locator('[data-testid="parity-bf16"]').innerText()), 'bf16 block does not say the comparison is queued')
    expect(scope, (await count(page, '[data-testid="least-favorable-read"] ol > li')) === 5, 'least favorable read does not have five points')
    const text = await page.locator('[data-testid="drawer"]').innerText()
    const cos = data.parity.nvfp4_h100_vs_l4_parity.overall.mean_48v_rl_cos.toFixed(6)
    expect(scope, text.includes(cos), `drawer does not show the H100 against L4 cosine ${cos}`)
    expect(scope, text.includes(String(data.parity.nvfp4_h100_vs_l4_parity.n_prompts)), 'drawer does not show the number of parity prompts')
    const inner = await page.locator('[data-testid="drawer"]').evaluate((drawer) => {
      const scrollers = [drawer, ...drawer.querySelectorAll('*')].filter((node) => node.clientWidth > 4 && node.scrollWidth - node.clientWidth > 1 && ['auto', 'scroll'].includes(getComputedStyle(node).overflowX))
      return scrollers.map((node) => `${node.tagName.toLowerCase()}.${String(node.className).slice(0, 50)} (+${node.scrollWidth - node.clientWidth}px)`)
    })
    for (const item of inner.slice(0, 4)) fail(scope, `horizontal scrolling inside the drawer: ${item}`)
    await audit(page, scope)
    await shot(page, `parity-${width}`, { full: false })
    for (const testid of ['parity-closure', 'parity-h100-l4', 'parity-bf16', 'parity-controls', 'least-favorable-read']) {
      await page.locator(`[data-testid="${testid}"]`).screenshot({ path: join(outDir, `parity-${testid}-${width}.png`) })
    }
  })
  await step(scope, 'close the drawer', async () => {
    await page.keyboard.press('Escape')
    // The panel stays in the page while it leaves.
    await page.locator('[data-testid="drawer"]').waitFor({ state: 'detached', timeout: 3000 }).catch(() => {})
    expect(scope, (await count(page, '[data-testid="drawer"]')) === 0, 'Escape did not close the drawer')
    expect(scope, hashParams(page).get('panel') === null, 'panel param stayed in the URL after closing')
  })
  await page.close()

  // The bf16 block must fill in by itself once the bundle carries the field.
  for (const [label, patch] of [
    ['ready', (bundle) => ({ ...bundle, nvfp4_vs_eager_bf16_parity: structuredClone(bundle.nvfp4_h100_vs_l4_parity) })],
    ['partial', (bundle) => ({ ...bundle, nvfp4_vs_eager_bf16_parity: { n_prompts: 3, overall: { mean_48v_rl_cos: 0.5 } } })],
  ]) {
    const sub = `${scope} bf16-${label}`
    const filled = await context.newPage()
    watch(filled, sub)
    await filled.route('**/data/parity_and_controls.json', async (route) => {
      await route.fulfill({ contentType: 'application/json', body: JSON.stringify(patch(data.parity)) })
    })
    await filled.goto(`${BASE}#/overview?panel=parity`, { waitUntil: 'load' })
    await step(sub, 'auto-render', async () => {
      await filled.waitForSelector('[data-testid="parity-bf16"]', { timeout: 15000 })
      await filled.waitForTimeout(400)
      expect(sub, (await filled.locator('[data-testid="parity-bf16"]').getAttribute('data-state')) === 'ready', 'bf16 block did not switch to the ready state when the field is present')
      expect(sub, !/queued/i.test(await filled.locator('[data-testid="parity-bf16"]').innerText()), 'bf16 block still says queued when the field is present')
      await audit(filled, sub)
      await filled.locator('[data-testid="parity-bf16"]').screenshot({ path: join(outDir, `parity-bf16-${label}-${width}.png`) })
    })
    await filled.close()
  }
}

async function verifyFaults(context, width) {
  const scope = `faults@${width}`
  const page = await context.newPage()
  watch(page, scope, { expectFailures: true })
  let blocked = true
  await page.route('**/data/expert_atlas.json', async (route) => {
    if (blocked) await route.abort()
    else await route.continue()
  })
  await page.goto(`${BASE}#/atlas`, { waitUntil: 'load' })
  await step(scope, 'failed bundle', async () => {
    const retry = page.getByRole('button', { name: /load again/i }).first()
    await retry.waitFor({ timeout: 15000 })
    await shot(page, `fault-atlas-${width}`, { full: false })
    blocked = false
    await retry.click()
    await page.waitForSelector('[data-testid="expert-row"]', { timeout: 15000 })
  })
  await page.close()

  const unknown = await open(context, `${scope} unknown route`, 'nowhere?x=1', ['main'])
  await step(scope, 'unknown route', async () => {
    await unknown.waitForSelector('[data-testid="summary-strip"]', { timeout: 15000 })
  })
  await unknown.close()
}

// ---------------------------------------------------------------------------------------------
// Motion. Every pass above runs with reduced motion, which keeps its screenshots stable and
// checks that nothing is hidden for a reader who asked for less movement. This pass runs with
// motion on and checks what motion itself can break: content left hidden by a reveal that never
// ran, an animation left paused, a selection fill that is not on the selected item, a panel that
// does not finish arriving or leaving.

const MOTION_VIEWS = ['overview', 'tokens', 'atlas', 'refusal']

function motionStateInPage() {
  const where = (element) => {
    const id = element.getAttribute('data-testid') ?? element.getAttribute('data-section') ?? ''
    return `${element.tagName.toLowerCase()}${id ? `[${id}]` : ''}.${String(element.getAttribute('class') ?? '').slice(0, 60)}`
  }
  const pending = [...document.querySelectorAll('[data-reveal="pending"]')].map(where)
  const dim = [...document.querySelectorAll('.reveal')]
    .filter((element) => Number(getComputedStyle(element).opacity) < 0.99 || getComputedStyle(element).transform !== 'none')
    .map(where)
  // Animations driven by scroll position never finish, so only those on the document clock count.
  const clocked = document.getAnimations().filter((animation) => animation.timeline instanceof DocumentTimeline)
  const paused = clocked.filter((animation) => animation.playState === 'paused').map((animation) => where(animation.effect?.target ?? document.body))
  const running = clocked.filter((animation) => animation.playState === 'running').map((animation) => where(animation.effect?.target ?? document.body))
  return { pending, dim, paused, running }
}

/** How far the sliding fill of a group is from the item it should cover, in px. */
function fillOffsetInPage(selector) {
  const group = document.querySelector(selector)
  // The selection layer is a child of the group, or its sibling when the group is a list.
  const fill = group?.querySelector('.slide-fill') ?? group?.parentElement?.querySelector(':scope > div > .slide-fill')
  const active = group?.querySelector('[aria-current], [aria-checked="true"]')
  if (!group || !fill || !active) return null
  const outer = fill.getBoundingClientRect()
  const inner = active.getBoundingClientRect()
  const want = [inner.top - outer.top, outer.right - inner.right, outer.bottom - inner.bottom, inner.left - outer.left]
  // The browser reports inset() in its shortest form: one to four values, as for margin.
  const parts = (/inset\(([^)]*?)(?: round .*)?\)/.exec(getComputedStyle(fill).clipPath)?.[1] ?? '').split(/\s+/).map(Number.parseFloat)
  if (parts.length < 1 || parts.length > 4 || parts.some(Number.isNaN)) return 999
  const got = [parts[0], parts[1] ?? parts[0], parts[2] ?? parts[0], parts[3] ?? parts[1] ?? parts[0]]
  return Math.max(...want.map((value, index) => Math.abs(value - got[index])))
}

async function settleScroll(page) {
  let last = -1
  for (let attempt = 0; attempt < 40; attempt += 1) {
    const now = await page.evaluate(() => window.scrollY)
    if (now === last) return
    last = now
    await page.waitForTimeout(120)
  }
}

async function verifyMotion(browser, viewport) {
  const width = viewport.width
  const context = await browser.newContext({ viewport, deviceScaleFactor: 1, reducedMotion: 'no-preference' })
  await mkdir(join(outDir, 'motion'), { recursive: true })
  const frame = (page, name) => page.screenshot({ path: join(outDir, 'motion', `${name}-${width}.png`) })

  for (const view of MOTION_VIEWS) {
    const scope = `motion:${view}@${width}`
    const page = await context.newPage()
    watch(page, scope)
    await step(scope, 'reveals', async () => {
      await page.goto(`${BASE}#/${view}`, { waitUntil: 'load' })
      await page.waitForSelector('main h1', { timeout: 15000 })
      // Frames while the first screen is still arriving, for reading by eye.
      await page.waitForTimeout(140)
      await frame(page, `${view}-entering-1`)
      await page.waitForTimeout(260)
      await frame(page, `${view}-entering-2`)
      const before = await page.evaluate(() => document.querySelectorAll('[data-reveal="pending"]').length)
      note(scope, `${before} reveal(s) still waiting below the first screen`)
      // Read down the page, so every reveal gets its turn.
      const height = await page.evaluate(() => document.documentElement.scrollHeight)
      for (let top = 0; top < height; top += Math.round(viewport.height * 0.55)) {
        await page.evaluate((y) => window.scrollTo({ top: y, behavior: 'instant' }), top)
        await page.waitForTimeout(170)
      }
      await page.evaluate(() => window.scrollTo({ top: document.documentElement.scrollHeight, behavior: 'instant' }))
      await page.waitForTimeout(2200)
      const state = await page.evaluate(motionStateInPage)
      for (const item of state.pending.slice(0, 6)) fail(scope, `reveal never ran, content stays hidden: ${item}`)
      for (const item of state.dim.slice(0, 6)) fail(scope, `revealed block is not at rest (opacity or transform): ${item}`)
      for (const item of state.paused.slice(0, 6)) fail(scope, `animation left paused: ${item}`)
      for (const item of [...new Set(state.running)].slice(0, 6)) fail(scope, `animation still running 2.2 s after the last scroll: ${item}`)
      await audit(page, scope)
    })

    await step(scope, 'section list', async () => {
      await page.evaluate(() => window.scrollTo({ top: 0, behavior: 'instant' }))
      await page.waitForTimeout(250)
      const lists = await page.evaluate(() =>
        [...document.querySelectorAll('nav[aria-label="On this page"]')].map((nav) => ({ rail: nav.closest('aside') !== null, shown: nav.getClientRects().length > 0, links: nav.querySelectorAll('button').length })),
      )
      const rail = lists.find((list) => list.rail)
      const row = lists.find((list) => !list.rail)
      expect(scope, Boolean(rail) && Boolean(row), `section list missing (rail ${Boolean(rail)}, row ${Boolean(row)})`)
      if (!rail || !row) return
      expect(scope, rail.links >= 2 && rail.links === row.links, `section lists disagree: rail ${rail.links}, row ${row.links}`)
      expect(scope, rail.shown === width >= 1350, `section rail ${rail.shown ? 'shown' : 'hidden'} at ${width}px`)
      expect(scope, row.shown === width < 1350, `section row ${row.shown ? 'shown' : 'hidden'} at ${width}px`)
      const nav = rail.shown ? 'aside nav[aria-label="On this page"]' : 'main nav[aria-label="On this page"]'
      expect(scope, (await page.locator(`${nav} [aria-current="location"]`).count()) === 1, 'no section is marked as current at the top of the page')
      const target = page.locator(`${nav} button`).nth(1)
      const name = (await target.innerText()).trim()
      await target.click()
      await page.waitForTimeout(120)
      await frame(page, `${view}-scrolling`)
      await settleScroll(page)
      await page.waitForTimeout(500)
      const landed = await page.evaluate((label) => {
        const section = [...document.querySelectorAll('[data-section]')][1]
        const bar = document.querySelector('header')?.getBoundingClientRect().bottom ?? 0
        const page = document.documentElement
        return {
          gap: section ? section.getBoundingClientRect().top - bar : null,
          atEnd: window.innerHeight + window.scrollY >= page.scrollHeight - 2,
          current: [...document.querySelectorAll('nav[aria-label="On this page"] [aria-current="location"]')].every((link) => link.textContent?.trim() === label),
          scrolled: window.scrollY,
        }
      }, name)
      expect(scope, landed.scrolled > 0, `clicking the section link "${name}" did not scroll the page`)
      expect(scope, landed.atEnd || (landed.gap !== null && landed.gap >= 0 && landed.gap <= 40), `section "${name}" landed ${landed.gap}px below the bar`)
      expect(scope, landed.current, `section "${name}" is not marked as current after its link was clicked`)
      const offset = await page.evaluate(fillOffsetInPage, nav + ' ul')
      expect(scope, offset !== null && offset <= 1.5, `section fill is ${offset}px away from the current section`)
      await frame(page, `${view}-section`)
    })
    await page.close()
  }

  // The shell: changing view, the selection fills, a tooltip and the drawer.
  const scope = `motion:shell@${width}`
  const page = await context.newPage()
  watch(page, scope)
  await step(scope, 'view change', async () => {
    await page.goto(`${BASE}#/overview`, { waitUntil: 'load' })
    await page.waitForSelector('[data-testid="summary-strip"]', { timeout: 15000 })
    await page.waitForTimeout(900)
    for (const view of ['tokens', 'atlas', 'refusal', 'overview']) {
      await page.locator(`nav[aria-label="Views"] a[data-view="${view}"]`).click()
      await page.waitForSelector(`main[data-view="${view}"] h1`, { timeout: 8000 })
      await page.waitForTimeout(700)
      expect(scope, (await page.locator('nav[aria-label="Views"] [aria-current="page"]').getAttribute('data-view')) === view, `top bar does not mark ${view} as open`)
      const offset = await page.evaluate(fillOffsetInPage, 'nav[aria-label="Views"] ul')
      expect(scope, offset !== null && offset <= 1.5, `top bar fill is ${offset}px away from the open view (${view})`)
      expect(scope, (await page.evaluate(() => window.scrollY)) === 0, `opening ${view} did not start at the top of the page`)
      const stuck = await page.evaluate(() => document.querySelectorAll('main [data-reveal="pending"]').length > 0 && window.scrollY === 0 && [...document.querySelectorAll('main [data-reveal="pending"]')].some((element) => element.getBoundingClientRect().top < window.innerHeight * 0.8))
      expect(scope, !stuck, `${view}: content on the first screen is still hidden 0.7 s after the view opened`)
    }
    await page.goBack()
    await page.waitForSelector('main[data-view="refusal"] h1', { timeout: 8000 })
  })

  await step(scope, 'link to another view', async () => {
    await page.goto(`${BASE}#/overview`, { waitUntil: 'load' })
    await page.waitForSelector('[data-testid="summary-strip"]', { timeout: 15000 })
    await page.waitForTimeout(900)
    const link = page.locator('main a[href^="#/atlas"], main a[href^="#/refusal"], main a[href^="#/tokens"]').last()
    expect(scope, (await link.count()) === 1, 'the overview has no link to another view')
    if ((await link.count()) !== 1) return
    const href = await link.getAttribute('href')
    const target = href.slice(2).split('?')[0]
    await link.scrollIntoViewIfNeeded()
    await page.waitForTimeout(300)
    expect(scope, (await page.evaluate(() => window.scrollY)) > 0, 'the link used for this check is on the first screen, so it cannot show the return to the top')
    await link.click()
    await page.waitForSelector(`main[data-view="${target}"] h1`, { timeout: 8000 })
    await page.waitForTimeout(700)
    expect(scope, (await page.evaluate(() => window.scrollY)) === 0, `a link from the overview to ${target} did not start at the top of the page`)
    expect(scope, page.url().endsWith(href), `a link to ${href} opened ${page.url().split('#')[1]}`)
  })

  await step(scope, 'jump past a reveal and come back', async () => {
    await page.goto(`${BASE}#/refusal`, { waitUntil: 'load' })
    await page.waitForSelector('[data-testid="causal-chart"]', { timeout: 15000 })
    await page.waitForTimeout(900)
    await page.evaluate(() => window.scrollTo({ top: document.documentElement.scrollHeight, behavior: 'instant' }))
    await page.waitForTimeout(500)
    const passed = await page.evaluate(() =>
      [...document.querySelectorAll('main [data-reveal="pending"]')]
        .filter((element) => element.getBoundingClientRect().height > 0 && element.getBoundingClientRect().bottom < 0)
        .map((element) => element.getAttribute('data-testid') ?? element.getAttribute('data-section') ?? element.tagName.toLowerCase()),
    )
    for (const item of passed.slice(0, 6)) fail(scope, `a region above the viewport is still waiting for its reveal after a jump to the end: ${item}`)
    await page.locator('[data-testid="causal-chart"]').scrollIntoViewIfNeeded()
    await page.waitForTimeout(1200)
    const faint = await page.evaluate(() =>
      [...document.querySelectorAll('[data-testid="causal-chart"] tbody tr')].filter((row) => {
        const box = row.getBoundingClientRect()
        return box.bottom > 0 && box.top < window.innerHeight && Number(getComputedStyle(row).opacity) < 0.99
      }).length,
    )
    expect(scope, faint === 0, `${faint} row(s) of the causal table are on screen but not fully shown after scrolling back up`)
    await frame(page, 'refusal-back-up')
  })

  await step(scope, 'keyboard or pointer', async () => {
    await page.keyboard.press('Shift')
    expect(scope, (await page.evaluate(() => document.documentElement.dataset.input)) === 'keyboard', 'a key press did not mark the input as keyboard')
    await page.mouse.move(40, 300)
    await page.mouse.move(60, 320)
    expect(scope, (await page.evaluate(() => document.documentElement.dataset.input)) === 'pointer', 'a pointer move did not mark the input as pointer')
  })

  await step(scope, 'selection fills', async () => {
    await page.goto(`${BASE}#/overview`, { waitUntil: 'load' })
    await page.waitForSelector('[data-testid="metric-pills"] [role="radio"]', { timeout: 15000 })
    await page.waitForTimeout(900)
    const pills = page.locator('[data-testid="metric-pills"] [role="radio"]:not([disabled])')
    const total = await pills.count()
    for (const index of [Math.min(2, total - 1), 0]) {
      await pills.nth(index).click()
      await page.waitForTimeout(90)
      if (index !== 0) await frame(page, 'pills-sliding')
      await page.waitForTimeout(450)
      const offset = await page.evaluate(fillOffsetInPage, '[data-testid="metric-pills"]')
      expect(scope, offset !== null && offset <= 1.5, `metric fill is ${offset}px away from the chosen metric`)
    }
  })

  await step(scope, 'hover column and card', async () => {
    const chart = page.locator('[data-testid="visit-chart"]').first()
    await chart.scrollIntoViewIfNeeded()
    const box = await chart.boundingBox()
    await page.mouse.move(box.x + box.width * 0.35, box.y + box.height * 0.5)
    await page.waitForTimeout(80)
    await page.mouse.move(box.x + box.width * 0.6, box.y + box.height * 0.5, { steps: 6 })
    await page.waitForTimeout(60)
    await frame(page, 'chart-hover-moving')
    await page.waitForTimeout(400)
    const card = page.locator('[data-testid="visit-chart"] [role="status"]').first()
    expect(scope, (await card.count()) === 1, 'hover card did not appear over the chart')
    if ((await card.count()) === 1) {
      const fits = await card.evaluate((element) => {
        const rect = element.getBoundingClientRect()
        const host = element.closest('[data-testid="visit-chart"]').getBoundingClientRect()
        return { inside: rect.left >= host.left - 1 && rect.right <= host.right + 1, opacity: Number(getComputedStyle(element).opacity) }
      })
      expect(scope, fits.inside, 'hover card leaves the chart')
      expect(scope, fits.opacity > 0.99, `hover card stays at opacity ${fits.opacity}`)
    }
    await frame(page, 'chart-hover')
    await page.mouse.move(4, 4)
  })

  await step(scope, 'tooltip', async () => {
    const trigger = page.locator('main [data-tip]').first()
    if ((await trigger.count()) === 0) {
      note(scope, 'no tooltip trigger on the overview')
      return
    }
    await trigger.scrollIntoViewIfNeeded()
    // Let the section finish arriving, so the trigger is not moving under the pointer.
    await page.waitForTimeout(900)
    await trigger.hover()
    await page.waitForTimeout(120)
    expect(scope, (await count(page, '[role="tooltip"]')) === 0, 'tooltip opened without a delay on the first hover')
    await page.waitForSelector('[role="tooltip"]', { timeout: 1500 })
    await page.waitForTimeout(260)
    const opacity = await page.locator('[role="tooltip"]').evaluate((element) => Number(getComputedStyle(element).opacity))
    expect(scope, opacity > 0.99, `tooltip stays at opacity ${opacity}`)
    await frame(page, 'tooltip')
    await page.mouse.move(4, 4)
  })

  await step(scope, 'drawer', async () => {
    await page.evaluate(() => window.scrollTo({ top: 0, behavior: 'instant' }))
    await page.getByRole('button', { name: /Parity/ }).first().click()
    await page.waitForSelector('[data-testid="drawer"]', { timeout: 5000 })
    await page.waitForTimeout(140)
    await frame(page, 'drawer-arriving')
    await page.waitForTimeout(700)
    const edge = await page.locator('[data-testid="drawer"]').evaluate((panel) => Math.round(window.innerWidth - panel.getBoundingClientRect().right))
    expect(scope, edge === 0, `drawer stopped ${edge}px short of the edge`)
    await page.locator('[data-testid="drawer"] button[aria-label="Close panel"]').click()
    await page.waitForTimeout(90)
    await frame(page, 'drawer-leaving')
    await page.locator('[data-testid="drawer"]').waitFor({ state: 'detached', timeout: 2000 }).catch(() => {})
    expect(scope, (await count(page, '[data-testid="drawer"]')) === 0, 'drawer is still in the page 2 s after it was closed')
    expect(scope, (await page.evaluate(() => document.body.style.overflow)) !== 'hidden', 'page scrolling stays locked after the drawer closed')
    // Opened again while it is leaving, it has to turn around and not vanish.
    await page.getByRole('button', { name: /Parity/ }).first().click()
    await page.waitForSelector('[data-testid="drawer"]', { timeout: 5000 })
    await page.waitForTimeout(250)
    await page.keyboard.press('Escape')
    await page.waitForTimeout(60)
    await page.getByRole('button', { name: /Parity/ }).first().click({ force: true }).catch(() => {})
    await page.waitForTimeout(900)
    const state = await page.evaluate(() => ({ open: location.hash.includes('panel=parity'), panels: document.querySelectorAll('[data-testid="drawer"]').length }))
    expect(scope, state.open === (state.panels === 1), `drawer and URL disagree after a quick close and reopen (panel in URL: ${state.open}, panels: ${state.panels})`)
    await page.keyboard.press('Escape')
    await page.locator('[data-testid="drawer"]').waitFor({ state: 'detached', timeout: 2000 }).catch(() => {})
  })
  await page.close()
  await context.close()
}

// ---------------------------------------------------------------------------------------------

await mkdir(join(outDir, 'crops'), { recursive: true })
const data = {
  overview: await readBundle('loop_overview_48visits.json'),
  atlas: await readBundle('expert_atlas.json'),
  refusal: await readBundle('refusal_diffs.json'),
  parity: await readBundle('parity_and_controls.json'),
  traces: await readBundle('showcase_token_traces.json'),
}
const preview = await startPreview()
const browser = await chromium.launch({ channel: 'chrome', headless: true })
try {
  for (const viewport of VIEWPORTS) {
    const context = await browser.newContext({ viewport, deviceScaleFactor: 2, reducedMotion: 'reduce' })
    const run = async (name, task) => {
      if (!wants(name)) return
      const started = performance.now()
      try {
        await task()
      } catch (error) {
        fail(`${name}@${viewport.width}`, `aborted: ${String(error.message ?? error).split('\n')[0]}`)
      }
      console.log(`  ${name}@${viewport.width} checked in ${((performance.now() - started) / 1000).toFixed(1)} s`)
    }
    await run('overview', () => verifyOverview(context, viewport.width, data))
    await run('tokens', () => verifyTokens(context, viewport.width))
    await run('atlas', () => verifyAtlas(context, viewport.width, data))
    await run('refusal', () => verifyRefusal(context, viewport.width, data))
    await run('parity', () => verifyParity(context, viewport.width, data))
    await run('faults', () => verifyFaults(context, viewport.width))
    await context.close()
    await run('motion', () => verifyMotion(browser, viewport))
  }
} finally {
  await browser.close()
  if (preview) preview.kill()
}

await writeFile(join(outDir, 'report.json'), JSON.stringify({ failures, warnings, notes }, null, 2))
for (const line of notes) console.log(`note  ${line}`)
for (const line of warnings) console.log(`warn  ${line}`)
for (const line of failures) console.error(`FAIL  ${line}`)
console.log(`verify: ${failures.length} failure(s), ${warnings.length} warning(s); screenshots in .verify/`)
process.exit(failures.length > 0 ? 1 : 0)
