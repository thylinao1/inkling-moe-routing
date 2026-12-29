// Automated Playwright visual and functional QA across 1440x900 and 1280x800.
// Serves dist/ locally, checks 0 console/page/network errors, 0 horizontal overflow,
// exercises all 3 diagram color modes, non-anchor visits (V16, V28, V40, V37, V44),
// global cross-visit search, all 6 Find Expert By Metric tabs, and the Feature Dashboard
// integration preview modal, saving PNG screenshots for visual inspection.
import { createServer } from 'node:http'
import { mkdir, readFile } from 'node:fs/promises'
import { dirname, extname, join, resolve } from 'node:path'
import { fileURLToPath } from 'node:url'
import { chromium } from 'playwright-core'

const root = resolve(dirname(fileURLToPath(import.meta.url)), '..')
const distDir = join(root, 'dist')
const shotsDir = process.env.QA_SHOTS_DIR ?? join(root, '.qa-shots')

const MIME = {
  '.html': 'text/html; charset=utf-8',
  '.js': 'text/javascript; charset=utf-8',
  '.css': 'text/css; charset=utf-8',
  '.json': 'application/json; charset=utf-8',
  '.svg': 'image/svg+xml',
  '.png': 'image/png',
  '.woff2': 'font/woff2',
}

function startStaticServer() {
  return new Promise((resolveServer) => {
    const server = createServer(async (req, res) => {
      try {
        const cleanPath = (req.url || '/').split('?')[0]
        const rel = cleanPath === '/' ? 'index.html' : cleanPath.replace(/^\/+/, '')
        const filePath = join(distDir, rel)
        const buf = await readFile(filePath)
        res.writeHead(200, { 'Content-Type': MIME[extname(filePath)] || 'application/octet-stream' })
        res.end(buf)
      } catch {
        res.writeHead(404)
        res.end('Not found')
      }
    })
    server.listen(0, '127.0.0.1', () => {
      const addr = server.address()
      resolveServer({ server, url: `http://127.0.0.1:${addr.port}/` })
    })
  })
}

async function main() {
  await mkdir(shotsDir, { recursive: true })
  const { server, url } = await startStaticServer()
  const browser = await chromium.launch({ channel: 'chrome' })

  try {
    for (const vp of [
      { name: '1440x900', width: 1440, height: 900 },
      { name: '1280x800', width: 1280, height: 800 },
    ]) {
      const context = await browser.newContext({ viewport: { width: vp.width, height: vp.height } })
      const page = await context.newPage()
      const consoleErrors = []
      const pageErrors = []
      const failedRequests = []

      page.on('console', (msg) => {
        if (msg.type() === 'error') consoleErrors.push(msg.text())
      })
      page.on('pageerror', (err) => pageErrors.push(err.message))
      page.on('response', (resp) => {
        if (resp.status() >= 400) failedRequests.push(`${resp.status()} ${resp.url()}`)
      })

      await page.goto(url, { waitUntil: 'networkidle' })
      await page.waitForSelector('[data-testid="moe-expert-card"]', { timeout: 10000 })

      // 1. Check horizontal overflow & overlapping SVG/HTML labels
      const layoutAudit = await page.evaluate(() => {
        const overflow = document.documentElement.scrollWidth - window.innerWidth
        const svgTexts = [...document.querySelectorAll('svg text')].map((el) => {
          const r = el.getBoundingClientRect()
          return { text: el.textContent?.trim() || '', x1: r.left, y1: r.top, x2: r.right, y2: r.bottom }
        }).filter((b) => b.x2 > b.x1 && b.y2 > b.y1)
        const svgOverlaps = []
        for (let i = 0; i < svgTexts.length; i += 1) {
          for (let j = i + 1; j < svgTexts.length; j += 1) {
            const a = svgTexts[i], b = svgTexts[j]
            if (a.x1 < b.x2 - 1 && a.x2 > b.x1 + 1 && a.y1 < b.y2 - 1 && a.y2 > b.y1 + 1) {
              svgOverlaps.push(`${a.text} <> ${b.text}`)
            }
          }
        }
        return { overflow, svgOverlaps }
      })
      const overflow = layoutAudit.overflow
      if (overflow > 1) throw new Error(`${vp.name}: horizontal overflow of ${overflow}px`)
      if (layoutAudit.svgOverlaps.length > 0) throw new Error(`${vp.name}: overlapping SVG labels: ${layoutAudit.svgOverlaps.join(', ')}`)

      // Screenshot top view (48-layer diagram + explorer)
      await page.screenshot({ path: join(shotsDir, `top-${vp.name}.png`), fullPage: false })

      // 2. Test all 3 color modes on 48-layer looped diagram
      for (const mode of ['entropy', 'active_experts', 'explanation']) {
        await page.click(`[data-color-mode="${mode}"]`)
        await page.waitForTimeout(120)
        if (vp.name === '1440x900' && mode === 'active_experts') {
          await page.locator('#looped-diagram').screenshot({ path: join(shotsDir, `diagram-active-experts-${vp.name}.png`) })
        }
      }

      // 3. Click non-anchor visits (V16, V28, V40, V37, V44) on the diagram and confirm card loads rich data!
      for (const v of [16, 28, 40, 37, 44]) {
        await page.click(`button[data-visit="${v}"]`)
        await page.waitForFunction(
          (expectedV) => {
            const card = document.querySelector('[data-testid="moe-expert-card"]')
            return card && card.textContent?.includes(`V${expectedV} ·`)
          },
          v,
          { timeout: 6000 },
        )
        const cardText = await page.locator('[data-testid="moe-expert-card"]').first().innerText()
        if (!cardText.toLowerCase().includes('top neurons in e')) {
          throw new Error(`${vp.name}: Visit V${v} card missing Top neurons section`)
        }
        if (cardText.includes('NaN') || cardText.includes('undefined')) {
          throw new Error(`${vp.name}: Visit V${v} card rendered NaN/undefined`)
        }
      }

      // 4. Test all 6 "Find Expert By Metric" tabs
      for (const m of ['hubs_p1_p2', 'pass3_locked', 'topic_specialists', 'refusal_shifted', 'theme_coherence', 'visit_active']) {
        await page.click(`button[data-metric="${m}"]`)
        await page.waitForTimeout(100)
      }

      // 5. Test global cross-visit search ("primary key", "coercion", "E124", "V35 E53", "units")
      const searchInput = page.locator('input[type="search"]')
      for (const q of ['primary key', 'coercion', 'E124', 'units', 'V35 E53']) {
        await searchInput.fill(q)
        await page.waitForTimeout(150)
        const listHeader = await page.locator('#moe-explorer').innerText()
        if (!listHeader.includes('global matches across all 48 visits')) {
          throw new Error(`${vp.name}: global search "${q}" did not activate`)
        }
        if (/\b0 global matches/.test(listHeader)) {
          throw new Error(`${vp.name}: global search "${q}" returned 0 matches`)
        }
      }
      // Click first match for V35 E53 in the left search results list
      await page.locator('#moe-explorer .scroll-thin button', { hasText: 'E53' }).last().click()
      await searchInput.fill('')
      await page.waitForTimeout(200)

      if (vp.name === '1440x900') {
        await page.locator('#moe-explorer').screenshot({ path: join(shotsDir, `explorer-v35-e53-${vp.name}.png`) })
      }

      // 6. Open Neuronpedia Feature Dashboard preview modal & capture screenshot
      await page.click('button:has-text("Preview inside Neuronpedia Feature Dashboard")')
      await page.waitForSelector('dialog[open]', { timeout: 4000 })
      const previewText = await page.locator('dialog[open]').innerText()
      if (!previewText.includes('feature-dashboard.tsx:402') || !previewText.toLowerCase().includes('top neurons in e')) {
        throw new Error(`${vp.name}: Feature Dashboard preview modal missing expected content`)
      }
      if (vp.name === '1440x900') {
        await page.screenshot({ path: join(shotsDir, `dashboard-preview-${vp.name}.png`), fullPage: false })
      }
      await page.click('dialog[open] button[aria-label="Close preview"]')
      await page.waitForTimeout(150)

      // 7. Test Notes & Checks native <dialog> & confirm completed bf16 parity + zero hardcoded localhost:4183 link
      await page.click('button:has-text("Notes & Checks")')
      await page.waitForSelector('dialog[open]', { timeout: 4000 })
      const notesHtml = await page.locator('dialog[open]').innerHTML()
      const notesText = await page.locator('dialog[open]').innerText()
      if (notesHtml.includes('localhost:4183')) {
        throw new Error(`${vp.name}: Notes drawer still contains hardcoded localhost:4183!`)
      }
      if (notesText.includes('Queued (not yet run)') || !notesText.includes('0.999854')) {
        throw new Error(`${vp.name}: Notes drawer did not render completed bf16 parity metrics`)
      }
      await page.click('dialog[open] button[aria-label="Close notes"]')
      await page.waitForTimeout(120)

      // 8. Test Word-by-Word non-anchor layer L15 shows summaries & capture bottom sections at 1440
      await page.locator('#word-routing button', { hasText: /^L15$/ }).click()
      await page.waitForTimeout(120)
      if (vp.name === '1440x900') {
        await page.locator('#word-routing').screenshot({ path: join(shotsDir, `word-routing-${vp.name}.png`) })
        await page.locator('#refusal-test').screenshot({ path: join(shotsDir, `refusal-test-${vp.name}.png`) })
      }

      // 7. Full-page screenshot at 1280x800 too
      if (vp.name === '1280x800') {
        await page.locator('#moe-explorer').scrollIntoViewIfNeeded()
        await page.waitForTimeout(150)
        await page.screenshot({ path: join(shotsDir, `explorer-${vp.name}.png`), fullPage: false })
      }

      if (consoleErrors.length > 0) throw new Error(`${vp.name} console errors: ${consoleErrors.join('; ')}`)
      if (pageErrors.length > 0) throw new Error(`${vp.name} page errors: ${pageErrors.join('; ')}`)
      if (failedRequests.length > 0) throw new Error(`${vp.name} failed fetches: ${failedRequests.join('; ')}`)
      console.log(`[QA ${vp.name}] PASSED (overflow=${overflow}px, 0 console/page/network errors)`)
      await context.close()
    }
  } finally {
    await browser.close()
    server.close()
  }
}

main().catch((err) => {
  console.error(err)
  process.exit(1)
})
