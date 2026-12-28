// Takes one screenshot of a running preview or dev server with the system Chrome.
// Usage: node scripts/shot.mjs <url> <out.png> [width] [height] [--full]
import { chromium } from 'playwright-core'

const [url, out, width = '1440', height = '900', ...flags] = process.argv.slice(2)
if (!url || !out) {
  console.error('Usage: node scripts/shot.mjs <url> <out.png> [width] [height] [--full]')
  process.exit(1)
}

const browser = await chromium.launch({ channel: 'chrome', headless: true })
try {
  const page = await browser.newPage({ viewport: { width: Number(width), height: Number(height) }, deviceScaleFactor: 2 })
  const problems = []
  page.on('console', (message) => {
    if (message.type() === 'error') problems.push(`console: ${message.text()}`)
  })
  page.on('pageerror', (error) => problems.push(`pageerror: ${error.message}`))
  await page.goto(url, { waitUntil: 'networkidle' })
  await page.evaluate(() => document.fonts.ready)
  await page.waitForTimeout(300)
  await page.screenshot({ path: out, fullPage: flags.includes('--full') })
  for (const problem of problems) console.error(problem)
  console.log(`saved ${out}`)
} finally {
  await browser.close()
}
