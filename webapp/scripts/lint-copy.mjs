// Checks the copy rules of the app in its own source text (not in the data bundles, whose model
// generations are shown unchanged):
//   1. none of the banned words
//   2. no em dashes or en dashes
//   3. no exclamation marks in interface prose (string literals and JSX text)
// Usage: node scripts/lint-copy.mjs
import { readdir, readFile } from 'node:fs/promises'
import { dirname, join, relative, resolve } from 'node:path'
import { fileURLToPath } from 'node:url'

const root = resolve(dirname(fileURLToPath(import.meta.url)), '..')

const BANNED_WORDS = [
  'sharp',
  'striking',
  'remarkable',
  'compelling',
  'groundbreaking',
  'transformative',
  'comprehensive',
  'crucial',
  'vital',
  'dramatically',
  'massively',
  'deeply',
  'novel',
  'completely',
]
const BANNED = new RegExp(`\\b(${BANNED_WORDS.join('|')})\\b`, 'i')
const DASHES = /[\u2013\u2014]/
// A string made only of lowercase class-name characters is a Tailwind class list, where "!"
// is the important modifier and not punctuation.
const CLASS_LIST = /^[a-z0-9\s\-:[\]/.()%#,_!&>*+=']*$/

async function walk(dir) {
  const out = []
  for (const entry of await readdir(dir, { withFileTypes: true })) {
    const path = join(dir, entry.name)
    if (entry.isDirectory()) out.push(...(await walk(path)))
    else if (/\.(ts|tsx)$/.test(entry.name) && !/\.test\.ts$/.test(entry.name)) out.push(path)
  }
  return out
}

function lineOf(source, index) {
  return source.slice(0, index).split('\n').length
}

/**
 * Splits source into string literals and the remaining code, with comments removed from the
 * code. Returns the literals with their positions and the code with literals blanked out.
 */
function scan(source) {
  const strings = []
  const code = source.split('')
  let i = 0
  const blank = (from, to) => {
    for (let k = from; k < to; k += 1) if (code[k] !== '\n') code[k] = ' '
  }
  while (i < source.length) {
    const char = source[i]
    const next = source[i + 1]
    if (char === '/' && next === '/') {
      const end = source.indexOf('\n', i)
      const stop = end === -1 ? source.length : end
      blank(i, stop)
      i = stop
    } else if (char === '/' && next === '*') {
      const end = source.indexOf('*/', i + 2)
      const stop = end === -1 ? source.length : end + 2
      blank(i, stop)
      i = stop
    } else if (char === "'" || char === '"' || char === '`') {
      let j = i + 1
      let depth = 0
      while (j < source.length) {
        if (source[j] === '\\') j += 2
        else if (char === '`' && source[j] === '$' && source[j + 1] === '{') {
          depth += 1
          j += 2
        } else if (depth > 0 && source[j] === '}') {
          depth -= 1
          j += 1
        } else if (depth === 0 && source[j] === char) break
        else if (char !== '`' && source[j] === '\n') break
        else j += 1
      }
      strings.push({ text: source.slice(i + 1, j), index: i })
      blank(i, j + 1)
      i = j + 1
    } else {
      i += 1
    }
  }
  return { strings, code: code.join('') }
}

function checkFile(path, source) {
  const problems = []
  const report = (index, message) => problems.push(`${relative(root, path)}:${lineOf(source, index)}  ${message}`)

  source.split('\n').forEach((line, row) => {
    const offset = source.split('\n').slice(0, row).join('\n').length + (row > 0 ? 1 : 0)
    const banned = line.match(BANNED)
    if (banned) report(offset, `banned word "${banned[1]}"`)
    if (DASHES.test(line)) report(offset, 'em dash or en dash')
  })

  const { strings, code } = scan(source)
  for (const literal of strings) {
    if (literal.text.includes('!') && !CLASS_LIST.test(literal.text)) {
      report(literal.index, `exclamation mark in string: ${JSON.stringify(literal.text.slice(0, 60))}`)
    }
  }
  // JSX text: prose between a closing ">" and the next "<", outside expressions.
  const jsxText = />([^<>{}]*[A-Za-z0-9]!)(?=\s|<|$)/g
  for (const match of code.matchAll(jsxText)) {
    report(match.index ?? 0, `exclamation mark in JSX text: ${JSON.stringify(match[1].trim().slice(-60))}`)
  }
  return problems
}

const files = [...(await walk(join(root, 'src'))), join(root, 'index.html')]
const problems = []
for (const file of files) {
  problems.push(...checkFile(file, await readFile(file, 'utf8')))
}

if (problems.length > 0) {
  console.error(`lint-copy: ${problems.length} problem(s)`)
  for (const problem of problems) console.error(`  ${problem}`)
  process.exit(1)
}
console.log(`lint-copy: ${files.length} files clean (no banned words, no em or en dashes, no exclamation marks in interface text)`)
