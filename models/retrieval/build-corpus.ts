// Builds the passage corpus for the Praecise retrieval model from Praecise's own documentation:
// `npx tsx retrieval/build-corpus.ts <root>` from models/, where <root> holds clones of
// praecise-engine, praecise-console, praecise-cloud-website and rivier.
// Passages are heading sections of Markdown files, merged or cut to 60..260 words.
// Documents are split 60/40 into train and test by a seeded draw; eval queries target test documents only,
// training pairs come from train documents only.
import { readFileSync, writeFileSync, readdirSync, statSync, mkdirSync } from 'node:fs'
import { join, relative } from 'node:path'
import { createHash } from 'node:crypto'

const root = process.argv[2]
const sources: [string, string, (f: string) => boolean][] = [
  ['engine', 'praecise-engine/docs', () => true],
  ['console', 'praecise-console/docs', () => true],
  ['cloud-blog', 'praecise-cloud-website/src/content/blog', () => true],
  // Rivier product docs only: research notes, audits, runbooks and design records are left out.
  ['rivier', 'rivier/docs', (f) => !/research|frontier|audit|runbook|report|GOVERNING|DESIGN|gap|brand|alignment/i.test(f)],
]
const walk = (d: string): string[] => readdirSync(d).flatMap((n) => { const p = join(d, n); return statSync(p).isDirectory() ? walk(p) : p.endsWith('.md') ? [p] : [] })
const words = (s: string) => s.split(/\s+/).filter(Boolean)

type Passage = { id: string; doc: string; source: string; heading: string; text: string; split: 'train' | 'test' }
const passages: Passage[] = []
let seed = 1211
const rnd = () => { seed |= 0; seed = (seed + 0x6d2b79f5) | 0; let t = Math.imul(seed ^ (seed >>> 15), 1 | seed); t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t; return ((t ^ (t >>> 14)) >>> 0) / 4294967296 }

for (const [source, dir, keep] of sources) {
  for (const file of walk(join(root, dir)).sort()) {
    const doc = relative(root, file)
    if (!keep(doc)) continue
    const split = rnd() < 0.6 ? 'train' : 'test'
    const body = readFileSync(file, 'utf8').replace(/^---[\s\S]*?\n---\n/, '').replace(/```[\s\S]*?```/g, ' ').replace(/<[^>]+>/g, ' ')
    const title = (body.match(/^#\s+(.+)$/m)?.[1] ?? doc).trim()
    const sections: [string, string][] = []
    let head = title, buf: string[] = []
    for (const line of body.split('\n')) {
      const m = line.match(/^#{1,4}\s+(.+)$/)
      if (m) { if (buf.join(' ').trim()) sections.push([head, buf.join('\n')]); head = m[1].trim(); buf = [] } else buf.push(line)
    }
    if (buf.join(' ').trim()) sections.push([head, buf.join('\n')])
    // merge short sections forward, cut long ones
    let carry: [string, string] | null = null
    const out: [string, string][] = []
    for (const [h, t] of sections) {
      const cur: [string, string] = carry ? [carry[0], `${carry[1]}\n${h}\n${t}`] : [h, t]
      if (words(cur[1]).length < 60) { carry = cur; continue }
      carry = null
      const w = words(cur[1])
      for (let i = 0; i < w.length; i += 220) out.push([cur[0], w.slice(i, i + 260).join(' ')])
    }
    if (carry && words(carry[1]).length >= 25) out.push([carry[0], words(carry[1]).join(' ')])
    // Praecise's corpus never carries other brands' names: such passages are dropped.
    out.forEach(([h, t], i) => !/tenzro|living worlds|ipnops|lisgen|livgens/i.test(`${title} ${h} ${t}`) && passages.push({ id: `${source}:${createHash('sha1').update(`${doc}#${i}`).digest('hex').slice(0, 10)}`, doc, source, heading: h.slice(0, 120), text: `${title} - ${h}\n${t}`, split }))
  }
}
mkdirSync('out', { recursive: true })
writeFileSync('out/corpus.jsonl', passages.map((p) => JSON.stringify(p)).join('\n') + '\n')
const count = (s: string) => passages.filter((p) => p.split === s).length
const docs = (s: string) => new Set(passages.filter((p) => p.split === s).map((p) => p.doc)).size
console.log(JSON.stringify({ passages: passages.length, train: count('train'), test: count('test'), trainDocs: docs('train'), testDocs: docs('test'), bySource: Object.fromEntries(sources.map(([s]) => [s, passages.filter((p) => p.source === s).length])) }))
