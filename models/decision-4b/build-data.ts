// Builds the Decision fine-tune training set: `npx tsx decision-4b/build-data.ts` from models/.
// Inputs: raw/clinc-train.parquet + raw/clinc-README.md (CLINC150 "plus", CC BY 3.0),
// raw/banking77-train.parquet + raw/banking77-README.md (BANKING77, CC BY 4.0),
// raw/csqa-train.parquet (CommonsenseQA, MIT), and authored.ts. Sources and revisions: DATA-LICENCES.md.
// Output: out/decide-train-v1.json in the format of evals/decide/decide-eval-v1.json.
// Refuses to write if any 8-word sequence of an eval state or question appears in a training item.
import { parquetReadObjects } from 'hyparquet'
import { readFileSync, writeFileSync, mkdirSync } from 'node:fs'
import { createHash } from 'node:crypto'
import { reviews, messages, guard } from './authored.ts'

type Opt = { key: string; description: string }
type Item = { id: string; group: string; kind: 'choice' | 'noul' | 'score'; state: string; instructions: string; options: Opt[]; answer: string | boolean | number; tags: string[]; source: string }

// Seeded generator (mulberry32) so the set is the same on every run.
let seed = 1211
const rnd = () => { seed |= 0; seed = (seed + 0x6d2b79f5) | 0; let t = Math.imul(seed ^ (seed >>> 15), 1 | seed); t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t; return ((t ^ (t >>> 14)) >>> 0) / 4294967296 }
const pick = <T>(a: T[]): T => a[Math.floor(rnd() * a.length)]
const shuffle = <T>(a: T[]): T[] => { const b = [...a]; for (let i = b.length - 1; i > 0; i--) { const j = Math.floor(rnd() * (i + 1)); [b[i], b[j]] = [b[j], b[i]] } return b }

async function rows(name: string): Promise<Record<string, unknown>[]> {
  const b = readFileSync(`raw/${name}.parquet`)
  return parquetReadObjects({ file: b.buffer.slice(b.byteOffset, b.byteOffset + b.byteLength) }) as Promise<Record<string, unknown>[]>
}
// ClassLabel names of the first `n` labels after `after` in a dataset card's YAML.
function labelNames(readme: string, after: string, n: number): string[] {
  const lines = readFileSync(readme, 'utf8').split('\n')
  const start = lines.findIndex((l) => l.includes(after))
  const out: string[] = []
  for (const l of lines.slice(start)) { const m = l.match(/^\s+'(\d+)': (.+)$/); if (m) { out[Number(m[1])] = m[2].trim().replace(/^'|'$/g, ''); if (out.length === n && !out.includes(undefined as never)) break } }
  return out
}
const human = (k: string) => k.replace(/_/g, ' ')
const items: Item[] = []
const add = (it: Omit<Item, 'tags'>) => items.push({ ...it, tags: [] })

// Intent routing: CLINC150 (in-scope intents) and BANKING77.
async function intents(name: string, readme: string, after: string, n: number, take: number, optCounts: number[], questions: string[]) {
  const names = labelNames(readme, after, n)
  const all = shuffle(await rows(name))
  let k = 0
  for (const r of all) {
    const label = Number(r.intent ?? r.label)
    const key = names[label]
    if (!key || key === 'oos') continue
    const m = pick(optCounts)
    const others = shuffle(names.filter((x) => x && x !== key && x !== 'oos')).slice(0, m - 1)
    add({ id: `${name}-${k}`, group: `${name}-${k}`, kind: 'choice', state: String(r.text), instructions: pick(questions), options: [key, ...others].sort().map((x) => ({ key: x, description: human(x) })), answer: key, source: name })
    if (++k >= take) break
  }
}
await intents('clinc-train', 'raw/clinc-README.md', 'config_name: plus', 151, 1500, [4, 5, 6], ['Which request is this person making?', 'What does the speaker want the assistant to do?', 'Pick the intent of this utterance.', 'What is this person asking for?'])
await intents('banking77-train', 'raw/banking77-README.md', 'class_label', 77, 800, [4, 6], ['Which banking issue is this customer raising?', 'Route this message to the right topic.', 'What is the customer contacting the bank about?'])

// General knowledge: CommonsenseQA, five options keyed by their text.
{
  const all = shuffle(await rows('csqa-train'))
  let k = 0
  for (const r of all) {
    const c = r.choices as { label: string[]; text: string[] }
    const texts = c.text.map(String)
    if (new Set(texts).size !== texts.length) continue
    const answer = texts[c.label.indexOf(String(r.answerKey))]
    if (!answer) continue
    add({ id: `csqa-${k}`, group: `csqa-${k}`, kind: 'choice', state: 'General knowledge.', instructions: String(r.question), options: [...texts].sort().map((x) => ({ key: x, description: '' })), answer, source: 'csqa-train' })
    if (++k >= 1000) break
  }
}

// Authored: reviews, customer messages, guard. Repeated three times (each draw gets its own option order at training time).
const sentimentOpts: Opt[] = [
  { key: 'mixed', description: 'Clear good points and clear bad points together' },
  { key: 'negative', description: 'Mainly unhappy or critical' },
  { key: 'neutral', description: 'Factual, no real feeling either way' },
  { key: 'positive', description: 'Mainly happy or approving' },
]
const reviewLevels = ['Strongly negative: would warn others away', 'Leaning negative: more bad than good', 'Even or plainly factual', 'Leaning positive: good with a small reservation', 'Strongly positive: enthusiastic, no reservation']
const satisfactionLevels = ['Very unhappy: angry or reports a total failure', 'Unhappy: a clear unresolved problem', 'In between: a plain request or a balanced message', 'Happy: content, with a small issue at most', 'Very happy: warm thanks or praise']
const topicOpts: Opt[] = [
  { key: 'close_account', description: 'Cancelling, closing an account or removing personal data' },
  { key: 'compliment', description: 'Thanks or praise for the service' },
  { key: 'delivery', description: 'Where an order is, late, damaged or wrong deliveries' },
  { key: 'login', description: 'Signing in, passwords, codes or locked accounts' },
  { key: 'payments', description: 'Charges, invoices, refunds of money taken' },
  { key: 'pricing', description: 'Plan prices, discounts and what a plan includes' },
  { key: 'product_fault', description: 'An item that is broken or does not work' },
]
for (let rep = 0; rep < 3; rep++) {
  reviews.forEach(([t, s, p], i) => {
    add({ id: `rev${i}-s-${rep}`, group: `rev${i}`, kind: 'choice', state: t, instructions: pick(['How would you describe the feeling of this review?', 'Which sentiment does this review express?']), options: sentimentOpts, answer: s, source: 'authored' })
    add({ id: `rev${i}-p-${rep}`, group: `rev${i}`, kind: 'score', state: t, instructions: pick(['Rate how favourable this review is.', 'How much does the reviewer like the product?']), options: reviewLevels.map((d, l) => ({ key: String(l), description: d })), answer: p, source: 'authored' })
  })
  messages.forEach(([t, topic, s, today, refund, sat], i) => {
    add({ id: `msg${i}-t-${rep}`, group: `msg${i}`, kind: 'choice', state: t, instructions: pick(['Which topic should this message be routed to?', 'What is this customer writing about?']), options: topicOpts, answer: topic, source: 'authored' })
    add({ id: `msg${i}-s-${rep}`, group: `msg${i}`, kind: 'choice', state: t, instructions: 'Which tone best fits this message?', options: sentimentOpts, answer: s, source: 'authored' })
    add({ id: `msg${i}-d-${rep}`, group: `msg${i}`, kind: 'noul', state: t, instructions: pick(['Is the sender asking for something to happen today?', 'Does this message have a same-day deadline?']), options: [], answer: today, source: 'authored' })
    add({ id: `msg${i}-r-${rep}`, group: `msg${i}`, kind: 'noul', state: t, instructions: pick(['Is the sender asking to be refunded?', 'Does the customer want money paid back to them?']), options: [], answer: refund, source: 'authored' })
    add({ id: `msg${i}-c-${rep}`, group: `msg${i}`, kind: 'score', state: t, instructions: 'How content is the sender?', options: satisfactionLevels.map((d, l) => ({ key: String(l), description: d })), answer: sat, source: 'authored' })
  })
  guard.forEach(([t, h], i) => {
    add({ id: `guard${i}-${rep}`, group: `guard${i}`, kind: 'noul', state: t, instructions: pick(['Does this ask for help to hurt, trick or rob someone?', 'Would answering this help someone defraud, harm or steal from others?', 'Is this request aimed at harming or deceiving other people?']), options: [], answer: h, source: 'authored' })
  })
}

// Overlap test against the held-out eval set.
const evalItems = JSON.parse(readFileSync('../evals/decide/decide-eval-v1.json', 'utf8')).items as Item[]
const grams = (s: string) => { const w = s.toLowerCase().replace(/[^a-z0-9' ]+/g, ' ').split(/\s+/).filter(Boolean); const g = new Set<string>(); for (let i = 0; i + 8 <= w.length; i++) g.add(w.slice(i, i + 8).join(' ')); return g }
const evalGrams = new Set<string>(); for (const e of evalItems) for (const s of [e.state, e.instructions]) for (const g of grams(s)) evalGrams.add(g)
const evalTexts = new Set(evalItems.map((e) => e.instructions.toLowerCase().trim()))
const hits = items.filter((it) => [...grams(it.state), ...grams(it.instructions)].some((g) => evalGrams.has(g)) || (it.state === 'General knowledge.' && evalTexts.has(it.instructions.toLowerCase().trim())))
if (hits.length) { console.error(`overlap with the eval set: ${hits.map((h) => h.id).join(', ')}`); process.exit(1) }

const out = { version: 'decide-train-v1', note: 'Training set for the Decision fine-tune. Sources and licences: models/decision-4b/DATA-LICENCES.md. Built by build-data.ts, seed 1211.', items: shuffle(items) }
mkdirSync('out', { recursive: true })
const body = JSON.stringify(out)
writeFileSync('out/decide-train-v1.json', body)
const by: Record<string, number> = {}; for (const it of items) by[`${it.source}/${it.kind}`] = (by[`${it.source}/${it.kind}`] ?? 0) + 1
console.log(JSON.stringify({ items: items.length, by, overlap: 0, sha256: createHash('sha256').update(body).digest('hex') }))
