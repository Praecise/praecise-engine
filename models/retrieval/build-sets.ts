// Builds the retrieval eval set and training pairs: `npx tsx retrieval/build-sets.ts` from models/
// after build-corpus.ts. Eval: retrieval/queries-v1.tsv (queries written for this job, one per sampled
// test-split passage; the passage it was written from is the judged relevant passage).
// Training pairs come from train-split documents only: (a) "document title - section heading" as the query
// for its passage, (b) inverse cloze: one sentence of a passage as the query, the passage without it as the positive.
import { readFileSync, writeFileSync } from 'node:fs'
import { createHash } from 'node:crypto'

type P = { id: string; doc: string; source: string; heading: string; text: string; split: string }
const corpus: P[] = readFileSync('out/corpus.jsonl', 'utf8').trim().split('\n').map((l) => JSON.parse(l))
const ids: string[] = JSON.parse(readFileSync('out/eval-passage-ids.json', 'utf8'))
const queries = readFileSync('retrieval/queries-v1.tsv', 'utf8').trim().split('\n').map((l) => { const [i, q] = l.split('\t'); return { qid: `q${i}`, query: q, relevant: [ids[Number(i)]] } })
for (const q of queries) { const p = corpus.find((c) => c.id === q.relevant[0]); if (!p || p.split !== 'test') throw new Error(`bad judgment ${q.qid}`) }
const evalBody = JSON.stringify({ version: 'retrieval-eval-v1', note: 'Queries written for this job over test-split passages of Praecise documentation; one judged relevant passage per query; other passages unjudged.', queries })
writeFileSync('out/retrieval-eval-v1.json', evalBody)

let seed = 1211
const rnd = () => { seed |= 0; seed = (seed + 0x6d2b79f5) | 0; let t = Math.imul(seed ^ (seed >>> 15), 1 | seed); t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t; return ((t ^ (t >>> 14)) >>> 0) / 4294967296 }
const pairs: { query: string; positive: string; kind: string }[] = []
for (const p of corpus.filter((c) => c.split === 'train')) {
  const [titleLine, ...rest] = p.text.split('\n')
  const body = rest.join(' ')
  pairs.push({ query: titleLine, positive: body, kind: 'heading' })
  const sents = body.split(/(?<=[.!?])\s+/).filter((s) => s.split(/\s+/).length >= 8 && s.split(/\s+/).length <= 40 && !/\|/.test(s))
  if (sents.length >= 3) {
    const s = sents[Math.floor(rnd() * sents.length)]
    pairs.push({ query: s, positive: `${titleLine}\n${body.replace(s, ' ')}`, kind: 'cloze' })
  }
}
const trainBody = JSON.stringify({ version: 'retrieval-train-v1', pairs })
writeFileSync('out/retrieval-train-v1.json', trainBody)
const h = (s: string) => createHash('sha256').update(s).digest('hex')
console.log(JSON.stringify({ queries: queries.length, pairs: pairs.length, heading: pairs.filter((p) => p.kind === 'heading').length, cloze: pairs.filter((p) => p.kind === 'cloze').length, evalSha: h(evalBody), trainSha: h(trainBody), corpusSha: h(readFileSync('out/corpus.jsonl', 'utf8')) }))
