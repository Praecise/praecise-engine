// Scores the retrieval fine-tune against its pre-registered bars (models/BARS.md section 2):
// `npx tsx retrieval/analyze.ts <base.json> <fine-tuned.json> <strong-baseline.json>` from models/.
// Paired bootstrap over queries, 10,000 resamples, seed 1211.
import { readFileSync } from 'node:fs'

const [base, ft, strong] = process.argv.slice(2).map((f) => JSON.parse(readFileSync(f, 'utf8')))
let seed = 1211
const rnd = () => { seed |= 0; seed = (seed + 0x6d2b79f5) | 0; let t = Math.imul(seed ^ (seed >>> 15), 1 | seed); t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t; return ((t ^ (t >>> 14)) >>> 0) / 4294967296 }
const per = (r: any, k: string) => r.per_query.map((q: any) => q[k] as number)
const mean = (a: number[]) => a.reduce((s, x) => s + x, 0) / a.length
function bootDiff(a: number[], b: number[]) {
  const n = a.length, d: number[] = []
  for (let i = 0; i < 10000; i++) { let s = 0; for (let j = 0; j < n; j++) { const k = Math.floor(rnd() * n); s += a[k] - b[k] } d.push(s / n) }
  d.sort((x, y) => x - y)
  return [d[249], d[9749]]
}
function bootMean(a: number[]) {
  const n = a.length, d: number[] = []
  for (let i = 0; i < 10000; i++) { let s = 0; for (let j = 0; j < n; j++) s += a[Math.floor(rnd() * n)]; d.push(s / n) }
  d.sort((x, y) => x - y)
  return [d[249], d[9749]]
}
const f3 = (x: number) => x.toFixed(3)
for (const [name, r] of [['base', base], ['fine-tuned', ft], ['strong baseline', strong]] as const) {
  const nd = per(r, 'ndcg10')
  console.log(`${name.padEnd(16)} nDCG@10 ${f3(r.ndcg10)} [${bootMean(nd).map(f3).join(', ')}]  Recall@5 ${f3(r.recall5)}  MRR@10 ${f3(r.mrr10)}  (${r.queries} queries, ${r.corpus} passages)`)
}
const dB = bootDiff(per(ft, 'ndcg10'), per(base, 'ndcg10'))
const dS = bootDiff(per(ft, 'ndcg10'), per(strong, 'ndcg10'))
console.log(`FT - base nDCG@10 ${f3(ft.ndcg10 - base.ndcg10)} [${dB.map(f3).join(', ')}]; FT - strong ${f3(ft.ndcg10 - strong.ndcg10)} [${dS.map(f3).join(', ')}]`)
const bars = [
  ['1. FT nDCG@10 >= base + 0.030 and the paired interval of the difference above 0', ft.ndcg10 >= base.ndcg10 + 0.03 && dB[0] > 0],
  ['2. FT nDCG@10 >= strong baseline', ft.ndcg10 >= strong.ndcg10],
  ['3. FT Recall@5 >= base', ft.recall5 >= base.recall5],
] as const
for (const [label, ok] of bars) console.log(`${ok ? 'MET   ' : 'MISSED'} ${label}`)
console.log(`VERDICT: ${bars.every((b) => b[1]) ? 'meets its bar' : 'misses its bar: stays unreleased'}`)
