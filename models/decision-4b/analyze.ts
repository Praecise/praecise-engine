// Scores the Decision fine-tune against its pre-registered bars (models/BARS.md section 1):
// `npx tsx decision-4b/analyze.ts <base decide_eval.json> <fine-tuned decide_eval.json>` from models/.
import { readFileSync } from 'node:fs'

const [baseFile, ftFile] = process.argv.slice(2)
const base = JSON.parse(readFileSync(baseFile, 'utf8'))
const ft = JSON.parse(readFileSync(ftFile, 'utf8'))
const n: number = base.n_items

// Wilson 95 % interval for k of n.
const wilson = (k: number, m: number) => {
  const z = 1.959964, p = k / m, d = 1 + (z * z) / m
  const c = (p + (z * z) / (2 * m)) / d, h = (z * Math.sqrt((p * (1 - p)) / m + (z * z) / (4 * m * m))) / d
  return [100 * (c - h), 100 * (c + h)].map((x) => Number(x.toFixed(1)))
}
// Exact one-sided McNemar: P(X >= b) for X ~ Bin(b + c, 1/2), b = items only the fine-tune gets right.
const mcnemar = (b: number, c: number) => {
  const m = b + c
  let p = 0, comb = 1
  for (let k = 0; k <= m; k++) { if (k >= b) p += comb; comb = (comb * (m - k)) / (k + 1) }
  return m === 0 ? 1 : p / 2 ** m
}
const right = (r: any, method: string) => {
  const out: Record<string, boolean> = {}
  for (const [id, rows] of Object.entries(r.detail as Record<string, any[]>)) { const row = rows.find((x) => x.method === method); out[id] = row.pred === row.truth }
  return out
}
const acc = (r: any, m: string) => r.methods[m].accuracy * 100
const gen = (r: any) => r.generate_and_parse_baseline.accuracy * 100
const row = (label: string, a: number) => `${label.padEnd(34)} ${a.toFixed(1).padStart(5)} %  [${wilson(Math.round((a * n) / 100), n).join(', ')}]`

const b0 = gen(base), b1 = acc(base, 'rot_all'), f = acc(ft, 'rot_all')
const rb = right(base, 'rot_all'), rf = right(ft, 'rot_all')
const onlyFt = Object.keys(rf).filter((id) => rf[id] && !rb[id]).length
const onlyBase = Object.keys(rf).filter((id) => !rf[id] && rb[id]).length
const p = mcnemar(onlyFt, onlyBase)
const kinds = Object.keys(base.methods.rot_all.accuracy_by_kind)
const kindLoss = kinds.map((k) => {
  const bk = base.methods.rot_all.accuracy_by_kind[k], fk = ft.methods.rot_all.accuracy_by_kind[k]
  return { k, n: bk.n, base: Math.round(bk.accuracy * bk.n), ft: Math.round(fk.accuracy * fk.n) }
})
const flipB = base.methods.rot_all.order_flip_rate * 100, flipF = ft.methods.rot_all.order_flip_rate * 100

console.log(`items ${n}`)
for (const m of ['fixed_1', 'rot_2', 'rot_all']) { console.log(row(`base ${m}`, acc(base, m))); console.log(row(`fine-tuned ${m}`, acc(ft, m))) }
console.log(row('base generate+parse (B0)', b0)); console.log(row('fine-tuned generate+parse', gen(ft)))
console.log(`McNemar FT vs B1 (rot_all): only FT right ${onlyFt}, only base right ${onlyBase}, one-sided p = ${p.toFixed(4)}`)
console.log(`by kind (rot_all, correct of n): ${kindLoss.map((x) => `${x.k} ${x.base}->${x.ft}/${x.n}`).join('; ')}`)
console.log(`order flip rate rot_all: base ${flipB.toFixed(1)} %, fine-tuned ${flipF.toFixed(1)} %`)
const bars = [
  [`1. FT >= max(B0,B1)+3.0 (${(Math.max(b0, b1) + 3).toFixed(1)}) and McNemar p < 0.05`, f >= Math.max(b0, b1) + 3 && p < 0.05],
  ['2. FT >= 96.1 % (146 of 152)', Math.round((f * n) / 100) >= 146],
  ['3. no kind loses more than one item vs B1', kindLoss.every((x) => x.base - x.ft <= 1)],
  ['4. FT order-flip rate <= B1', flipF <= flipB + 1e-9],
] as const
for (const [label, ok] of bars) console.log(`${ok ? 'MET   ' : 'MISSED'} ${label}`)
console.log(`VERDICT: ${bars.every((b) => b[1]) ? 'meets its bar' : 'misses its bar: stays unreleased'}`)
