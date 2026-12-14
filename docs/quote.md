# Quotes: what a set of decisions would cost now

`praecise_runtime::quote` prices a set of typed questions about one state before any is run. It is
for a caller that can run them more than one way and wants the cheapest that meets its deadline on
this machine at this moment.

## Status

Built and unit tested against the admission scheduler and its cost model. It is a library call:
nothing in this repository serves it over a network. A host that serves `decide` can answer
`POST /quote` with it; the harness's `askQuote` speaks that shape and treats an endpoint that does
not serve it as an ordinary endpoint.

## The three paths

| path | what runs | tokens processed |
|---|---|---|
| `separate` | every question in its own request | `questions * state + sum(question)` |
| `grouped` | one request; the state is prefilled once, saved, and restored for each question | `state + sum(question)`, plus one restore per question |
| `grouped_in_place` | one request; the state stays in the sequence (`DecideConfig::prefix_in_place`) | `state + sum(question)` |

`Offers` says which the loaded backend can do (`save_restore`, `in_place`), how many bytes of state
a token takes, and the measured restore rate. A path that is not offered is not quoted.

## Request and answer

```json
{"evidence": "tenant-a:msg-42", "state_version": 3, "state_tokens": 2000,
 "question_tokens": [100, 100, 100], "paths": ["grouped", "grouped_in_place"],
 "deadline_ms": 3000, "batch": false}
```

```json
{"evidence": "tenant-a:msg-42", "state_version": 3, "issued_ms": 1000, "expires_ms": 1500,
 "queue_ms": 0, "samples": 14,
 "paths": [
   {"path": "grouped_in_place", "input_tokens": 2300, "runtime_ms": 548, "memory_bytes": 308700000, "meets_deadline": true},
   {"path": "grouped", "input_tokens": 2300, "runtime_ms": 2385, "memory_bytes": 602700000, "meets_deadline": true}
 ]}
```

The figures in the example are illustrative.

- `evidence` is an identifier, never the text: letters, digits and `._:-`, at most 128 bytes.
  Anything else is refused, so a prompt cannot end up in what is scheduled or logged.
- `queue_ms` is the scheduler's own answer for a request arriving now (`Scheduler::decide`): 0 when
  a slot is free, its estimate when the request would wait. When it would be refused,
  `retry_after_ms` is set and `Quote::best` returns nothing.
- `runtime_ms` is the tokens at the cost model's prefill rate (`CostModel::predict`). For `grouped`
  the restores are added at the measured restore rate; without one, `copy_unpriced` is true and the
  copy is not in the figure.
- `memory_bytes` is the sequence at its widest, and for `grouped` the saved state beside it.
- `samples` is what the rates rest on, as the cost model counts it: 0 is its built-in prior, 1 is
  rates an operator configured, more is requests completed on this machine. There is no error bar:
  the cost model keeps a running mean and no variance, and the quote does not invent one.
- `meets_deadline` compares queue plus runtime with the deadline. Paths come cheapest first.

`Quote::is_stale(now_ms, state_version)` is true once the quote has expired or the evidence has
moved to another version. Asking reserves nothing and changes nothing in the scheduler; a quote is
an estimate, and the caller's own approvals, privacy rules and limits are not its business.

## Making room

Fitting in memory is not the whole price of a placement. `displacement_ms(displaced, prefill_rate,
restore_rates)` is the time expected to be lost bringing displaced work back: for each piece, the
cheaper of processing its tokens again and restoring its saved state, weighted by how likely it is
to be needed again. `worth_displacing(saving_ms, ...)` is true when the new work saves more than
that. The likelihood is the caller's estimate.

## Not built

- A network route. The call is a library function.
- An uncertainty figure. `samples` says what the rates rest on and nothing more.
- Packing the questions of one request into parallel sequences over one shared prefix, and reading
  only the label rows of the output head. Neither is implemented or measured here.
