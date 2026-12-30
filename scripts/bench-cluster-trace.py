#!/usr/bin/env python3
"""Replay an operator's JSONL trace in one cluster. Print only aggregate timings."""
import argparse
import collections
import json
import math
from pathlib import Path
import subprocess
import time


def summary(values):
    ordered = sorted(values)
    return {f"p{p}": ordered[math.ceil(p * len(ordered) / 100) - 1]
            for p in (50, 95, 99)} if values else None


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--binary", default="target/release/praecise-cluster")
    parser.add_argument("--plan", required=True)
    parser.add_argument("--trace", type=Path, required=True)
    parser.add_argument("--warmup", type=int, default=0, help="exclude first N requests")
    args = parser.parse_args()
    times = collections.defaultdict(list)
    first = collections.defaultdict(list)
    routes = collections.Counter()
    errors = retries = completed = missed = 0
    costs = []
    with args.trace.open("rb") as trace, subprocess.Popen([args.binary, args.plan, "--stream", "--hash-media"],
                          stdin=subprocess.PIPE, stdout=subprocess.PIPE) as proc:
        for index, line in enumerate(trace):
            job = json.loads(line)
            kind = job["task"]["kind"]
            policy = job.get("policy", {})
            if kind == "text" and policy.get("prompt_tokens", 0) >= 16384:
                kind = "long_prefill"
            start = time.perf_counter_ns()
            proc.stdin.write(line.rstrip() + b"\n")
            proc.stdin.flush()
            ttft = None
            while True:
                result = json.loads(proc.stdout.readline())
                elapsed = round((time.perf_counter_ns() - start) / 1e6, 3)
                if "piece" not in result:
                    break
                if ttft is None:
                    ttft = elapsed
            if not result["ok"]:
                errors += 1
                continue
            if index < args.warmup:
                continue
            if ttft is not None:
                first[kind].append(ttft)
            times[kind].append(elapsed)
            missed += elapsed > policy.get("deadline_ms", math.inf)
            route = "/".join(s["device"] for s in result["stages"])
            routes[kind, route] += 1
            completed += 1
            retries += len(result["attempts"])
            costs.extend(s["billed_micros"] for s in result["attempts"] + result["stages"])
        proc.stdin.close()
        proc.wait(timeout=30)
    print(json.dumps(dict(completed=completed, errors=errors, retries=retries,
                          late_completions=missed,
                          sum_ms=round(sum(sum(v) for v in times.values()), 3),
                          mean_micros=sum(costs)/completed if completed and None not in costs else None,
                          placements={f"{kind}/{route}": n for (kind, route), n in routes.items()},
                          total_ms={k: summary(v) for k, v in times.items()},
                          ttft_ms={k: summary(v) for k, v in first.items()})))
    if errors or not completed or proc.returncode:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
