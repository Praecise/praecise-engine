#!/usr/bin/env python3
"""Compare warm greedy jobs over persistent workers or a loopback completions API."""
import argparse
import hashlib
import http.client
import json
import math
import subprocess
import time
from pathlib import Path


def elapsed(start):
    return round((time.perf_counter_ns() - start) / 1e6, 3)


def percentiles(values):
    values = sorted(values)
    return {f"p{p}": values[math.ceil(p * len(values) / 100) - 1] for p in (50, 95, 99)}


def cluster(proc, job):
    body = (json.dumps(job) + "\n").encode()
    output = bytearray()
    first = None
    start = time.perf_counter_ns()
    proc.stdin.write(body)
    proc.stdin.flush()
    while True:
        r = json.loads(proc.stdout.readline())
        if "piece" not in r:
            break
        if first is None:
            first = elapsed(start)
        output.extend(r["piece"])
    total = elapsed(start)
    if not r["ok"] or first is None:
        raise RuntimeError("no complete stream")
    charges = [s["billed_micros"] for s in r["attempts"] + r["stages"]]
    charge = None if None in charges else sum(charges)
    return first, total, output, r["value"]["tokens"], charge, len(r["attempts"])


def direct(conn, job, model, llama):
    task = job["task"]
    req = dict(model=model, prompt=task["prompt"], max_tokens=task["tokens"],
               temperature=0, stream=True)
    if llama:
        req["cache_prompt"] = False
    output = bytearray()
    first = None
    start = time.perf_counter_ns()
    conn.request("POST", "/v1/completions", json.dumps(req), {"Content-Type": "application/json", "Connection": "close"})
    response = conn.getresponse()
    if response.status != 200:
        raise RuntimeError("completions endpoint refused request")
    done = False
    for line in response:
        if not line.startswith(b"data:"):
            continue
        data = line[5:].strip()
        if data == b"[DONE]":
            done = True
            continue
        for choice in json.loads(data)["choices"]:
            if choice.get("text"):
                if first is None:
                    first = elapsed(start)
                output.extend(choice["text"].encode())
    conn.close()
    if not done or first is None:
        raise RuntimeError("incomplete stream")
    return first, elapsed(start), output, None, None, 0


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--plan")
    source.add_argument("--loopback-port", type=int)
    parser.add_argument("--llama", action="store_true", help="disable llama.cpp prompt cache")
    parser.add_argument("--model", help="served model ID on loopback")
    parser.add_argument("--job", type=Path, required=True)
    parser.add_argument("--routes", nargs="+", default=["auto"])
    parser.add_argument("--binary", default="target/release/praecise-cluster")
    parser.add_argument("--runs", type=int, default=100)
    parser.add_argument("--warmup", type=int, default=2)
    parser.add_argument("--expect", help="SHA-256 of reference completion bytes")
    args = parser.parse_args()
    job = json.loads(args.job.read_text())
    if (args.runs < 1 or args.warmup < 1 or job["task"]["kind"] != "text"
            or job["task"].get("chat") or (args.plan is None and
            (not args.model or args.routes != ["auto"] or not job.get("remote")))):
        parser.error("use a raw text job and positive counts, with remote consent and model for HTTP")
    expected = args.expect
    tokens = None
    for i, route in enumerate(args.routes):
        job["route"] = [] if route == "auto" else route.split(",")
        proc = conn = None
        samples = []
        failures = mismatches = retries = 0
        try:
            if args.plan:
                proc = subprocess.Popen([args.binary, args.plan, "--stream"],
                                        stdin=subprocess.PIPE, stdout=subprocess.PIPE)
            else:
                conn = http.client.HTTPConnection("127.0.0.1", args.loopback_port, timeout=120)
            for n in range(args.runs + args.warmup):
                try:
                    first, total, output, ids, cost, attempts = (
                        cluster(proc, job) if proc else direct(conn, job, args.model, args.llama))
                except (RuntimeError, ValueError, OSError, http.client.HTTPException):
                    failures += 1
                    if conn:
                        conn.close()
                    continue
                digest = hashlib.sha256(output).hexdigest()
                if expected is None:
                    expected = digest
                if tokens is None:
                    tokens = ids
                if digest != expected or ids != tokens:
                    mismatches += 1
                if n >= args.warmup:
                    samples.append((first, total, cost))
                    retries += attempts
        finally:
            if proc:
                proc.stdin.close()
                proc.wait(timeout=30)
                proc.stdout.close()
            if conn:
                conn.close()
        report = dict(placement=i + 1, completed=len(samples), failures=failures,
                      mismatches=mismatches, retries=retries, reference_sha256=expected)
        if samples:
            ttft, times, costs = zip(*samples)
            report.update(ttft_ms=percentiles(ttft), total_ms=percentiles(times),
                          mean_micros=None if None in costs else sum(costs) / len(costs))
        print(json.dumps(report), flush=True)
        if failures or mismatches or (proc and proc.returncode):
            raise SystemExit(1)


if __name__ == "__main__":
    main()
