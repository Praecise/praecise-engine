#!/usr/bin/env python3
"""Compare warm, bounded CLI queues using the same synthetic chat jobs."""
import argparse
import collections
import hashlib
import json
import subprocess
import time


def survey(seed):
    notes = " ".join(
        f"Plot {i}: {(i * 17 + seed) % 97} pine trees, {(i * 13 + seed) % 91} oaks."
        for i in range(84)
    )
    return (f"Field survey {seed}. {notes} Write a short field report in English. "
            "Describe how to improve this survey in five sentences.")


def trial(args, mode, start):
    nodes = args.nodes
    width = 1 if mode == "serial" else len(nodes)
    queue = "idle_first" if mode == "idle_first" else "estimated_finish"
    per_slot = collections.Counter()
    answers = {}
    cmd = [args.binary, args.plan, "--parallel", str(width)]
    with subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True) as proc:
        def submit(seed, target=None):
            request = {
                "model": args.model, "remote": args.remote, "route": [target] if target else [],
                "policy": {"allowed_nodes": nodes, "require_signed": args.require_signed,
                           "queue": queue, "deadline_ms": args.deadline_ms},
                "task": {"kind": "text", "chat": True, "tokens": 64, "prompt": survey(seed)},
            }
            proc.stdin.write(json.dumps(request) + "\n")
            proc.stdin.flush()

        def result():
            row = json.loads(proc.stdout.readline())
            if not row["ok"] or row["attempts"] or len(row["stages"]) != 1:
                raise RuntimeError("expected one successful stage per prompt")
            return row

        for i, node in enumerate(nodes):
            submit(-i - 1, node)
            if result()["index"] != i:
                raise RuntimeError("warmup order")

        def receive():
            row = result()
            index = row["index"] - len(nodes)
            text = row["value"]["answer"].strip()
            slot = nodes.index(row["stages"][0]["node"])
            if not text or index in answers or not 0 <= index < args.jobs:
                raise RuntimeError("empty answer or invalid index")
            answers[index] = hashlib.sha256(text.encode()).digest()
            per_slot[slot] += 1

        t0 = time.perf_counter()
        for i in range(args.jobs):
            submit(start + i, nodes[0] if mode == "serial" else None)
            if i + 1 >= width:
                receive()
        for _ in range(args.jobs - len(answers)):
            receive()
        elapsed = time.perf_counter() - t0
        proc.stdin.close()
        if proc.wait():
            raise RuntimeError("controller failed")
    return answers, {"seconds": elapsed, "assignments": [per_slot[i] for i in range(len(nodes))]}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--binary", default="target/release/praecise-cluster")
    parser.add_argument("--plan", required=True)
    parser.add_argument("--model", required=True)
    parser.add_argument("--nodes", nargs="+", required=True, help="first is the serial control")
    parser.add_argument("--remote", action="store_true", help="permit listed SSH peers for this test")
    parser.add_argument("--require-signed", action="store_true")
    parser.add_argument("--jobs", type=int, default=24, help="prompts per round per mode")
    parser.add_argument("--rounds", type=int, default=3)
    parser.add_argument("--deadline-ms", type=int, default=44000)
    args = parser.parse_args()
    if not 2 <= len(set(args.nodes)) == len(args.nodes) <= 32:
        parser.error("provide two to 32 distinct slots")
    if args.jobs < len(args.nodes) or args.rounds < 1 or args.deadline_ms < 1:
        parser.error("use positive limits and at least one job per slot")
    modes = ["serial", "estimated_finish", "idle_first"]
    for block in range(args.rounds):
        samples = {}
        for mode in modes:
            samples[mode] = trial(args, mode, block * args.jobs)
        control = samples["serial"][0]
        for mode, (answers, stats) in samples.items():
            matched = sum(control[i] == digest for i, digest in answers.items())
            print(json.dumps(dict(round=block, mode=mode, jobs=args.jobs, matched=matched, **stats)), flush=True)
        modes = modes[1:] + modes[:1]


if __name__ == "__main__":
    main()
