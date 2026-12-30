#!/usr/bin/env python3
"""Emit the public workload. No network or file access."""
import argparse
import json

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("workload", choices=["short", "long", "mix"])
parser.add_argument("--remote", action="store_true", help="permit remote processing")
args = parser.parse_args()


def job(kind, **fields):
    return dict(model="demo", remote=args.remote, task=dict(kind=kind, **fields))


short = job("text", tokens=16, prompt=(
    "Continue the numbered sequence with a new number on every line through 100.\n"
    + "".join(f"{i}\n" for i in range(1, 13))))
long = job("text", tokens=4, prompt=" test" * 16384 + "\nCount from one.\n1\n2\n3\n")
long["policy"] = dict(prompt_tokens=16395)
decision = job("decide", request=dict(model="demo", state="The door is open.",
                                      questions=dict(q=dict(type="noul",
                                                            instructions="Is the door open?"))))
video = job("video", prompt="A small red boat", width=96, height=64, frames=9,
            steps=3, fps=24.0, seed=11, guidance=5.0)
video["model"] = "clip"
if args.remote:
    video["route"] = ["encoder", "denoiser", "decoder"]
if args.workload == "mix":
    short["policy"] = dict(prompt_tokens=39)
    warm = dict(long, route=["gpu"]) if args.remote else long
    jobs = [short, warm, video, decision] + [
        decision, short, long, decision, video, decision, short, long, short, decision
    ] * 10
else:
    jobs = [short if args.workload == "short" else long]
for item in jobs:
    print(json.dumps(item))
