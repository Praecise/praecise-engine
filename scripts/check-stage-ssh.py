#!/usr/bin/env python3
"""Compare a two-host GGUF layer pipeline with local inference over SSH.

Build the same layer_pipeline integration test on both hosts and stage
identical weights first. This tool transfers neither files nor credentials.
Only use trusted hosts. The fixture authenticates via the SSH tunnel.
"""
import argparse
import os
from pathlib import Path
import re
import shlex
import socket
import subprocess


def run(args):
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
    addr = f"127.0.0.1:{port}"
    env = dict(os.environ, PRAECISE_TEST_KV_MODEL=str(args.model.resolve()),
               PRAECISE_TEST_GPU_LAYERS=str(args.gpu_layers),
               PRAECISE_PIPELINE_TEST_REMOTE=addr,
               PRAECISE_PIPELINE_TEST_TOKENS=str(args.tokens),
               PRAECISE_PIPELINE_TEST_COMPARE=str(args.pairs))
    flags = ["--exact", "--ignored", "--nocapture", "--test-threads=1"]
    driver = subprocess.Popen([args.test.resolve(), "remote_stage_matches_one_process", *flags],
                              env=env, stdout=subprocess.PIPE, text=True)
    try:
        for line in driver.stdout:
            if "PLAN=" in line:
                plan = line.split("PLAN=", 1)[1].strip()
                break
        else:
            raise RuntimeError("local driver exited before producing a plan")
        if addr not in plan:
            raise RuntimeError("unexpected address in pipeline plan")
        # The test fixture uses a dummy signer. Both ends bind loopback only.
        # EOF on the SSH channel stops the temporary stage after the test.
        command = f"""
export PRAECISE_TEST_KV_MODEL={shlex.quote(args.remote_model)}
export PRAECISE_TEST_GPU_LAYERS={args.gpu_layers} PRAECISE_PIPELINE_TEST_STAGE=1
export PRAECISE_PIPELINE_TEST_PLAN={shlex.quote(plan)}
{shlex.quote(args.remote_test)} stage_process {' '.join(flags)} &
pid=$!
trap 'kill "$pid" 2>/dev/null || true' EXIT HUP INT TERM
read finish || true
"""
        cmd = ["ssh", "-T", "-oBatchMode=yes", "-oStrictHostKeyChecking=yes",
               "-oConnectTimeout=10", "-oForwardAgent=no", "-oExitOnForwardFailure=yes",
               "-L", f"{addr}:{addr}", args.alias, command]
        tunnel = subprocess.Popen(cmd, stdin=subprocess.PIPE)
        try:
            output, _ = driver.communicate(timeout=args.timeout)
            print(output, end="")
            if driver.returncode:
                raise RuntimeError("pipeline parity test failed")
        finally:
            tunnel.stdin.close()
            try:
                tunnel.wait(timeout=10)
            except subprocess.TimeoutExpired:
                tunnel.kill()
                tunnel.wait()
    finally:
        if driver.poll() is None:
            driver.kill()
            driver.wait()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("alias", help="known SSH alias")
    parser.add_argument("test", type=Path, help="local layer_pipeline test executable")
    parser.add_argument("model", type=Path)
    parser.add_argument("remote_test", help="absolute executable path on the worker")
    parser.add_argument("remote_model", help="absolute GGUF path on the worker")
    parser.add_argument("--gpu-layers", type=int, default=99)
    parser.add_argument("--tokens", type=int, default=32)
    parser.add_argument("--pairs", type=int, default=3)
    parser.add_argument("--timeout", type=int, default=240)
    args = parser.parse_args()
    if not re.fullmatch(r"[a-zA-Z0-9_][a-zA-Z0-9_.-]*", args.alias):
        parser.error("invalid SSH alias")
    if not all(path.startswith("/") for path in (args.remote_test, args.remote_model)):
        parser.error("remote paths must be absolute")
    if min(args.tokens, args.timeout) < 1 or min(args.pairs, args.gpu_layers) < 0:
        parser.error("invalid benchmark settings")
    run(args)
