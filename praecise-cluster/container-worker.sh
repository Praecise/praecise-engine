#!/bin/sh
# Install beside a Linux CUDA worker built for the host architecture.
# The profile and its sibling models/ directory are operator-owned.
set -eu
[ "$#" -eq 1 ] && [ -f "$1" ] || exit 64
bin=$(CDPATH= cd -- "$(dirname -- "$0")" && pwd)/praecise-worker
models=$(CDPATH= cd -- "$(dirname -- "$1")/models" && pwd)
case "$1" in /*) ;; *) exit 64 ;; esac
case "$1$bin$models" in *,*) exit 64 ;; esac
[ -x "$bin" ] || exit 64
# Optionally mount a per-profile signing key. Never mount an SSH directory.
key=$1.key
profile=$1
set --
if [ -f "$key" ]; then
    set -- --mount "type=bind,src=$key,dst=/run/identity,readonly"
fi
exec docker run --pull=never --rm --init -i --network none --read-only \
    --cap-drop=ALL --security-opt=no-new-privileges \
    --user "$(id -u):$(id -g)" --device nvidia.com/gpu=all \
    --tmpfs /tmp:rw,noexec,nosuid,nodev,size=64m \
    --mount "type=bind,src=$bin,dst=/usr/local/bin/praecise-worker,readonly" \
    --mount "type=bind,src=$profile,dst=/run/profile.json,readonly" \
    --mount "type=bind,src=$models,dst=/models,readonly" \
    "$@" --entrypoint /usr/local/bin/praecise-worker \
    "${PRAECISE_WORKER_IMAGE:-ubuntu:24.04}" /run/profile.json
