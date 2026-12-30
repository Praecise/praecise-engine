"""Small test double. The prompt selects a deterministic fault."""
import json
import struct
import sys
import time


def send(data, body=b""):
    header = json.dumps(data).encode()
    sys.stdout.buffer.write(b"PRCW" + struct.pack("<III", 2, len(header), len(body)))
    sys.stdout.buffer.write(header + body)
    sys.stdout.buffer.flush()


send(dict(model="tiny", revision="a"*64, engine="gguf", device="cpu",
          resident_bytes=0, context=1024, public_key=None, available_bytes=0))
while True:
    frame = sys.stdin.buffer.read(16)
    if not frame:
        break
    _, _, length, size = struct.unpack("<4sIII", frame)
    cmd = json.loads(sys.stdin.buffer.read(length))
    sys.stdin.buffer.read(size)
    mode = cmd["task"]["prompt"]
    reply = dict(ok=True, compute_us=1, available_bytes=0, receipt=None)
    send(dict(reply, piece=True, value=None), b"x")
    if mode == "disconnect":
        break
    if mode == "stall":
        time.sleep(10)
    send(dict(reply, piece=False, value=dict(tokens=[1])))
