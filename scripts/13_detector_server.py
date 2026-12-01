"""13_detector_server.py - keeps the v5 detector loaded and answers one picture at a time.

Runs in the training venv (it needs ultralytics). The live pick script (14) starts it by itself,
but you can also start it by hand to test it:
    .venv\\Scripts\\activate
    python scripts\\13_detector_server.py

How it works: it listens on a local network port (127.0.0.1:5055, only this computer).
The client sends one line: the path of a picture. The server answers with one line of JSON:
    {"box": [x0, y0, x1, y1], "conf": 0.93, "boxes": 1, "ms": 12.3}   or   {"box": null, ...}
Loading the model takes a few seconds once; after that each picture takes ~10-20 ms on the GPU.
"""
import json
import socket
import sys
import time

import numpy as np
from ultralytics import YOLO

MODEL = sys.argv[1] if len(sys.argv) > 1 else r"C:\cad2robot\runs\v5\weights\best.pt"
CONF = float(sys.argv[2]) if len(sys.argv) > 2 else 0.25
HOST, PORT = "127.0.0.1", 5055

print("Loading model ...", flush=True)
model = YOLO(MODEL)
# One warm-up prediction, so the first real picture is not slow
model.predict(np.zeros((640, 640, 3), dtype=np.uint8), conf=CONF, verbose=False)

server = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
server.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
server.bind((HOST, PORT))
server.listen(1)
print(f"READY on {HOST}:{PORT}", flush=True)

while True:
    conn, _ = server.accept()
    with conn, conn.makefile("rw") as stream:
        for line in stream:
            path = line.strip()
            if path == "QUIT":
                print("Bye", flush=True)
                sys.exit(0)
            start = time.perf_counter()
            r = model.predict(path, conf=CONF, verbose=False)[0]
            ms = (time.perf_counter() - start) * 1000
            if len(r.boxes):
                i = int(r.boxes.conf.argmax())
                answer = {"box": [float(v) for v in r.boxes.xyxy[i]], "conf": float(r.boxes.conf[i]),
                          "boxes": len(r.boxes), "ms": round(ms, 1)}
            else:
                answer = {"box": None, "conf": 0.0, "boxes": 0, "ms": round(ms, 1)}
            stream.write(json.dumps(answer) + "\n")
            stream.flush()
