"""Read-only backend for the hospital dashboard.

It never starts training. You start training the usual way (terminal or run_dp.ps1),
and this server reads the results file Flower writes after each round.

Run from the Glaucoma_FL_Project folder (any Python 3 works, nothing to install):
    python dashboard_server.py
It listens on http://localhost:8000.
"""

import csv
import json
import re
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

ROOT = Path(__file__).resolve().parent
SPLIT_CSV = ROOT / "data" / "processed" / "hospital_split.csv"
RESULTS_DIR = ROOT / "results"

PORT = 8000
EXPECTED_ROUNDS = 10   # rounds per run in your scripts; change if you run a different number
ACTIVE_MINUTES = 6     # a file updated within this time counts as "training in progress"

HOSPITAL_KEYS = {"A": "hospital-a", "B": "hospital-b", "C": "hospital-c"}
SOURCE_NAMES = {"refuge_train": "REFUGE", "refuge_val": "REFUGE", "rimone": "RIM-ONE DL"}


def hospital_counts():
    """Images, glaucoma cases and image sources per hospital, read from the split file."""
    out = {}
    with open(SPLIT_CSV, newline="") as f:
        for row in csv.DictReader(f):
            key = HOSPITAL_KEYS[row["hospital"]]
            h = out.setdefault(key, {"total": 0, "glaucoma": 0, "sources": {}})
            h["total"] += 1
            h["glaucoma"] += int(row["label"])
            src = SOURCE_NAMES.get(row["source"], row["source"])
            h["sources"][src] = h["sources"].get(src, 0) + 1
    for h in out.values():
        h["sources"] = list(h["sources"].items())
    return out


def describe_run(filename):
    """Turn a file name like fl_fedavg_dp_c1.0_z0.01_seed2.csv into readable words."""
    name = filename[3:-4]                         # drop "fl_" and ".csv"
    method = "FedProx" if name.startswith("fedprox") else "FedAvg"
    parts = [method]
    parts.append("balanced data" if "_balanced" in name else "unequal data")
    dp = re.search(r"_dp_c([\d.e-]+)_z([\d.e-]+)", name)
    parts.append(f"DP noise z = {dp.group(2)}" if dp else "no DP")
    seed = re.search(r"_seed(\d+)", name)
    if seed:
        parts.append(f"seed {seed.group(1)}")
    return ", ".join(parts)


def latest_run():
    """The federated results file that changed most recently, with its rounds."""
    files = [p for p in RESULTS_DIR.glob("fl_*.csv") if "crashed" not in p.name]
    if not files:
        return None
    path = max(files, key=lambda p: p.stat().st_mtime)
    with open(path, newline="") as f:
        rounds = [
            {"round": int(r["round"]),
             "refuge_auc": float(r["refuge_auc"]),
             "rimone_auc": float(r["rimone_auc"])}
            for r in csv.DictReader(f) if int(r["round"]) > 0
        ]
    minutes_ago = (time.time() - path.stat().st_mtime) / 60
    done = len(rounds) >= EXPECTED_ROUNDS
    return {
        "file": path.name,
        "description": describe_run(path.name),
        "totalRounds": EXPECTED_ROUNDS,
        "rounds": rounds,
        "running": not done and minutes_ago < ACTIVE_MINUTES,
        "done": done,
        "minutesSinceUpdate": round(minutes_ago, 1),
    }


class Handler(BaseHTTPRequestHandler):
    def _send(self, code, body):
        data = json.dumps(body).encode()
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def do_GET(self):
        if self.path == "/api/hospitals":
            self._send(200, hospital_counts())
        elif self.path == "/api/status":
            self._send(200, latest_run() or {"rounds": [], "description": "No runs yet"})
        else:
            self._send(404, {"error": "not found"})

    def log_message(self, *args):
        pass  # keep the terminal quiet


if __name__ == "__main__":
    print(f"Dashboard backend (read-only) on http://localhost:{PORT}  (Ctrl+C to stop)")
    ThreadingHTTPServer(("127.0.0.1", PORT), Handler).serve_forever()
