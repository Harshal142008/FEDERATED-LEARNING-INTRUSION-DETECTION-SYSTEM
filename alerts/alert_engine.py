"""Purpose: the live detection loop. Scores network flows with the trained model and raises alerts.

How an alert is decided:
  1. The model gives a probability for every class; class 0 is normal traffic.
  2. attack score = 1 - P(normal). If it reaches the alert threshold (chosen during training to
     keep false alarms near 1%), the flow raises an alert.
  3. The attack family is the most likely attack class; confidence is its share among attack classes.
  4. severity_rules.py gives the alert a severity, notifier.py announces it, alert_db.py stores it.

The dataset has no IP addresses, so a flow is identified by its row number in the test set.
For the demo the engine replays test-set flows as if they were arriving live. The true label is
stored next to each alert ONLY so the dashboard can show detection and false alarm rates.

Two replay modes:
    realistic (default)  mostly normal traffic with a few stray attacks, and from time to time a burst of
                         one attack family (a flood, a scan...). This is what a real network looks like.
    test                 the test set in random order (about 73% attacks), useful for measuring accuracy.

Usage (from the repo root; needs a trained model, see run_pipeline.sh):
    python -m alerts.alert_engine                       # replay 3000 flows with the federated model
    python -m alerts.alert_engine --mode test           # plain shuffled test set
    python -m alerts.alert_engine --n 10000 --delay 0.2 # longer, slower replay
    python -m alerts.alert_engine --reset               # clear the alert log first
    python -m alerts.alert_engine --model centralized
"""
import argparse
import sys
import time
from collections import deque
from datetime import datetime
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import torch

import config
from alerts import alert_db
from alerts.notifier import Notifier
from alerts.severity_rules import BURST_WINDOW, assess, rank
from models.evaluate import attack_score
from models.model import build_model, get_device, load_meta, load_split, predict_proba
from models.per_attack_report import model_files, read_threshold


FLOOD_FAMILIES = {"DDoS", "DoS", "Mirai"}


class _Pool:
    """Hands out row numbers from one group of flows in random order, reshuffling when used up."""

    def __init__(self, rows, rng):
        self.rows, self.rng = np.asarray(rows), rng
        self.order, self.pos = self.rng.permutation(self.rows), 0

    def take(self, k):
        out = []
        while k > 0:
            if self.pos >= len(self.order):
                self.order, self.pos = self.rng.permutation(self.rows), 0
            step = min(k, len(self.order) - self.pos)
            out.append(self.order[self.pos:self.pos + step])
            self.pos += step
            k -= step
        return np.concatenate(out) if out else np.array([], dtype=int)


def realistic_stream(y, names, n, rng, stray_rate=0.02):
    """Build a list of test-row numbers that looks like real traffic.

    Quiet stretches of 300-700 normal flows (with ~stray_rate single attack flows) alternate with bursts of
    one attack family: 100-250 flows for floods, 30-80 for scans, spoofing, brute force and web attacks.
    """
    benign = _Pool(np.where(y == 0)[0], rng)
    family_pools = {names[c]: _Pool(np.where(y == c)[0], rng)
                    for c in range(1, len(names)) if (y == c).any()}
    all_attacks = _Pool(np.where(y != 0)[0], rng)
    families = list(family_pools)
    stream = []
    while len(stream) < n:
        quiet = int(rng.integers(300, 700))
        part = benign.take(quiet)
        stray = rng.random(quiet) < stray_rate
        part[stray] = all_attacks.take(int(stray.sum()))
        stream.extend(part.tolist())
        fam = families[int(rng.integers(len(families)))]
        length = int(rng.integers(100, 250)) if fam in FLOOD_FAMILIES or len(families) == 1 \
            else int(rng.integers(30, 80))
        part = family_pools[fam].take(length)
        mixed = rng.random(length) < 0.10           # a few normal flows inside the burst
        part[mixed] = benign.take(int(mixed.sum()))
        stream.extend(part.tolist())
    return np.array(stream[:n])


class AlertEngine:
    def __init__(self, model_kind="federated", tag=None, notifier=None, db_path=None):
        self.meta = load_meta()
        self.names = self.meta["class_names"]
        weights, threshold_file = model_files(model_kind, tag)
        for p in (weights, threshold_file):
            if not p.exists():
                raise SystemExit(f"{p} not found. Train the {model_kind} model first (run_pipeline.sh).")
        self.device = get_device()
        self.model = build_model(self.meta)
        self.model.load_state_dict(torch.load(weights, map_location="cpu"))
        self.model.to(self.device)
        self.threshold = read_threshold(threshold_file)
        self.notifier = notifier or Notifier()
        self.conn = alert_db.connect(db_path)
        self.recent = deque()     # (flow position, family) of recent alerts, for burst detection
        self.position = 0         # number of flows scanned so far

    def score(self, X):
        probs = predict_proba(self.model, X, self.device)
        return probs, attack_score(probs)

    def process_batch(self, X, flow_ids, y_true=None, true_names=None):
        """Scan a batch of flows. Returns the list of alerts raised."""
        probs, score = self.score(X)
        now = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        alerts, detected, false_alarms = [], 0, 0
        for i in range(len(X)):
            self.position += 1
            while self.recent and self.recent[0][0] <= self.position - BURST_WINDOW:
                self.recent.popleft()
            if score[i] < self.threshold:
                continue
            attack_probs = probs[i, 1:]
            k = int(np.argmax(attack_probs))
            family = self.names[k + 1]
            confidence = float(attack_probs[k] / max(attack_probs.sum(), 1e-12))
            same = sum(1 for _, f in self.recent if f == family)
            severity, reason = assess(family, float(score[i]), same)
            self.recent.append((self.position, family))
            is_false = int(y_true is not None and y_true[i] == 0)
            alert = {"ts": now, "flow_id": int(flow_ids[i]), "family": family,
                     "score": float(score[i]), "confidence": confidence, "severity": severity,
                     "severity_rank": rank(severity), "reason": reason,
                     "true_label": str(true_names[i]) if true_names is not None else None,
                     "is_false_alarm": is_false}
            alerts.append(alert)
            self.notifier.notify(alert)
        if y_true is not None:
            true_attack = int((y_true != 0).sum())
            false_alarms = sum(a["is_false_alarm"] for a in alerts)
            detected = len(alerts) - false_alarms
        else:
            true_attack = detected = 0
        if alerts:
            alert_db.add_alerts(self.conn, alerts)
        alert_db.add_batch(self.conn, now, len(X), len(alerts), true_attack,
                           (len(X) - true_attack) if y_true is not None else 0, detected, false_alarms)
        self.conn.commit()
        return alerts

    def close(self):
        self.notifier.close()
        self.conn.close()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", choices=["federated", "centralized"], default="federated")
    parser.add_argument("--tag", default=None, help="federated only: use global_model_<tag>.pt")
    parser.add_argument("--mode", choices=["realistic", "test"], default="realistic",
                        help="realistic = mostly normal traffic with attack bursts; test = shuffled test set")
    parser.add_argument("--n", type=int, default=3000, help="number of test flows to replay")
    parser.add_argument("--batch", type=int, default=25, help="flows scanned at a time")
    parser.add_argument("--delay", type=float, default=0.3, help="seconds to wait between batches")
    parser.add_argument("--min-notify", default=None, choices=["Low", "Medium", "High", "Critical"])
    parser.add_argument("--reset", action="store_true", help="delete the old alert log first")
    parser.add_argument("--quiet", action="store_true", help="no console output per alert")
    args = parser.parse_args()

    if args.reset:
        for p in (config.ALERT_DB_PATH, config.ALERT_LOG_PATH):
            p.unlink(missing_ok=True)

    X, y = load_split("test")
    label_file = config.PROCESSED_DIR / "labels_original_test.npy"
    original = np.load(label_file) if label_file.exists() else None
    rng = np.random.default_rng(config.RANDOM_SEED)
    if args.mode == "realistic":
        order = realistic_stream(y, load_meta()["class_names"], args.n, rng)
    else:
        order = rng.permutation(len(X))[:args.n]

    engine = AlertEngine(args.model, args.tag,
                         Notifier(args.min_notify, quiet=args.quiet))
    print(f"FL-IDS alert engine | model: {args.model} | threshold {engine.threshold:.4f} | "
          f"replaying {len(order)} flows ({args.mode}) | log: {config.ALERT_DB_PATH}")
    total = 0
    counts = {}
    try:
        for s in range(0, len(order), args.batch):
            idx = order[s:s + args.batch]
            alerts = engine.process_batch(X[idx], idx, y[idx], original[idx] if original is not None else None)
            total += len(alerts)
            for a in alerts:
                counts[a["severity"]] = counts.get(a["severity"], 0) + 1
            if args.delay > 0:
                time.sleep(args.delay)
    except KeyboardInterrupt:
        print("\nStopped by user.")
    finally:
        engine.close()
    print(f"\nScanned {engine.position} flows, raised {total} alerts: "
          + ", ".join(f"{k} {v}" for k, v in sorted(counts.items(), key=lambda kv: -rank(kv[0]))))
    print(f"Alerts saved in {config.ALERT_DB_PATH} and {config.ALERT_LOG_PATH}")
    print("View them with:  streamlit run dashboard/app.py")


if __name__ == "__main__":
    main()
