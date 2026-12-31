"""Purpose: runs the attack x defense experiment matrix and writes the before/after table.

For every (attack, defense) pair it runs one federated training with `federated.run_simulation`,
collects the test-set results, and writes:
    security/results/attack_vs_defense.csv
    security/results/attack_vs_defense.md
The files are rewritten after every run, so partial results survive an interruption.

Usage (from the repo root), after data.preprocess and data.split_clients:
    python -m security.run_experiments                 # full matrix (can take 10-20 minutes)
    python -m security.run_experiments --quick         # fewer rounds, fewer combinations
    python -m security.run_experiments --attacks none scale --defenses fedavg fedmedian
    python -m security.run_experiments --malicious 1 2 --rounds 15
    python -m security.run_experiments --resume        # skip combinations already finished

Per-run logs are kept in results/security_logs/.
"""
import argparse
import json
import subprocess
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import pandas as pd

import config
from federated.strategy import STRATEGIES
from security.attacks import ATTACKS
from security.defenses.robust_strategy import check_feasible

DEFAULT_DEFENSES = ["fedavg", "clippedavg", "fedmedian", "fedtrimmedavg", "krum", "multikrum", "bulyan"]
OUT_DIR = config.ROOT / "security" / "results"
LOG_DIR = config.RESULTS_DIR / "security_logs"
COLUMNS = ["attack", "defense", "status", "accuracy", "detection_rate", "false_positive_rate",
           "attack_f1", "detection_change_vs_clean_fedavg"]


def run_one(attack, defense, args, num_clients):
    """Run one combination. Returns a result row (dict)."""
    row = {"attack": attack, "defense": defense, "status": "ok"}
    f = len(args.malicious)
    ok, reason = check_feasible(defense, num_clients, f)
    if not ok:
        row["status"] = f"skipped: {reason}"
        return row

    tag = f"sec_{defense}_{attack}"
    metrics_path = config.RESULTS_DIR / f"federated_{tag}_metrics.json"
    if not (args.resume and metrics_path.exists()):
        metrics_path.unlink(missing_ok=True)       # never read a stale result
        LOG_DIR.mkdir(parents=True, exist_ok=True)
        cmd = [sys.executable, "-m", "federated.run_simulation",
               "--rounds", str(args.rounds), "--strategy", defense, "--attack", attack,
               "--malicious", *[str(c) for c in args.malicious], "--num-malicious", str(f),
               "--tag", tag]
        try:
            with open(LOG_DIR / f"{tag}.log", "w") as log:
                subprocess.run(cmd, cwd=config.ROOT, stdout=log, stderr=subprocess.STDOUT,
                               timeout=args.timeout)
        except subprocess.TimeoutExpired:
            row["status"] = "failed: timed out"
            return row
    if not metrics_path.exists():
        row["status"] = f"failed: see results/security_logs/{tag}.log"
        return row

    with open(metrics_path) as fh:
        t = json.load(fh)["test"]
    row.update({"accuracy": t["accuracy"], "detection_rate": t["attack_recall"],
                "false_positive_rate": t["false_positive_rate"], "attack_f1": t["attack_f1"]})
    return row


def build_table(rows):
    df = pd.DataFrame(rows)
    for c in COLUMNS:
        if c not in df:
            df[c] = None
    df = df[COLUMNS]
    base = df[(df.attack == "none") & (df.defense == "fedavg") & (df.status == "ok")]
    if len(base):
        df["detection_change_vs_clean_fedavg"] = df["detection_rate"] - float(base.detection_rate.iloc[0])
    return df


def to_markdown(df):
    head = ["Attack", "Defense", "Accuracy", "Detection rate", "False alarm rate", "Attack F1",
            "Detection change vs clean FedAvg"]
    lines = ["| " + " | ".join(head) + " |", "|" + "---|" * len(head)]
    for _, r in df.iterrows():
        if r.status != "ok":
            lines.append(f"| {r.attack} | {r.defense} | {r.status} | | | | |")
            continue
        change = "" if pd.isna(r.detection_change_vs_clean_fedavg) else f"{100 * r.detection_change_vs_clean_fedavg:+.1f} pts"
        lines.append(f"| {r.attack} | {r.defense} | {r.accuracy:.4f} | {r.detection_rate:.4f} | "
                     f"{r.false_positive_rate:.4f} | {r.attack_f1:.4f} | {change} |")
    return "\n".join(lines)


def save(rows):
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    df = build_table(rows)
    df.to_csv(OUT_DIR / "attack_vs_defense.csv", index=False)
    with open(OUT_DIR / "attack_vs_defense.md", "w") as f:
        f.write(to_markdown(df) + "\n")
    return df


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--rounds", type=int, default=config.FL_ROUNDS)
    parser.add_argument("--attacks", nargs="+", default=ATTACKS, choices=ATTACKS)
    parser.add_argument("--defenses", nargs="+", default=DEFAULT_DEFENSES, choices=STRATEGIES)
    parser.add_argument("--malicious", type=int, nargs="+", default=[1],
                        help="client numbers that misbehave (default: 1)")
    parser.add_argument("--quick", action="store_true",
                        help="5 rounds; attacks none/label_flip/scale; defenses fedavg/clippedavg/fedmedian/krum")
    parser.add_argument("--resume", action="store_true", help="reuse results of finished combinations")
    parser.add_argument("--timeout", type=int, default=1800, help="seconds allowed per run")
    args = parser.parse_args()

    if args.quick:
        args.rounds = 5
        args.attacks = ["none", "label_flip", "scale"]
        args.defenses = ["fedavg", "clippedavg", "fedmedian", "krum"]
    if "none" not in args.attacks or "fedavg" not in args.defenses:
        print("Note: include attack 'none' and defense 'fedavg' to get the 'change vs clean FedAvg' column.")

    num_clients = len(list(config.CLIENTS_DIR.glob("client_*.npz")))
    if num_clients == 0:
        raise SystemExit("No client files found. Run first:  python -m data.split_clients")
    if any(c < 1 or c > num_clients for c in args.malicious):
        raise SystemExit(f"--malicious must be client numbers between 1 and {num_clients}")

    combos = [(a, d) for a in args.attacks for d in args.defenses]
    print(f"{len(combos)} runs | {num_clients} clients | bad clients {args.malicious} | {args.rounds} rounds each")
    rows = []
    for i, (attack, defense) in enumerate(combos, start=1):
        t0 = time.time()
        row = run_one(attack, defense, args, num_clients)
        rows.append(row)
        save(rows)
        detail = (f"detection {row['detection_rate']:.4f}, false alarms {row['false_positive_rate']:.4f}"
                  if row["status"] == "ok" else row["status"])
        print(f"[{i}/{len(combos)}] attack={attack:<10} defense={defense:<14} {detail}  ({time.time() - t0:.0f}s)")

    df = save(rows)
    print("\n" + to_markdown(df))
    print(f"\nSaved {OUT_DIR / 'attack_vs_defense.csv'} and attack_vs_defense.md")


if __name__ == "__main__":
    main()
