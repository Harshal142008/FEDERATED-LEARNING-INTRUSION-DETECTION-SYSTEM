"""Purpose: shows how well each individual attack type is detected.

Overall accuracy hides which attacks slip through. This report takes a trained model, runs it on the
test set, and for every original attack name prints how often an alert is raised at the alert
threshold. For normal traffic the same number is the false alarm rate.

Usage (from the repo root), after data.preprocess and a training run:
    python -m models.per_attack_report --model centralized
    python -m models.per_attack_report --model federated
    python -m models.per_attack_report --model federated --tag my_experiment   # a saved federated run

Columns:
    rows            test rows with this attack name
    alert_rate      share of them that raised an alert (for attacks: the detection rate)
    correct_class   share predicted as the right class (only different from alert_rate when there
                    are several classes, i.e. LABEL_MODE "family" or "full")
Saves results/per_attack_<model>.csv and results/per_family_<model>.csv.
"""
import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import pandas as pd
import torch

import config
from models.evaluate import attack_score
from models.model import build_model, get_device, load_meta, load_split, predict_proba


def model_files(kind, tag):
    if kind == "centralized":
        return (config.ROOT / "models" / "saved" / "centralized_model.pt",
                config.ROOT / "models" / "saved" / "threshold.json")
    if tag:
        return (config.FEDERATED_SAVED_DIR / f"global_model_{tag}.pt",
                config.RESULTS_DIR / f"federated_{tag}_metrics.json")
    return (config.FEDERATED_SAVED_DIR / "global_model.pt", config.FEDERATED_SAVED_DIR / "threshold.json")


def read_threshold(path):
    with open(path) as f:
        data = json.load(f)
    return float(data["threshold"])


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", choices=["centralized", "federated"], required=True)
    parser.add_argument("--tag", default=None, help="federated only: report on global_model_<tag>.pt")
    args = parser.parse_args()

    meta = load_meta()
    names = meta["class_names"]
    weights_path, threshold_path = model_files(args.model, args.tag)
    for p in (weights_path, threshold_path):
        if not p.exists():
            raise SystemExit(f"{p} not found. Train the {args.model} model first.")
    label_file = config.PROCESSED_DIR / "labels_original_test.npy"
    if not label_file.exists():
        raise SystemExit("labels_original_test.npy not found. Re-run:  python -m data.preprocess")

    device = get_device()
    model = build_model(meta)
    model.load_state_dict(torch.load(weights_path, map_location="cpu"))
    model.to(device)
    threshold = read_threshold(threshold_path)

    X, y = load_split("test")
    original = np.load(label_file)
    probs = predict_proba(model, X, device)
    alert = attack_score(probs) >= threshold
    predicted = probs.argmax(axis=1)

    df = pd.DataFrame({"attack": original, "family": [names[i] for i in y],
                       "alert": alert, "correct": predicted == y})
    report = (df.groupby(["family", "attack"])
                .agg(rows=("alert", "size"), alert_rate=("alert", "mean"), correct_class=("correct", "mean"))
                .reset_index())
    normal = report["family"] == names[0]
    report = pd.concat([report[~normal].sort_values("alert_rate"), report[normal]], ignore_index=True)
    fam = (df.groupby("family")
             .agg(rows=("alert", "size"), alert_rate=("alert", "mean"), correct_class=("correct", "mean"))
             .reset_index())

    print(f"\nPer-attack results for the {args.model} model on the test set "
          f"(alert threshold {threshold:.4f}, worst detected first)\n")
    print(f"{'class':<14}{'attack':<28}{'rows':>8}{'alert_rate':>12}{'correct_class':>15}")
    for _, r in report.iterrows():
        tag = "  <- false alarms" if r["family"] == names[0] else ""
        print(f"{r['family']:<14}{r['attack']:<28}{int(r['rows']):>8}{r['alert_rate']:>12.4f}{r['correct_class']:>15.4f}{tag}")
    print(f"\n{'class':<14}{'rows':>8}{'alert_rate':>12}{'correct_class':>15}")
    for _, r in fam.iterrows():
        print(f"{r['family']:<14}{int(r['rows']):>8}{r['alert_rate']:>12.4f}{r['correct_class']:>15.4f}")

    label = f"{args.model}" + (f"_{args.tag}" if args.tag else "")
    config.RESULTS_DIR.mkdir(exist_ok=True)
    report.to_csv(config.RESULTS_DIR / f"per_attack_{label}.csv", index=False)
    fam.to_csv(config.RESULTS_DIR / f"per_family_{label}.csv", index=False)
    print(f"\nSaved results/per_attack_{label}.csv and results/per_family_{label}.csv")


if __name__ == "__main__":
    main()
