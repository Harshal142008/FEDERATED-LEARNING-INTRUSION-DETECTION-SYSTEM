"""Purpose: trains the centralized model for comparison.

Trains the neural network on ALL training data in one place (the normal, non-federated
way). The federated results are later compared against this.
Usage (from the repo root), after data.preprocess:
    python -m models.train_centralized
    python -m models.train_centralized --epochs 40 --lr 0.0005 --max-fpr 0.02

Saves: models/saved/centralized_model.pt, models/saved/threshold.json,
       results/centralized_metrics.json, results/centralized_history.csv
"""
import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import pandas as pd
import torch
from torch import nn

import config
from models.evaluate import attack_score, choose_threshold, evaluate_model, print_metrics
from models.model import (build_model, get_device, load_meta, load_split, make_loader,
                          predict_proba, train_one_epoch)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--max-fpr", type=float, default=0.01,
                        help="highest acceptable false alarm rate when choosing the alert threshold")
    parser.add_argument("--no-class-weights", action="store_true")
    args = parser.parse_args()

    meta = load_meta()
    names = meta["class_names"]
    device = get_device()
    torch.manual_seed(config.RANDOM_SEED)

    X_train, y_train = load_split("train")
    X_val, y_val = load_split("val")
    X_test, y_test = load_split("test")

    model = build_model(meta).to(device)
    weight = None if args.no_class_weights else torch.tensor(meta["class_weights"], dtype=torch.float32).to(device)
    loss_fn = nn.CrossEntropyLoss(weight=weight)
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)
    loader = make_loader(X_train, y_train, args.batch_size, shuffle=True)

    print(f"Device: {device} | features {meta['n_features']} | classes {names}")
    best_f1, best_state, history = -1.0, None, []
    for epoch in range(1, args.epochs + 1):
        loss = train_one_epoch(model, loader, optimizer, loss_fn, device)
        val, _ = evaluate_model(model, X_val, y_val, names, device)
        history.append({"epoch": epoch, "train_loss": loss, "val_accuracy": val["accuracy"],
                        "val_attack_f1": val["attack_f1"], "val_fpr": val["false_positive_rate"]})
        print(f"epoch {epoch:3d} | loss {loss:.4f} | val acc {val['accuracy']:.4f} | "
              f"val attack F1 {val['attack_f1']:.4f} | val FPR {val['false_positive_rate']:.4f}")
        if val["attack_f1"] > best_f1:
            best_f1 = val["attack_f1"]
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

    model.load_state_dict(best_state)   # go back to the best epoch

    # choose the alert threshold on validation data, then report on the untouched test data
    threshold = choose_threshold(y_val, attack_score(predict_proba(model, X_val, device)), args.max_fpr)
    test, _ = evaluate_model(model, X_test, y_test, names, device, threshold=threshold)
    print_metrics(test, "Centralized model (test set)")

    (config.ROOT / "models" / "saved").mkdir(parents=True, exist_ok=True)
    (config.ROOT / "results").mkdir(exist_ok=True)
    torch.save(model.state_dict(), config.ROOT / "models" / "saved" / "centralized_model.pt")
    with open(config.ROOT / "models" / "saved" / "threshold.json", "w") as f:
        json.dump({"threshold": threshold, "max_fpr": args.max_fpr, "chosen_on": "validation set"}, f, indent=2)
    with open(config.ROOT / "results" / "centralized_metrics.json", "w") as f:
        json.dump({"test": test, "best_val_attack_f1": best_f1, "args": vars(args)}, f, indent=2)
    pd.DataFrame(history).to_csv(config.ROOT / "results" / "centralized_history.csv", index=False)
    print("\nSaved model, threshold and results.")


if __name__ == "__main__":
    main()
