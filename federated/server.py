"""Purpose: federated learning server (aggregation).

Runs the federated rounds with the chosen strategy, evaluates the global model on the
held-out validation set after every round, then reports the final result on the test set.
"""
import json
import shutil
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import pandas as pd
import torch
from flwr.app import ArrayRecord, ConfigRecord, Context, MetricRecord
from flwr.serverapp import Grid, ServerApp

import config
from federated.strategy import make_strategy
from security.attacks import AttackConfig
from models.evaluate import attack_score, choose_threshold, evaluate_model, print_metrics
from models.model import build_model, get_device, load_meta, load_split, predict_proba


def make_server_app(settings):
    """Build the ServerApp. `settings` is a dict made by run_simulation.py."""
    app = ServerApp()

    @app.main()
    def main(grid: Grid, context: Context) -> None:
        meta = load_meta()
        names = meta["class_names"]
        device = get_device()
        torch.manual_seed(settings["seed"])
        X_val, y_val = load_split("val")
        X_test, y_test = load_split("test")

        model = build_model(meta).to(device)
        strategy = make_strategy(settings["strategy"], settings["num_clients"],
                                 settings["trim_fraction"], settings["num_malicious"],
                                 settings.get("clip_multiplier", 1.0))
        attack = AttackConfig(kind=settings.get("attack", "none"),
                              malicious=tuple(settings.get("malicious", [])),
                              strength=settings.get("attack_strength", 0.0),
                              flip_fraction=settings.get("flip_fraction", 1.0))

        def evaluate_fn(server_round: int, arrays: ArrayRecord) -> MetricRecord:
            """Check the current global model on the validation set."""
            model.load_state_dict(arrays.to_torch_state_dict())
            m, _ = evaluate_model(model, X_val, y_val, names, device)
            return MetricRecord({
                "val_accuracy": m["accuracy"], "val_macro_f1": m["macro_f1"],
                "val_attack_recall": m["attack_recall"], "val_attack_f1": m["attack_f1"],
                "val_false_positive_rate": m["false_positive_rate"],
            })

        result = strategy.start(
            grid=grid,
            initial_arrays=ArrayRecord(torch_state_dict=model.state_dict()),
            num_rounds=settings["rounds"],
            train_config=ConfigRecord({
                "lr": settings["lr"], "local-epochs": settings["local_epochs"],
                "batch-size": settings["batch_size"], "seed": settings["seed"],
                **attack.to_record(),
            }),
            evaluate_fn=evaluate_fn,
        )

        # ---- final global model: choose the alert threshold on validation, report on test
        model.load_state_dict(result.arrays.to_torch_state_dict())
        threshold = choose_threshold(y_val, attack_score(predict_proba(model, X_val, device)),
                                     settings["max_fpr"])
        test, _ = evaluate_model(model, X_test, y_test, names, device, threshold=threshold)
        print_metrics(test, f"Federated model [{settings['tag']}] (test set)")

        # ---- per-round history (round 0 = untrained model)
        rows = []
        for rnd in range(0, settings["rounds"] + 1):
            row = {"round": rnd}
            for source in (result.train_metrics_clientapp, result.evaluate_metrics_serverapp):
                if rnd in source:
                    row.update({k: float(v) for k, v in dict(source[rnd]).items()})
            rows.append(row)

        # ---- save everything
        config.RESULTS_DIR.mkdir(exist_ok=True)
        config.FEDERATED_SAVED_DIR.mkdir(parents=True, exist_ok=True)
        tag = settings["tag"]
        model_path = config.FEDERATED_SAVED_DIR / f"global_model_{tag}.pt"
        torch.save(model.state_dict(), model_path)
        pd.DataFrame(rows).to_csv(config.RESULTS_DIR / f"federated_{tag}_history.csv", index=False)
        with open(config.RESULTS_DIR / f"federated_{tag}_metrics.json", "w") as f:
            json.dump({"test": test, "threshold": threshold, "settings": settings}, f, indent=2)
        if settings["final"]:   # promote this run to "the" model used by the alert system
            shutil.copy(model_path, config.FEDERATED_SAVED_DIR / "global_model.pt")
            with open(config.FEDERATED_SAVED_DIR / "threshold.json", "w") as f:
                json.dump({"threshold": threshold, "max_fpr": settings["max_fpr"],
                           "chosen_on": "validation set", "run": tag}, f, indent=2)
            print("Promoted to federated/saved/global_model.pt and threshold.json")

    return app
