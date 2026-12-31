"""Purpose: runs the federated simulation.

Simulates all clients on one machine using Flower's simulation engine (Ray).
Usage (from the repo root), after data.preprocess and data.split_clients:

    python -m federated.run_simulation
    python -m federated.run_simulation --rounds 20 --strategy fedmedian
    python -m federated.run_simulation --tag my_experiment
    python -m federated.run_simulation --final        # use this run as the model for alerts

Robustness experiments (simulated bad clients, see security/):
    python -m federated.run_simulation --attack label_flip --malicious 1
    python -m federated.run_simulation --attack scale --malicious 1 --strategy fedmedian

Defaults come from config.py; command-line options override them for one run.
"""
import argparse
import json
import multiprocessing
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from flwr.simulation import run_simulation

import config
from federated.client import app as client_app
from federated.server import make_server_app
from federated.strategy import STRATEGIES
from security.attacks import ATTACKS, resolve_strength


def print_comparison(tag):
    """Side-by-side test-set results: random forest, centralized, federated."""
    sources = [("Random forest", config.RESULTS_DIR / "baseline_rf_metrics.json"),
               ("Centralized NN", config.RESULTS_DIR / "centralized_metrics.json"),
               (f"Federated [{tag}]", config.RESULTS_DIR / f"federated_{tag}_metrics.json")]
    print("\n=== Comparison on the test set ===")
    print(f"{'model':<34}{'accuracy':>10}{'detection':>11}{'false pos.':>12}{'attack F1':>11}")
    for name, path in sources:
        if not path.exists():
            continue
        with open(path) as f:
            t = json.load(f)["test"]
        print(f"{name:<34}{t['accuracy']:>10.4f}{t['attack_recall']:>11.4f}"
              f"{t['false_positive_rate']:>12.4f}{t['attack_f1']:>11.4f}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--rounds", type=int, default=config.FL_ROUNDS)
    parser.add_argument("--local-epochs", type=int, default=config.FL_LOCAL_EPOCHS)
    parser.add_argument("--batch-size", type=int, default=config.FL_BATCH_SIZE)
    parser.add_argument("--lr", type=float, default=config.FL_LEARNING_RATE)
    parser.add_argument("--strategy", default=config.FL_STRATEGY, choices=STRATEGIES)
    parser.add_argument("--max-fpr", type=float, default=0.01,
                        help="highest acceptable false alarm rate when choosing the alert threshold")
    parser.add_argument("--tag", default=None, help="name for this run's result files")
    parser.add_argument("--final", action="store_true",
                        help="save this run as federated/saved/global_model.pt for the alert system")
    # robustness experiments
    parser.add_argument("--attack", default="none", choices=ATTACKS,
                        help="simulated bad-client behaviour (default: none)")
    parser.add_argument("--malicious", type=int, nargs="+", default=[1],
                        help="client numbers that misbehave, e.g. --malicious 1 3 (default: 1)")
    parser.add_argument("--attack-strength", type=float, default=None,
                        help="scale: multiplier (default -5); noise: noise size (default 1.0)")
    parser.add_argument("--flip-fraction", type=float, default=1.0,
                        help="label_flip: share of attack rows relabelled as normal (default 1.0)")
    parser.add_argument("--num-malicious", type=int, default=None,
                        help="bad clients the DEFENSE assumes (krum, multikrum, bulyan, fedtrimmedavg)")
    parser.add_argument("--clip-multiplier", type=float, default=1.0,
                        help="clippedavg: clip updates larger than this x the median update size")
    args = parser.parse_args()

    client_files = sorted(config.CLIENTS_DIR.glob("client_*.npz"))
    if not client_files:
        raise SystemExit("No client files found. Run first:  python -m data.split_clients")
    num_clients = len(client_files)

    malicious = sorted(set(args.malicious)) if args.attack != "none" else []
    if any(c < 1 or c > num_clients for c in malicious):
        raise SystemExit(f"--malicious must be client numbers between 1 and {num_clients}")
    if args.attack != "none" and args.final:
        raise SystemExit("--final cannot be combined with --attack: "
                         "an attacked model must not be used for the alert system.")
    if args.num_malicious is not None:
        num_malicious = args.num_malicious
    else:
        num_malicious = len(malicious) if malicious else config.FL_NUM_MALICIOUS

    split_info_path = config.CLIENTS_DIR / "split_info.json"
    split_mode = json.load(open(split_info_path))["mode"] if split_info_path.exists() else "unknown"
    default_tag = f"{args.strategy}_{split_mode}" + (f"_{args.attack}" if args.attack != "none" else "")

    settings = {
        "rounds": args.rounds, "local_epochs": args.local_epochs, "batch_size": args.batch_size,
        "lr": args.lr, "strategy": args.strategy, "trim_fraction": config.FL_TRIM_FRACTION,
        "num_malicious": num_malicious, "num_clients": num_clients,
        "seed": config.RANDOM_SEED, "max_fpr": args.max_fpr, "split_mode": split_mode,
        "tag": args.tag or default_tag, "final": args.final,
        "attack": args.attack, "malicious": malicious,
        "attack_strength": resolve_strength(args.attack, args.attack_strength),
        "flip_fraction": args.flip_fraction, "clip_multiplier": args.clip_multiplier,
    }
    print(f"Federated run '{settings['tag']}': {num_clients} clients ({split_mode} split), "
          f"{args.rounds} rounds, {args.local_epochs} local epochs, strategy {args.strategy}")
    if malicious:
        print(f"SIMULATED ATTACK: {args.attack} by client(s) {malicious} "
              f"(strength {settings['attack_strength']}, defense assumes {num_malicious} bad)")

    cpus = multiprocessing.cpu_count()
    run_simulation(
        server_app=make_server_app(settings),
        client_app=client_app,
        num_supernodes=num_clients,
        backend_config={
            "client_resources": {"num_cpus": 1, "num_gpus": 0.0},
            "init_args": {"num_cpus": cpus, "num_gpus": 0, "include_dashboard": False},
        },
    )
    print_comparison(settings["tag"])


if __name__ == "__main__":
    main()
