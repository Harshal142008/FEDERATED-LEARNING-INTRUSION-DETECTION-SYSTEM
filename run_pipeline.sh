#!/bin/sh
# Purpose: rebuilds everything from the sampled dataset with one command.
#
#   sh run_pipeline.sh                                   (foreground)
#   nohup sh run_pipeline.sh > /tmp/pipeline.log 2>&1 &  (background, then: tail -5 /tmp/pipeline.log)
#
# Stops at the first step that fails. Takes roughly 15-25 minutes on a 2-core Codespace.
# Settings (label mode, number of clients, ...) are in config.py.
set -e
export FLIDS_DATA_PATH="${FLIDS_DATA_PATH:-data/raw/sampled.csv}"

python -m data.preprocess
python -m data.split_clients
python -m models.baseline_rf --max-rows 200000
python -m models.train_centralized --epochs 20
python -m models.per_attack_report --model centralized
python -m federated.run_simulation --rounds 20 --final
python -m models.per_attack_report --model federated
echo "PIPELINE FINISHED"
