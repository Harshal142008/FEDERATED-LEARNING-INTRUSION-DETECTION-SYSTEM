# Offline demo: alerts and dashboard

Nothing here needs an internet connection. Install the packages once beforehand
(`pip install -r requirements.txt`), on the computer used for the demo.

The trained model is not stored on GitHub. Copy these files from the Codespace to the same
places on the demo computer (they are created by `sh run_pipeline.sh`):

    data/processed/        (X_*.npy, y_*.npy, labels_original_*.npy, meta.json)
    data/scaler.pkl
    federated/saved/global_model.pt
    federated/saved/threshold.json

## Run

Terminal 1, the dashboard:

    streamlit run dashboard/app.py

It opens at http://localhost:8501 and updates by itself.

Terminal 2, the detection engine replays test flows as live traffic:

    python -m alerts.alert_engine --reset --n 3000 --delay 0.3

Alerts of High or Critical severity are printed in the terminal. Every alert is also written
to `alerts/alerts.db` (shown on the dashboard) and `alerts/alerts.log`.

## Options

    --mode test         shuffled test set (73% attacks) instead of the realistic mix
    --n 10000           more flows
    --delay 0.1         faster replay (0 = as fast as possible)
    --min-notify Medium print Medium alerts too
    --model centralized use the centralized model instead of the federated one

## How severity is decided (alerts/severity_rules.py)

1. Base level by attack family: DDoS, DoS, Mirai and WebAttack = High; BruteForce and Spoofing = Medium; Recon = Low.
2. One level up if the attack score is 0.99 or more.
3. One level up if 30 or more alerts of the same family appeared in the last 200 flows (a burst).
4. Critical needs both 2 and 3. One alone never goes above High.
