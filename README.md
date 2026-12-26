# Federated Learning Intrusion Detection System (FL-IDS)

A final year project that trains an intrusion detection model across several clients using federated learning, without sharing raw network data.
It also tests the system against faulty or malicious clients and raises alerts through a dashboard.

## Structure

```
fl-ids/
├── config.py
├── requirements.txt
├── data/        (preprocess.py, split_clients.py, notebooks/, raw/, processed/, clients/)
├── models/      (model.py, baseline_rf.py, train_centralized.py, evaluate.py, saved/)
├── federated/   (client.py, server.py, strategy.py, run_simulation.py, experiments/, saved/)
├── security/    (threat_model.md, attacks/, defenses/, results/)
├── alerts/      (alert_engine.py, severity_rules.py, notifier.py)
├── dashboard/   (app.py)
├── docs/
└── results/
```

## Folders and owners

| Folder | Purpose | Owner |
|---|---|---|
| data | Load, clean, scale and split the dataset across clients | Member 1 (Data and preprocessing) |
| models | Detection model, baseline and evaluation | Member 2 (Model) |
| federated | Federated clients, server and simulation | Member 3 (Federated learning) |
| security | Threat model, attack simulations and defenses | Member 4 (Security) |
| alerts | Alert engine, severity rules, notifications | Member 5 (Alerts, dashboard and documentation) |
| dashboard | Live alert dashboard | Member 5 (Alerts, dashboard and documentation) |
| docs | Report, presentation, architecture diagram | Member 5 (Alerts, dashboard and documentation) |

## Created later

scaler.pkl, saved models (.pt), alerts.db, report.docx, presentation.pptx, architecture.drawio
