# Threat Model: Federated Learning Intrusion Detection System

This document says what we protect, who we assume the attacker is, which attacks we
**simulated and measured**, which we only **describe**, and what defenses we used.
Results are in `security/results/attack_vs_defense.csv` and `.md`
(produced by `python -m security.run_experiments`).

## 1. What we protect

| Asset | Why it matters |
|---|---|
| The global detection model | If it is corrupted, real attacks go unnoticed or normal traffic raises false alarms |
| Each participant's raw network data | Private; federated learning exists so it never leaves its owner |
| The alert threshold and alert log | Decide what is reported to administrators |

## 2. System and trust assumptions

- Several clients (organizations or sites) each train on their own traffic and send only model weights to a central server.
- The server averages (or robustly combines) the weights each round and sends the result back.
- **Assumed trusted:** the server, the dataset supplied by the mentor, and the code of the honest clients.
- **Assumed possibly bad:** a minority of clients. A bad client is one that was compromised, is run by a dishonest participant, or is simply faulty.

## 3. Attacker model (what the simulated attacker can and cannot do)

Can: fully control one or a few clients, including their local data, their training, and the weights they send.
Cannot: see other clients' data or updates, change the server, or change the weights of honest clients.
Goal: make the global model **miss attacks** (lower detection), or make it **useless** (more false alarms).

## 4. Attacks we simulated and measured

| Attack | What the bad client does | Run with |
|---|---|---|
| Label flipping (targeted) | Relabels attack traffic as normal in its own data, then trains normally | `--attack label_flip` |
| Update scaling / sign flipping | Trains normally, then sends `global + strength x (update)` with a negative or large strength | `--attack scale` |
| Random noise update | Sends the global model plus random noise | `--attack noise` |

All of these run only inside the simulation, against our own data and models.

## 5. Attacks we describe but did not implement

| Attack | Idea | Possible defense |
|---|---|---|
| Backdoor | Model behaves normally except on a hidden trigger pattern chosen by the attacker | Update clipping plus noise, anomaly checks on updates |
| Inference / gradient leakage | Someone who sees an update tries to recover facts about the training data | Secure aggregation, differential privacy |
| Fake or duplicated clients (Sybil) | One attacker pretends to be many clients to outvote honest ones | Client authentication and enrollment |
| Lying about data size | FedAvg weights clients by the row count they report; a client can claim a huge number | Cap or verify reported sizes |
| Man-in-the-middle | Tampering with updates in transit | TLS and signed updates (the simulation runs on one machine, so there is no network here) |
| Compromised server | Server alters the global model or reads updates | Out of scope; assumed trusted |

## 6. Defenses we implemented and compared

| Defense | How it works | Strong against | Weak against |
|---|---|---|---|
| FedAvg (no defense) | Weighted average | Nothing | All of the above |
| Clipped FedAvg (`clippedavg`) | Shrinks any update longer than the median update | Huge updates (scaling, noise) | Normal-size updates pointing the wrong way (label flipping) |
| Median (`fedmedian`) | Per-weight median across clients | Most outlier updates | Colluding majority |
| Trimmed mean (`fedtrimmedavg`) | Drops the highest and lowest values per weight, then averages | Outlier updates | More bad clients than trimmed from each end |
| Krum (`krum`) | Keeps only the single update closest to the others | Outliers | Throws away honest data; hurts accuracy when clients differ a lot |
| Multi-Krum (`multikrum`) | Averages the several most typical updates | Outliers | Same as Krum, less severe |
| Bulyan (`bulyan`) | Multi-Krum selection then trimmed mean | Strongest guarantees | Needs at least 4f + 3 clients, so **cannot run with 5 clients and 1 bad one** |

`f` is the number of bad clients the defense assumes. Krum, Multi-Krum, Bulyan and trimmed mean need `f` as a setting;
in the experiments we give them the true number of bad clients, which a real defender would only be guessing.

## 7. Limitations (state these in the report)

- Experiments use a simulation on one machine with a small number of clients.
- Only up to 1 bad client out of 5 was tested by default. Results change with more bad clients, with different data splits (evenly mixed vs. very different per client), and with more or fewer clients.
- Robust methods can lower accuracy even without an attacker, and more so when clients' data differ a lot. Compare the "none" attack rows against plain FedAvg.
- We did not implement differential privacy or secure aggregation. They protect privacy of updates but cost accuracy or need extra machinery.
- Numbers depend on the dataset. Only runs on the mentor's real dataset belong in the final report.

## 8. How to reproduce

```
python -m data.preprocess
python -m data.split_clients
python -m security.run_experiments            # all attacks x all defenses
python -m security.run_experiments --quick    # smaller, faster
```
Single runs: `python -m federated.run_simulation --attack scale --malicious 1 --strategy fedmedian`.
Repeat with `SPLIT_MODE = "non_iid"` in `config.py` to see how uneven data changes the picture.
