"""Purpose: federated learning client (local training).

Each simulated client owns one data file (data/clients/client_N.npz). It never sends
that data anywhere: it receives the global weights, trains on its own data, and
sends back only the updated weights and its row count.

Clients are honest by default. Only when the server's config names this client as
malicious (security experiments) are the hooks from security/attacks applied.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import torch
from flwr.app import ArrayRecord, Context, Message, MetricRecord, RecordDict
from flwr.clientapp import ClientApp
from torch import nn

from models.model import build_model, load_client, load_meta, make_loader, train_one_epoch
from security.attacks import AttackConfig
from security.attacks.label_flip_client import apply_label_flip
from security.attacks.model_poison_client import apply_model_poison

app = ClientApp()


def local_class_weights(y, n_classes):
    """Balanced class weights computed from this client's own data only."""
    counts = np.bincount(y, minlength=n_classes)
    present = counts > 0
    weights = np.zeros(n_classes, dtype=np.float32)
    weights[present] = len(y) / (present.sum() * counts[present])
    return torch.tensor(weights)


def train_locally(model, X, y, n_classes, local_epochs, batch_size, lr, seed):
    """Train the model on this client's data. Returns the mean training loss."""
    torch.manual_seed(seed)
    loader = make_loader(X, y, batch_size, shuffle=True)
    loss_fn = nn.CrossEntropyLoss(weight=local_class_weights(y, n_classes))
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    losses = [train_one_epoch(model, loader, optimizer, loss_fn, torch.device("cpu"))
              for _ in range(local_epochs)]
    return float(np.mean(losses))


@app.train()
def train(msg: Message, context: Context) -> Message:
    torch.set_num_threads(1)   # several clients share the CPU cores
    partition_id = int(context.node_config["partition-id"])
    client_number = partition_id + 1          # client files are numbered from 1
    meta = load_meta()

    # 1. receive the global model and this round's settings from the server
    model = build_model(meta)
    global_state = {k: v.clone() for k, v in msg.content["arrays"].to_torch_state_dict().items()}
    model.load_state_dict(global_state)
    cfg = msg.content["config"]
    attack = AttackConfig.from_record(cfg)

    # 2. train on this client's private data
    X, y = load_client(client_number)
    seed = int(cfg["seed"]) + 1000 * partition_id + int(cfg["server-round"])
    y = apply_label_flip(y, attack, client_number, seed)       # no-op for honest clients
    loss = train_locally(model, X, y, meta["n_classes"], int(cfg["local-epochs"]),
                         int(cfg["batch-size"]), float(cfg["lr"]), seed)

    # 3. send back only the weights and how many rows were used
    state = apply_model_poison(global_state, model.state_dict(), attack, client_number, seed)
    content = RecordDict({
        "arrays": ArrayRecord(torch_state_dict=state),
        "metrics": MetricRecord({"train_loss": loss, "num-examples": int(len(y))}),
    })
    return Message(content=content, reply_to=msg)
