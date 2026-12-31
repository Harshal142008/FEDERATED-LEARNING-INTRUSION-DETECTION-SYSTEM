"""Purpose: update clipping defense.

FedAvg that limits how far any one client can move the model in a round. For every
client, update = (client weights - global weights). Updates longer than
`clip_multiplier` x (median update length of all clients) are shrunk to that length,
then the clipped weights are averaged as usual.

Honest clients have updates of similar size, so they are barely touched. A client that
sends a huge update (e.g. scaled weights) is cut down to size. It does not help against
an update that is normal in size but points the wrong way (e.g. label flipping).
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from logging import INFO

import numpy as np
import torch
from flwr.app import ArrayRecord
from flwr.common.logger import log
from flwr.serverapp.strategy import FedAvg


def update_norm(delta):
    """Length (L2 norm) of an update given as a dict of tensors."""
    return float(torch.sqrt(sum((d.double() ** 2).sum() for d in delta.values())))


def clip_updates(global_state, client_states, clip_multiplier):
    """Return (clipped client states, bound, norms, number clipped)."""
    deltas = [{k: s[k] - global_state[k] for k in global_state if torch.is_floating_point(global_state[k])}
              for s in client_states]
    norms = [update_norm(d) for d in deltas]
    bound = clip_multiplier * float(np.median(norms))
    clipped, n_clipped = [], 0
    for state, delta, norm in zip(client_states, deltas, norms):
        factor = 1.0 if (bound <= 0 or norm <= bound) else bound / norm
        n_clipped += factor < 1.0
        new_state = dict(state)
        for k, d in delta.items():
            new_state[k] = global_state[k] + factor * d
        clipped.append(new_state)
    return clipped, bound, norms, n_clipped


def weighted_average(states, weights):
    total = float(sum(weights))
    out = {}
    for k in states[0]:
        if torch.is_floating_point(states[0][k]):
            out[k] = sum(w * s[k] for w, s in zip(weights, states)) / total
        else:
            out[k] = states[0][k].clone()
    return out


class ClippedFedAvg(FedAvg):
    """FedAvg with adaptive update clipping."""

    def __init__(self, *args, clip_multiplier=1.0, **kwargs):
        super().__init__(*args, **kwargs)
        self.clip_multiplier = clip_multiplier
        self._global_state = None

    def configure_train(self, server_round, arrays, config, grid):
        self._global_state = arrays.to_torch_state_dict()    # remember the model we sent out
        return super().configure_train(server_round, arrays, config, grid)

    def aggregate_train(self, server_round, replies):
        valid, _ = self._check_and_log_replies(replies, is_train=True)
        if not valid:
            return None, None
        contents = [m.content for m in valid]
        states = [c[self.arrayrecord_key].to_torch_state_dict() for c in contents]
        weights = []
        for c in contents:
            for rec in c.metric_records.values():
                if self.weighted_by_key in rec:
                    weights.append(float(rec[self.weighted_by_key]))
                    break

        clipped, bound, norms, n_clipped = clip_updates(self._global_state, states, self.clip_multiplier)
        log(INFO, "clipping: bound %.4f, update sizes %s, %d clipped",
            bound, [round(n, 3) for n in norms], n_clipped)
        arrays = ArrayRecord(torch_state_dict=weighted_average(clipped, weights))
        metrics = self.train_metrics_aggr_fn(contents, self.weighted_by_key)
        return arrays, metrics
