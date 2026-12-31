"""Purpose: shared settings for the simulated attacks used in robustness experiments.

An attack is described by an AttackConfig. The server puts it into the training
config it sends to every client; each client then checks whether IT is one of the
malicious ones. Honest clients ignore it completely.

Client numbers are 1-based and match the data files (client_1.npz, client_2.npz, ...).
"""
from dataclasses import dataclass

# none        no attack (clean run)
# label_flip  malicious client relabels attack traffic as normal before training
# scale       malicious client sends its update multiplied by `strength`
#             (negative = pushes the model the wrong way, large = overpowers the average)
# noise       malicious client sends the global model plus random noise of size `strength`
ATTACKS = ["none", "label_flip", "scale", "noise"]

DEFAULT_STRENGTH = {"none": 0.0, "label_flip": 0.0, "scale": -5.0, "noise": 1.0}


def resolve_strength(kind, strength=None):
    """Use the attack's default strength when none is given."""
    return DEFAULT_STRENGTH[kind] if strength is None else float(strength)


@dataclass
class AttackConfig:
    kind: str = "none"
    malicious: tuple = ()          # 1-based client numbers
    strength: float = 0.0
    flip_fraction: float = 1.0     # label_flip: share of attack rows that get relabelled

    def applies_to(self, client_number):
        return self.kind != "none" and int(client_number) in self.malicious

    def to_record(self):
        """Plain values that can travel inside a Flower ConfigRecord."""
        return {
            "attack": self.kind,
            "malicious-clients": ",".join(str(c) for c in self.malicious),
            "attack-strength": float(self.strength),
            "flip-fraction": float(self.flip_fraction),
        }

    @classmethod
    def from_record(cls, cfg):
        if "attack" not in cfg:
            return cls()
        ids = tuple(int(x) for x in str(cfg["malicious-clients"]).split(",") if x.strip())
        return cls(kind=str(cfg["attack"]), malicious=ids,
                   strength=float(cfg["attack-strength"]),
                   flip_fraction=float(cfg["flip-fraction"]))
