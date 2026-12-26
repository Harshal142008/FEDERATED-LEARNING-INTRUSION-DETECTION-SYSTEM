"""Purpose: computes precision, recall, F1, false positive rate and confusion matrix.

Convention used everywhere in the project: class 0 is normal traffic.
For an IDS the numbers that matter most are:
    detection rate (attack recall) - how many real attacks were caught
    false positive rate            - how many normal flows were wrongly flagged
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
from sklearn.metrics import confusion_matrix, precision_recall_fscore_support, roc_curve

from models.model import predict_proba


def binary_view_metrics(true_attack, pred_attack):
    """Attack-vs-normal metrics. Both inputs are boolean arrays (True = attack)."""
    true_attack = np.asarray(true_attack, dtype=bool)
    pred_attack = np.asarray(pred_attack, dtype=bool)
    tp = int(np.sum(true_attack & pred_attack))
    fp = int(np.sum(~true_attack & pred_attack))
    tn = int(np.sum(~true_attack & ~pred_attack))
    fn = int(np.sum(true_attack & ~pred_attack))
    precision = tp / (tp + fp) if (tp + fp) else 0.0
    recall = tp / (tp + fn) if (tp + fn) else 0.0
    f1 = 2 * precision * recall / (precision + recall) if (precision + recall) else 0.0
    fpr = fp / (fp + tn) if (fp + tn) else 0.0
    return {
        "attack_precision": precision, "attack_recall": recall, "attack_f1": f1,
        "false_positive_rate": fpr, "tp": tp, "fp": fp, "tn": tn, "fn": fn,
    }


def compute_metrics(y_true, y_pred, class_names):
    """Full metrics for a set of predictions."""
    y_true, y_pred = np.asarray(y_true), np.asarray(y_pred)
    labels = list(range(len(class_names)))
    p, r, f, support = precision_recall_fscore_support(y_true, y_pred, labels=labels, average=None, zero_division=0)
    metrics = {
        "accuracy": float(np.mean(y_true == y_pred)),
        "macro_precision": float(p.mean()),
        "macro_recall": float(r.mean()),
        "macro_f1": float(f.mean()),
        "per_class": [
            {"class": class_names[i], "precision": float(p[i]), "recall": float(r[i]),
             "f1": float(f[i]), "support": int(support[i])}
            for i in labels
        ],
        "confusion_matrix": confusion_matrix(y_true, y_pred, labels=labels).tolist(),
    }
    metrics.update(binary_view_metrics(y_true != 0, y_pred != 0))
    return metrics


def attack_score(probs):
    """Probability that a flow is an attack = 1 - P(normal). Used for alerts."""
    return 1.0 - np.asarray(probs)[:, 0]


def choose_threshold(y_true, score, max_fpr=0.01):
    """Pick the alert threshold: catch as many attacks as possible while keeping
    false alarms on normal traffic at or below max_fpr (default 1%).

    A flow raises an alert when score >= threshold. Use validation data, not test.
    """
    true_attack = np.asarray(y_true) != 0
    if true_attack.all() or (~true_attack).all():
        return 0.5   # only one kind of traffic present, nothing to tune
    fpr, tpr, thresholds = roc_curve(true_attack, score)
    allowed = np.where(fpr <= max_fpr)[0]
    best = allowed[np.argmax(tpr[allowed])]
    return float(min(thresholds[best], 1.0))


def evaluate_model(model, X, y, class_names, device, threshold=None):
    """Run the model on (X, y). Returns (metrics, probabilities).

    If threshold is given, metrics["at_threshold"] holds the attack-vs-normal
    results when alerts are raised at that threshold.
    """
    probs = predict_proba(model, X, device)
    metrics = compute_metrics(y, probs.argmax(axis=1), class_names)
    if threshold is not None:
        at = binary_view_metrics(np.asarray(y) != 0, attack_score(probs) >= threshold)
        at["threshold"] = float(threshold)
        metrics["at_threshold"] = at
    return metrics, probs


def print_metrics(metrics, title):
    print(f"\n=== {title} ===")
    print(f"accuracy {metrics['accuracy']:.4f} | macro F1 {metrics['macro_f1']:.4f}")
    print(f"attack detection rate {metrics['attack_recall']:.4f} | attack precision "
          f"{metrics['attack_precision']:.4f} | false positive rate {metrics['false_positive_rate']:.4f}")
    if "at_threshold" in metrics:
        a = metrics["at_threshold"]
        print(f"at alert threshold {a['threshold']:.4f}: detection rate {a['attack_recall']:.4f} | "
              f"precision {a['attack_precision']:.4f} | false positive rate {a['false_positive_rate']:.4f}")
    for c in metrics["per_class"]:
        print(f"  {c['class']:<14} precision {c['precision']:.3f}  recall {c['recall']:.3f}  "
              f"f1 {c['f1']:.3f}  support {c['support']}")
    print("confusion matrix (rows = true, columns = predicted):")
    for row in metrics["confusion_matrix"]:
        print("  ", row)
