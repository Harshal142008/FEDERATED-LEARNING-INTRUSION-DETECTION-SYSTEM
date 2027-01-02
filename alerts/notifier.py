"""Purpose: tells the operator about an alert. Works fully offline.

Two channels:
  console   alerts at or above a minimum severity are printed (coloured when the terminal allows it)
  log file  every alert is appended to alerts/alerts.log, one line each
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import config
from alerts.severity_rules import rank

COLOURS = {"Low": "\033[36m", "Medium": "\033[33m", "High": "\033[31m", "Critical": "\033[1;97;41m"}
RESET = "\033[0m"


class Notifier:
    def __init__(self, min_level=None, log_path=None, quiet=False):
        self.min_rank = rank(min_level or config.ALERT_MIN_NOTIFY)
        self.log_path = Path(log_path or config.ALERT_LOG_PATH)
        self.log_path.parent.mkdir(parents=True, exist_ok=True)
        self.quiet = quiet
        self.colour = sys.stdout.isatty()
        self._log = open(self.log_path, "a", encoding="utf-8")

    def notify(self, a):
        """a: alert dict (ts, flow_id, family, severity, severity_rank, score, confidence)."""
        line = (f"{a['ts']} | {a['severity']:<8} | {a['family']:<10} | flow {a['flow_id']} | "
                f"score {a['score']:.3f} | confidence {a['confidence']:.2f}")
        self._log.write(line + "\n")
        if not self.quiet and a["severity_rank"] >= self.min_rank:
            tag = f"[{a['severity'].upper()}]"
            if self.colour:
                tag = f"{COLOURS[a['severity']]}{tag}{RESET}"
            print(f"{tag} {a['family']} detected on flow {a['flow_id']} "
                  f"(score {a['score']:.3f}, confidence {a['confidence']:.2f})  - {a['reason']}")

    def close(self):
        self._log.flush()
        self._log.close()
