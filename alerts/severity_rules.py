"""Purpose: decides how serious an alert is (Low, Medium, High or Critical).

The rules are deliberately simple so they can be explained in the report:
  1. Start from a base level for the attack family (floods and web attacks are more
     dangerous than a scan).
  2. Go one level up if the model is very sure (attack score >= VERY_SURE).
  3. Go one level up during a burst: BURST_COUNT or more alerts of the same family
     within the last BURST_WINDOW flows.
Critical is reserved for alerts that meet BOTH 2 and 3 (a sustained, confident attack), so one
trigger alone never goes above High. Edit the numbers below to tune the behaviour.
"""
LEVELS = ["Low", "Medium", "High", "Critical"]

BASE_SEVERITY = {
    "DDoS": "High",
    "DoS": "High",
    "Mirai": "High",        # IoT botnet traffic
    "WebAttack": "High",    # injection, backdoor, XSS and similar
    "BruteForce": "Medium",
    "Spoofing": "Medium",
    "Recon": "Low",         # scanning is a warning sign, not yet damage
}
DEFAULT_SEVERITY = "Medium"  # family not listed above (or binary mode)

VERY_SURE = 0.99
BURST_COUNT = 30
BURST_WINDOW = 200


def rank(severity):
    """Number for a severity name: Low=0 ... Critical=3."""
    return LEVELS.index(severity)


def assess(family, score, recent_same_family):
    """Return (severity, reason) for one alert.

    family              predicted attack family
    score               attack score of the flow (0 to 1)
    recent_same_family  alerts of this family seen in the last BURST_WINDOW flows
    """
    level = rank(BASE_SEVERITY.get(family, DEFAULT_SEVERITY))
    reasons = [f"base {LEVELS[level]} for {family}"]
    triggers = 0
    if score >= VERY_SURE:
        level += 1
        triggers += 1
        reasons.append(f"score {score:.3f} >= {VERY_SURE}")
    if recent_same_family >= BURST_COUNT:
        level += 1
        triggers += 1
        reasons.append(f"burst of {recent_same_family} {family} alerts")
    level = min(level, rank("Critical") if triggers == 2 else rank("High"))
    return LEVELS[level], "; ".join(reasons)
