"""Shared design and inputs of the power simulation for the volunteer-randomized field trial.

Design being simulated
- Volunteers are randomized 1:1. Control volunteers get the Volume list, treatment volunteers the
  WikiFlow list (Pairwise + Traffic Rule / SVD8 + age). Each list has 50 articles a month.
- Each month, every volunteer reviews K articles drawn at random from their own arm's list.
- Primary outcome: useful catches per volunteer-month, i.e. reviewed articles that surge that month
  and that the volunteer judges to need an update.
- Analysis: compare the volunteers' average useful catches per month between arms (Welch t-test, 5%).

Inputs
- Monthly surge counts on each list come from the 26 backtest months (2024-09 to 2026-10), so the
  simulation keeps the real month-to-month swings. Each simulated trial uses a few random months.
- q = the chance that a volunteer judges a surging article to need an update. Taken from the pilot,
  separately for each list (WikiFlow list 19/29, Volume list 8/17), and, as a check, equal for both
  lists (24/38 = 0.63). Each volunteer's q is shifted by a personal strictness term (SD 0.10).

This module only holds these shared pieces. The simulation itself is pilot/power_simulation_final.py.
"""
import gzip
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

K, LIST, STRICTNESS_SD = 15, 50, 0.10
SCENARIOS = {"pilot q by list": (19 / 29, 8 / 17), "equal q": (24 / 38, 24 / 38)}


def hits_at_50(rows, labels, scores):
    """Number of surges among the 50 highest-scored candidates, with the backtest's tie-breaking."""
    known = [r for r in rows if labels[r["key"]]["known"]]
    ranked = sorted(known, key=lambda r: (-scores[r["key"]], -r["current_count"], r["pageid"]))
    return sum(labels[r["key"]]["event"] for r in ranked[:50])


def list_surges():
    """Array of shape (26, 2): surges on the WikiFlow list and on the Volume list in each backtest month."""
    from data_analysis.pipeline import inputs
    panel, evaluation, labels, *_ = inputs(ROOT)
    stored = json.load(gzip.open(ROOT / "results" / "predictions.json.gz"))
    return np.array([[hits_at_50(evaluation[m], labels, stored[m]["pairwise_rule__svd"]),
                      hits_at_50(evaluation[m], labels, stored[m]["current_volume"])] for m in stored])
