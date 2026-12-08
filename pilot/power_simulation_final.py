"""Power of the volunteer-randomized trial in the final report, with dropout and longer studies.

Uses the design and inputs in pilot/power_simulation.py (volunteers randomized 1:1 to the WikiFlow or
the Volume list, 15 random articles from their own list each month, outcome = useful catches per
volunteer-month, Welch t-test at 5%), plus:
- Dropout: after each month, every volunteer who is still active stops with probability DROPOUT and
  does not come back. Months after dropping out count as zero useful catches, because the analysis
  keeps every volunteer in the arm they were assigned to and divides by the planned months.
- Study length of 3 or 6 months.

Each setting (scenario for q, study length, dropout, volunteers per arm) is simulated 4,000 times.
Power is the share of simulated trials in which the t-test finds WikiFlow significantly better. The
smallest detectable difference is 2.8 standard errors of the difference in arm means (1.96 for the 5%
test plus 0.84 for 80% power), averaged over the simulated trials.

Run from the repository root:
    python pilot/power_simulation_final.py [--output runs/pilot]

Writes power_simulation_final.csv to --output. The reference copy, whose numbers appear in Section 5.3
and Appendix F of the report, is results/power_simulation_final.csv.
"""
import argparse
import csv
import sys
from pathlib import Path

import numpy as np
from scipy import stats

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "pilot"))
from power_simulation import K, LIST, STRICTNESS_SD, SCENARIOS, list_surges  # noqa: E402

SIMS, SEED = 4000, 20261208
DROPOUTS = [0.0, 0.10]
MONTHS = [3, 6]
N_GRID = [6, 8, 10, 12, 15, 20, 25, 30, 40]


def simulate(surges, n, q, months, dropout, rng, sims=SIMS):
    rejections, ses, means = 0, [], []
    for _ in range(sims):
        chosen = surges[rng.choice(len(surges), months, replace=False)]
        arm_means = []
        for arm in (0, 1):
            qv = np.clip(q[arm] + rng.normal(0, STRICTNESS_SD, n), 0, 1)
            reviewed = rng.hypergeometric(chosen[:, arm], LIST - chosen[:, arm], K, size=(n, months))
            catches = rng.binomial(reviewed, qv[:, None])
            stays = rng.random((n, months)) >= dropout
            stays[:, 0] = True                      # everyone takes part in the first month
            active = np.cumprod(stays, axis=1)      # once a volunteer stops, they stay out
            arm_means.append((catches * active).sum(axis=1) / months)
        t, p = stats.ttest_ind(arm_means[0], arm_means[1], equal_var=False)
        rejections += (p < 0.05) and t > 0
        ses.append(np.sqrt(arm_means[0].var(ddof=1) / n + arm_means[1].var(ddof=1) / n))
        means.append([arm_means[0].mean(), arm_means[1].mean()])
    means = np.mean(means, axis=0)
    return rejections / sims, means, 2.8 * float(np.nanmean(ses))


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--output", type=Path, default=ROOT / "runs" / "pilot")
    args = parser.parse_args(argv)
    args.output.mkdir(parents=True, exist_ok=True)
    surges = list_surges()
    rng = np.random.default_rng(SEED)
    rows = []
    for name, q in SCENARIOS.items():
        for months in MONTHS:
            for dropout in DROPOUTS:
                for n in N_GRID:
                    power, means, mde = simulate(surges, n, q, months, dropout, rng)
                    row = dict(scenario=name, q_wikiflow=round(q[0], 3), q_volume=round(q[1], 3), months=months,
                               monthly_dropout=dropout, volunteers_per_arm=n, articles_per_volunteer_month=K,
                               mean_useful_catches_wikiflow=round(means[0], 3),
                               mean_useful_catches_volume=round(means[1], 3),
                               difference=round(means[0] - means[1], 3), min_detectable_difference=round(mde, 3),
                               power=round(power, 3))
                    rows.append(row)
                    print(name, months, dropout, n, row["difference"], row["min_detectable_difference"],
                          row["power"], flush=True)
    with (args.output / "power_simulation_final.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


if __name__ == "__main__":
    main()
