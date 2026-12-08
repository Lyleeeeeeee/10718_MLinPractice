"""Temporal-shift experiment: a model trained once versus the model retrained every month.

The selected model (Pairwise + Traffic Rule / SVD8 + age) is trained once on the target months
2023-10 .. C-1 for a cutoff C, then frozen and used to score every month from 2024-09 to 2026-10
without retraining. Freezing keeps everything the model learned: the imputation values, the feature
scaling, the TF-IDF vocabulary and SVD projection of the article text, and the ranking weights. The
traffic rule has nothing to learn, so it is the same in both versions. Each month's traffic and text
are still used as input.

Ten cutoffs give the frozen model 2 to 11 months of training history. Every frozen model is compared
with the monthly-retrained backtest stored in results/predictions.json.gz, on the same 26 months
(476 surges), by pooled Recall@50.

Before the sweep, the script refits the retrained model for two months and checks that it reproduces
the stored backtest, so both versions are known to use identical settings.

Run from the repository root:
    python temporal_shift/cutoff_sweep.py [--output runs/temporal_shift]

Outputs (in --output):
    cutoff_sweep.csv          one row per cutoff: pooled hits and Recall@50 of both versions, and the
                              number of months in which each version found more surges
    cutoff_sweep_monthly.csv  hits of both versions for every cutoff and month
    temporal_shift_sweep.pdf  the figure in Section 4 of the report (needs matplotlib)

The reference copy of cutoff_sweep.csv is results/temporal_shift_cutoff_sweep.csv.
"""
import argparse
import csv
import gzip
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from data_analysis.pipeline import inputs, training_rows, features  # noqa: E402
from data_analysis.metrics import VALIDATION, TEST  # noqa: E402
from features.assembly import explicit_margin  # noqa: E402
from features.preprocessing import preprocess  # noqa: E402
from models.pairwise import training_objective, fit_weights, blend_rank_keys  # noqa: E402
from textual.representations import represent  # noqa: E402

MODEL = "pairwise_rule__svd"
# The model is trained on target months strictly before each cutoff.
CUTOFFS = ["2023-12", "2024-01", "2024-02", "2024-03", "2024-04", "2024-05",
           "2024-06", "2024-07", "2024-08", "2024-09"]
CHECK_MONTHS = ("2024-12", "2026-10")


def hits_at_50(rows, labels, scores):
    """Number of surges among the 50 highest-scored candidates, with the backtest's tie-breaking."""
    known = [r for r in rows if labels[r["key"]]["known"]]
    ranked = sorted(known, key=lambda r: (-scores[r["key"]], -r["current_count"], r["pageid"]))
    return sum(labels[r["key"]]["event"] for r in ranked[:50])


def frozen_training_rows(panel, cutoff):
    """The backtest's "expanded" training pool (all labelled rows before the cutoff)."""
    return [r for r in panel["rows"] if r["target_month"] < cutoff and panel["labels"][r["key"]]["known"]]


def fit_and_score(panel, train, rows, records, ages, embeddings):
    """Fit the selected model on `train` and return its blended score for every row in `rows`."""
    subset = {r["key"]: records[r["key"]] for r in train + rows}
    vectors, _ = represent(train, subset, embeddings, "svd")
    x, z, _ = preprocess(features(train, "pairwise_rule", "svd", records, ages, vectors),
                         features(rows, "pairwise_rule", "svd", records, ages, vectors))
    pairs, targets, weights, intercept = training_objective(train, panel["labels"], x, "pairwise")
    theta, _ = fit_weights(pairs, targets, weights, 1., intercept)
    values = blend_rank_keys([explicit_margin(r) for r in rows], z @ theta, .5)
    return {r["key"]: float(v) for r, v in zip(rows, values)}


def check_against_backtest(panel, evaluation, labels, records, ages, embeddings, stored):
    for month in CHECK_MONTHS:
        train = training_rows(panel, month, "expanded")
        local = fit_and_score(panel, train, evaluation[month], records, ages, embeddings)
        a = hits_at_50(evaluation[month], labels, local)
        b = hits_at_50(evaluation[month], labels, stored[month][MODEL])
        if a != b:
            raise SystemExit(f"Refit for {month} finds {a} surges, the stored backtest {b}")
        print(f"check {month}: refit reproduces the stored backtest ({a} surges)")


def write_csv(path, rows):
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def plot(summary, path):
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        print("matplotlib is not installed; skipped the figure")
        return
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9, "axes.edgecolor": "#888888",
                         "axes.labelcolor": "#333333", "xtick.color": "#555555", "ytick.color": "#555555"})
    x = [int(r["train_months"]) for r in summary]
    frozen = [r["fixed_recall"] * 100 for r in summary]
    retrained = summary[0]["expanding_recall"] * 100
    fig, ax = plt.subplots(figsize=(6.3, 2.7))
    ax.axhline(retrained, color="#1F3A5F", lw=1.6, ls="--", label=f"Retrained every month ({retrained:.1f}%)")
    ax.plot(x, frozen, color="#B5651D", lw=2, marker="o", ms=4.5, label="Trained once, then frozen")
    for xi, yi in zip(x, frozen):
        ax.annotate(f"{yi:.1f}", (xi, yi), textcoords="offset points", xytext=(0, -12 if yi < retrained else 6),
                    ha="center", fontsize=7.5, color="#B5651D")
    ax.set_xticks(x)
    ax.set_xlabel("Months of training data before the model was frozen")
    ax.set_ylabel("Pooled Recall@50 (%)")
    ax.set_ylim(41, 52)
    ax.grid(axis="y", color="#e5e5e5", lw=0.6)
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(frameon=False, fontsize=8, loc="lower right")
    fig.tight_layout()
    fig.savefig(path)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--output", type=Path, default=ROOT / "runs" / "temporal_shift")
    args = parser.parse_args(argv)
    args.output.mkdir(parents=True, exist_ok=True)

    panel, evaluation, labels, records, ages, embeddings = inputs(ROOT)
    stored = json.load(gzip.open(ROOT / "results" / "predictions.json.gz"))
    check_against_backtest(panel, evaluation, labels, records, ages, embeddings, stored)

    months = VALIDATION + TEST
    retrained = {m: hits_at_50(evaluation[m], labels, stored[m][MODEL]) for m in months}
    surges = {m: sum(labels[r["key"]]["event"] for r in evaluation[m] if labels[r["key"]]["known"]) for m in months}
    total = sum(surges.values())

    summary, monthly = [], []
    for cutoff in CUTOFFS:
        train = frozen_training_rows(panel, cutoff)
        last = max(r["target_month"] for r in train)
        frozen = {}
        for m in months:
            frozen[m] = hits_at_50(evaluation[m], labels, fit_and_score(panel, train, evaluation[m], records, ages, embeddings))
            monthly.append(dict(last_training_month=last, month=m, surges=surges[m],
                                fixed_hits=frozen[m], expanding_hits=retrained[m]))
        frozen_total, retrained_total = sum(frozen.values()), sum(retrained.values())
        row = dict(last_training_month=last, train_months=len({r["target_month"] for r in train}),
                   train_rows=len(train), train_surges=sum(panel["labels"][r["key"]]["event"] for r in train),
                   fixed_hits=frozen_total, expanding_hits=retrained_total,
                   fixed_recall=round(frozen_total / total, 4), expanding_recall=round(retrained_total / total, 4),
                   difference=round((retrained_total - frozen_total) / total, 4),
                   expanding_better=sum(retrained[m] > frozen[m] for m in months),
                   same=sum(retrained[m] == frozen[m] for m in months),
                   fixed_better=sum(retrained[m] < frozen[m] for m in months))
        summary.append(row)
        print(f"frozen after {row['train_months']:2d} months ({last}): {frozen_total}/{total} = "
              f"{row['fixed_recall']:.1%}; retrained {retrained_total}/{total} = {row['expanding_recall']:.1%}", flush=True)

    write_csv(args.output / "cutoff_sweep.csv", summary)
    write_csv(args.output / "cutoff_sweep_monthly.csv", monthly)
    plot(summary, args.output / "temporal_shift_sweep.pdf")
    print("wrote", args.output)


if __name__ == "__main__":
    main()
