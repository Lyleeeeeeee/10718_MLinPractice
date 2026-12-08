# Temporal-shift experiment (report Section 4)

Our backtest retrains the selected model, Pairwise + Traffic Rule / SVD8 + age, at the start of every month. This folder checks whether that is necessary. It trains the same model once, freezes it, and lets it score all 26 evaluation months (September 2024 to October 2026) without retraining. The frozen model is then compared with the monthly-retrained backtest by pooled Recall@50.

To see how much training data a frozen model needs, the script freezes it after 2, 3, … up to 11 months of history. Freezing keeps everything the model learned: imputation values, feature scaling, the TF-IDF vocabulary and SVD projection for article text, and the ranking weights. The frozen model still receives each new month's traffic and text as input.

## Run

From the repository root, after installing `requirements.txt` (and `matplotlib` if you want the figure):

```sh
python temporal_shift/cutoff_sweep.py --output runs/temporal_shift
```

The script first refits the retrained model for two months and stops if it does not reproduce the stored backtest in `results/predictions.json.gz`. It then fits ten frozen models and scores every month with each of them. This takes about 6 minutes on a laptop.

## Outputs

| File | Content |
|---|---|
| `cutoff_sweep.csv` | One row per frozen model: months of history, surges found by the frozen and the retrained model, their pooled Recall@50, and the number of months in which each one found more surges |
| `cutoff_sweep_monthly.csv` | Surges found by both versions in every month, for every frozen model |
| `temporal_shift_sweep.pdf` | Figure in Section 4 of the report |

The reference copy of `cutoff_sweep.csv` is [`results/temporal_shift_cutoff_sweep.csv`](../results/temporal_shift_cutoff_sweep.csv). The figures quoted in the report come from it: the retrained model finds 230 of the 476 surges (48.3%), a model frozen after two or three months finds about 44%, and from about six months of history onward the two versions are about equal.

## Code

`cutoff_sweep.py` reuses the repository's own modules, so both versions share exactly the same features and settings:

- `frozen_training_rows` selects the backtest's "expanded" training pool (all labelled rows before the cutoff).
- `fit_and_score` builds the SVD text features and the five traffic features (`data_analysis.pipeline.features`, `textual.representations.represent`), standardizes them on the training rows (`features.preprocessing.preprocess`), fits the pairwise objective (`models.pairwise`), and blends the model score with the traffic rule at 0.5.
- `hits_at_50` counts surges among the 50 highest-scored candidates, with the same tie-breaking as the backtest.
- `check_against_backtest` confirms that this code reproduces the stored retrained scores before anything else runs.
