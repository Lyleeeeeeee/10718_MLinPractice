# WikiFlow

WikiFlow helps volunteers of WikiProject Artificial Intelligence decide which articles to check each month. Every month it ranks the quiet, recently unedited articles of the project and sends a worklist of the 50 articles most likely to see a surge of readers arriving through links from other Wikipedia pages (Clickstream incoming traffic). Volunteers can then update these articles before most of their readers arrive.

This repository contains the whole pipeline, from collecting public Wikimedia data to training and evaluating the models, together with the code behind the two analyses in the final report: the temporal-shift experiment and the field evaluation.

The selected system, Pairwise + Traffic Rule with SVD8 text features and article age, finds **71 of 149 surges (47.65% Recall@50)** in the six test months, compared with **56 of 149 (37.58%)** for the momentum baseline. All outcomes from May to October 2026 had been looked at during development, so these are retrospective results rather than an independent holdout.

## Install

Use **Python 3.13.5** and a fresh virtual environment, from the repository root:

```sh
python -m venv .venv
. .venv/bin/activate
python -m pip install -r requirements.txt
```

`requirements.txt` is enough to train and evaluate every model on the bundled data, and to rerun all analyses in the report. Two optional extras:

- `python -m pip install matplotlib` draws the temporal-shift figure.
- `python -m pip install -r requirements-encoder.txt` adds the MiniLM encoder, which is only needed to rebuild the text embeddings from scratch.

## Quick start

```sh
python run.py show                      # print the saved test results of every model
python run.py refit --output runs/refit # retrain every model month by month on the bundled data
python run.py verify                    # check file integrity, labels and saved metrics
python run.py test                      # run the automated tests
```

Always give `refit` a new output directory under `runs/`. The bundled data in `data/` lets everything run offline. To collect the sources again and rebuild the data, follow the [pipeline commands](docs/pipeline.md).

## Reproduce the report

Each analysis writes its outputs to a fresh folder under `runs/`. A reference copy of every result that the report quotes is kept in `results/`, so a rerun can be compared with it directly.

| Report part | Command | Reference result |
|---|---|---|
| Section 3: model comparison and selection | `python run.py refit --output runs/refit` | `results/validation_summary.csv`, `results/test_summary.csv`, `results/selection.json` |
| Section 4: temporal shift (retrained vs frozen model) | `python temporal_shift/cutoff_sweep.py --output runs/temporal_shift` | `results/temporal_shift_cutoff_sweep.csv` |
| Section 5.3 and Appendix F: power of the field trial | `python pilot/power_simulation_final.py --output runs/pilot` | `results/power_simulation_final.csv` |
| Section 5.4: pilot results | `python pilot/analyze_responses.py --ratings pilot/pilot_ratings.csv --output runs/pilot` | `results/pilot_results.csv` |
| Appendix G: pilot forms | `python pilot/make_survey_groups.py --output runs/pilot` | (writes the blinded forms and the hidden key) |

Rerunning these commands gives the same numbers. The pilot and power scripts use fixed seeds, and the temporal-shift script first checks that its refits reproduce the saved backtest. On a laptop, the temporal-shift sweep takes about 6 minutes and the power simulation about 9 minutes. The pilot scripts finish in seconds.

The temporal-shift and pilot folders have their own READMEs that explain the method and every output column: [temporal_shift/README.md](temporal_shift/README.md) and [pilot/README.md](pilot/README.md).

## How the code is organised

The pipeline runs in four stages, each in its own package. `run.py` is the single entry point for all of them.

**1. Data collection and preparation** ([data_pipeline/](data_pipeline/README.md))
- `acquisition.py` downloads monthly Clickstream counts, daily pageviews and revision metadata from Wikimedia, and can rebuild the project's article catalogue.
- `preparation.py` turns these into article-month rows. It applies the eligibility rules for a candidate (quiet traffic, no large recent edits, complete history) and computes the surge label.
- `assemble.py` combines traffic rows, article text and embeddings into the training inputs stored in `data/`.

**2. Article text** ([textual/](textual/README.md))
- `preparation.py` picks, for every article-month, the last revision before the month starts.
- `acquisition.py` fetches that revision's lead text and categories, and the earliest visible edit, used for article age.
- `encoding.py` computes MiniLM embeddings. `representations.py` turns text into the features the models use: TF-IDF reduced to eight dimensions with SVD, or MiniLM reduced to eight dimensions with PCA, both fitted on training months only.

**3. Features and models** ([features/](features/README.md), [models/](models/README.md))
- `features/numeric.py` computes the traffic features and the surge threshold. `features/assembly.py` puts together the inputs for each model and the traffic rule. `features/preprocessing.py` fills in missing values and standardizes features using training rows only.
- `models/logistic.py`, `models/trees.py` (LambdaRank and binary LightGBM) and `models/pairwise.py` (pairwise logistic ranking blended with the traffic rule) are the four learning recipes. The models README lists their settings and the three baselines.

**4. Evaluation** ([data_analysis/](data_analysis/README.md))
- `pipeline.py` runs the expanding-window backtest: for each month, every model is trained on all earlier labelled months and ranks that month's candidates.
- `metrics.py` computes Recall@50 and the other ranking metrics and selects the model on the validation months.
- `verify.py` recomputes the labels independently, checks the saved metrics, and checks every file against `manifest.json`.

**Report analyses**
- [temporal_shift/](temporal_shift/README.md): trains the selected model once, freezes it, and compares it with the monthly-retrained model (Section 4).
- [pilot/](pilot/README.md): builds and scores the September 2026 pilot and simulates the power of the proposed field trial (Section 5).

**Other folders**
- [data/](data/README.md): the frozen data bundle, with [attribution](data/ATTRIBUTION.md) for the Wikimedia sources.
- `results/`: saved predictions, monthly and summary metrics, and the reference results of the report analyses.
- `tests/`: automated tests for the pipeline, the science contracts and the report analyses.
- `docs/`: the [methodology](docs/methodology.md) (labels, features, rolling training and results) and the [pipeline commands](docs/pipeline.md).

## After editing files

`python run.py verify` checks every file in the repository against the hashes in `manifest.json`, so it fails after any edit or any new file. Once a change has been reviewed, refresh the inventory with:

```sh
python -m data_analysis.manifest --write
```

Run this in a clean checkout, because untracked local files would otherwise be added to the inventory.
