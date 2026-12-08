# Field evaluation: pilot and power simulation (report Section 5)

This folder holds the code behind the field evaluation. It has two parts. The first part built and scored the retrospective pilot of September 2026, in which raters judged whether articles from the WikiFlow list and the Volume list needed an update. The second part estimates how many volunteers the proposed randomized trial needs.

All scripts are run from the repository root and write to `runs/pilot/` unless `--output` says otherwise. The reference results that the report quotes are kept in `results/`.

## Reproduce the pilot table (Section 5.4)

```sh
python pilot/analyze_responses.py --ratings pilot/pilot_ratings.csv --output runs/pilot
```

This reads the de-identified ratings and writes `pilot_results.csv`, which should match [`results/pilot_results.csv`](../results/pilot_results.csv). It also prints the per-form summaries and Fisher tests that we looked at while writing the report.

`pilot_ratings.csv` has one row per rated article: the form (`S01`–`S08`), its position in the form, the article title, which list it came from (`model_only`, `volume_only` or `both`), whether it surged in September, the rater's answer, and the interest score. It contains no information about who the raters were. The raw Google Forms export is not published. With it, the same script recreates `pilot_ratings.csv` from scratch:

```sh
python pilot/make_survey_groups.py --output runs/pilot
python pilot/analyze_responses.py --responses "<raw export>.xlsx" --key runs/pilot/survey_key.csv --output runs/pilot
```

## Reproduce the power calculation (Section 5.3 and Appendix F)

```sh
python pilot/power_simulation_final.py --output runs/pilot
```

This writes `power_simulation_final.csv`, which should match [`results/power_simulation_final.csv`](../results/power_simulation_final.csv). It runs 4,000 simulated trials for each setting and takes about 9 minutes on a laptop.

One simulated trial works like this. Three months are drawn at random from the 26 backtest months, and the real number of surging articles on each list in those months is used. Every month, each simulated volunteer receives 15 random articles from their group's list. Each surging article among them becomes a useful catch with probability *q*, the pilot's share of surging articles that needed an update (19/29 on the WikiFlow list and 8/17 on the Volume list), shifted by a personal strictness that stays the same for that volunteer. After each month, every volunteer stops with probability 0.1, and the missed months count as zero catches. The two groups are then compared with a Welch *t*-test. Power is the share of simulated trials in which WikiFlow comes out significantly better.

The grid also covers the case where both lists share the same *q* (24/38), trials without dropout, and six-month trials. The planned design is the row `pilot q by list`, 3 months, dropout 0.1, 10 volunteers per group, with 80% power.

## Files

| File | Purpose |
|---|---|
| `make_survey_groups.py` | Builds the pilot: ranks September 2026 with the stored backtest scores, takes the top 50 of the WikiFlow list and of the Volume list, finds the version of each article on 31 August, and deals the 87 articles into eight balanced, blinded forms. Writes the hidden key, the form contents and a Google Apps Script |
| `create_forms.template.gs` | Template for the Google Apps Script that creates the eight Google Forms and the response spreadsheet |
| `oldids_as_of_2026-08-31.json` | Cached revision ids for the few articles without a bundled text snapshot, so `make_survey_groups.py` runs offline |
| `pilot_ratings.csv` | De-identified pilot ratings, the input to the pilot table |
| `analyze_responses.py` | Scores the pilot: groups the ratings by list and computes surges, useful catches, the share needing an update, substantial updates and mean interest |
| `power_simulation.py` | Shared design constants (15 articles a month, lists of 50, strictness SD 0.10, the two *q* scenarios) and `list_surges`, which counts the surges on each list in every backtest month |
| `power_simulation_final.py` | The power simulation itself |

The `make_survey_groups.py` step is deterministic (fixed seed 20261117), and `power_simulation_final.py` uses the fixed seed 20261208, so reruns give the same numbers.
