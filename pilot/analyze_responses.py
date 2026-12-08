"""Score the September 2026 pilot: compare the two lists on the raters' answers.

The pilot table in Section 5.4 of the report (results/pilot_results.csv) is reproduced from the
de-identified ratings that ship with the repository:

    python pilot/analyze_responses.py --ratings pilot/pilot_ratings.csv [--output runs/pilot]

The ratings were first extracted from the raw Google Forms export, which is not public:

    python pilot/analyze_responses.py --responses "WikiFlow pilot responses (September 2026).xlsx" \
        --key runs/pilot/survey_key.csv

In the export, sheet "Form Responses N" holds the answers to survey S0N (forms were created and
linked in order S01..S08), and column "[i] ..." refers to position i of that survey in the key
written by pilot/make_survey_groups.py. "Needs an update" = substantial or minor; "Can't tell"
counts as no.

Outputs (in --output): pilot_results.csv, one row per group of articles, and, in --responses mode,
pilot_ratings.csv, one row per rated article without any rater information.
"""
import argparse
import csv
import re
from pathlib import Path

from scipy.stats import fisher_exact

ROOT = Path(__file__).resolve().parents[1]
RATING_FIELDS = ["survey", "position", "title", "source", "surged", "answer", "need", "substantial", "interest"]


def load_answers(path):
    import openpyxl
    workbook = openpyxl.load_workbook(path, read_only=True)
    answers = {}
    for sheet in workbook:
        match = re.fullmatch(r"Form Responses (\d+)", sheet.title)
        if not match:
            continue
        rows = list(sheet.iter_rows(values_only=True))
        if len(rows) != 2:
            raise ValueError(f"{sheet.title}: expected exactly one response, found {len(rows) - 1}")
        survey = f"S{int(match.group(1)):02d}"
        for header, value in zip(rows[0], rows[1]):
            item = re.match(r"\[(\d+)\] (As of|How interested)", str(header))
            if item:
                kind = "need" if item.group(2) == "As of" else "interest"
                answers.setdefault((survey, int(item.group(1))), {})[kind] = value
    return answers


def summarize(rows, label):
    n = len(rows)
    surged = [r for r in rows if r["surged"]]
    need = sum(r["need"] for r in rows)
    catches = sum(r["need"] for r in surged)
    return dict(group=label, articles=n, surged=len(surged), useful_catches=catches,
                useful_catch_share=catches / n, need_update=need, need_update_share=need / n,
                substantial=sum(r["substantial"] for r in rows),
                mean_interest=sum(r["interest"] for r in rows) / n,
                q=catches / len(surged) if surged else float("nan"))


def ratings_from_responses(responses, key_path):
    answers = load_answers(responses)
    key = list(csv.DictReader(key_path.open()))
    rows = []
    for k in key:
        answer = answers[(k["survey"], int(k["position"]))]
        text = answer["need"]
        rows.append(dict(k, surged=int(k["surged"]), need=int(text.startswith("Yes")),
                         substantial=int(text.startswith("Yes — substantial")),
                         interest=float(answer["interest"]), answer=text))
    if len(answers) != len(rows):
        raise ValueError("Answer count does not match the key")
    return rows


def ratings_from_csv(path):
    with path.open() as stream:
        return [dict(r, surged=int(r["surged"]), need=int(r["need"]), substantial=int(r["substantial"]),
                     interest=float(r["interest"])) for r in csv.DictReader(stream)]


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--ratings", type=Path, help="de-identified ratings, e.g. pilot/pilot_ratings.csv")
    source.add_argument("--responses", type=Path, help="raw Google Forms export (.xlsx)")
    parser.add_argument("--key", type=Path, default=ROOT / "runs" / "pilot" / "survey_key.csv",
                        help="hidden key from make_survey_groups.py (only with --responses)")
    parser.add_argument("--output", type=Path, default=ROOT / "runs" / "pilot")
    args = parser.parse_args(argv)
    args.output.mkdir(parents=True, exist_ok=True)
    if args.ratings:
        rows = ratings_from_csv(args.ratings)
    else:
        rows = ratings_from_responses(args.responses, args.key)

    by = lambda *sources: [r for r in rows if r["source"] in sources]
    table = [summarize(by("model_only"), "Only on the WikiFlow list"),
             summarize(by("volume_only"), "Only on the Volume list"),
             summarize(by("both"), "On both lists"),
             summarize(by("model_only", "both"), "WikiFlow list"),
             summarize(by("volume_only", "both"), "Volume list"),
             summarize(rows, "All rated articles")]
    for name in ("surged", "not surged"):
        table.append(summarize([r for r in rows if r["surged"] == (name == "surged")], f"All, {name}"))

    with (args.output / "pilot_results.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(table[0]))
        writer.writeheader()
        writer.writerows(table)
    if args.responses:
        with (args.output / "pilot_ratings.csv").open("w", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=RATING_FIELDS, extrasaction="ignore")
            writer.writeheader()
            writer.writerows(rows)

    for t in table:
        print(f"{t['group']:28s} n={t['articles']:3d} surged={t['surged']:2d} "
              f"useful={t['useful_catches']:2d} ({t['useful_catch_share']:.1%}) "
              f"need={t['need_update']:2d} ({t['need_update_share']:.1%}) "
              f"substantial={t['substantial']:2d} interest={t['mean_interest']:.2f} q={t['q']:.2f}")
    m, v = by("model_only"), by("volume_only")
    for outcome in ("useful", "need"):
        hit = (lambda r: r["surged"] and r["need"]) if outcome == "useful" else (lambda r: r["need"])
        a, b = sum(map(hit, m)), sum(map(hit, v))
        p = fisher_exact([[a, len(m) - a], [b, len(v) - b]])[1]
        print(f"{outcome}: WikiFlow-only {a}/{len(m)} vs Volume-only {b}/{len(v)}, Fisher two-sided p={p:.3f}")
    print("per-form need-update share:")
    for survey in sorted({r["survey"] for r in rows}):
        sel = [r for r in rows if r["survey"] == survey]
        print(f"  {survey}: {sum(r['need'] for r in sel)}/{len(sel)} need, mean interest "
              f"{sum(r['interest'] for r in sel) / len(sel):.2f}")


if __name__ == "__main__":
    main()
