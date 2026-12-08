"""Build the blinded September 2026 pilot survey groups.

Model list: validation-selected Pairwise + Traffic Rule / SVD8 + age, trained on
labelled target months through August 2026 (the existing 2026-09 rolling fold).
Control list: current-volume Top 50 from the same candidate pool.

Run from the repository root:
    python pilot/make_survey_groups.py [--output runs/pilot]

Inputs: the bundled data, results/predictions.json.gz, pilot/create_forms.template.gs and
pilot/oldids_as_of_2026-08-31.json (cached revision ids for the few articles without a bundled
text snapshot, so the script runs offline).

Outputs (in --output):
  survey_key.csv      HIDDEN key: list source and outcome for each rated article.
  survey_forms.json   What raters see: per survey, ordered titles and frozen links.
  create_forms.gs     Google Apps Script that creates the eight Google Forms.
"""
import argparse
import csv
import gzip
import json
import random
import time
import urllib.parse
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
PILOT = Path(__file__).resolve().parent
MONTH, AS_OF = "2026-09", "2026-08-31T23:59:59Z"
MODEL, CONTROL, K = "pairwise_rule__svd", "current_volume", 50
N_SURVEYS, N_ANCHORS, SEED = 8, 0, 20261117
API = "https://en.wikipedia.org/w/api.php"


def load(path):
    return json.load(gzip.open(ROOT / path))


def top_k(scores, rows):
    order = sorted(scores, key=lambda k: (-scores[k], -rows[k]["current_count"], rows[k]["pageid"]))
    return order[:K]


def revision_as_of(pageid):
    query = urllib.parse.urlencode(dict(
        action="query", format="json", formatversion=2, prop="revisions", pageids=pageid,
        rvlimit=1, rvdir="older", rvstart=AS_OF, rvprop="ids|timestamp"))
    request = urllib.request.Request(f"{API}?{query}", headers={"User-Agent": "research-script/1.0"})
    page = json.load(urllib.request.urlopen(request, timeout=30))["query"]["pages"][0]
    revision = page["revisions"][0]
    return dict(oldid=revision["revid"], rev_timestamp=revision["timestamp"])


def frozen_revisions(keys, rows):
    """Last revision before 2026-09-01, the same snapshot the model's text features used.

    Taken from the bundled row snapshots; the API is queried only for rows without one.
    Any API answers already cached in oldids_as_of_2026-08-31.json are cross-checked.
    """
    row_snapshots = load("data/text/row_snapshots.json.gz")
    snapshots = load("data/text/snapshots.json.gz")
    cache_path = PILOT / "oldids_as_of_2026-08-31.json"
    cache = json.loads(cache_path.read_text()) if cache_path.exists() else {}
    result = {}
    for key in keys:
        pageid = rows[key]["pageid"]
        if key in row_snapshots:
            snap = snapshots[row_snapshots[key]]
            revision = dict(oldid=snap["revision_id"], rev_timestamp=snap["timestamp"])
            if str(pageid) in cache and cache[str(pageid)]["oldid"] != revision["oldid"]:
                raise ValueError(f"Bundled snapshot disagrees with API for page {pageid}")
        else:
            if str(pageid) not in cache:
                cache[str(pageid)] = revision_as_of(pageid)
                cache_path.write_text(json.dumps(cache, indent=1, sort_keys=True))
                time.sleep(2)
            revision = cache[str(pageid)]
        assert revision["rev_timestamp"] < "2026-09-01T00:00:00Z"
        result[pageid] = revision
    return result


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--output", type=Path, default=ROOT / "runs" / "pilot")
    out = parser.parse_args(argv).output
    out.mkdir(parents=True, exist_ok=True)
    rows = {r["key"]: r for r in load("data/evaluation_rows.json.gz")[MONTH]}
    labels = load("data/evaluation_labels.json.gz")
    predictions = load("results/predictions.json.gz")[MONTH]
    model, control = top_k(predictions[MODEL], rows), top_k(predictions[CONTROL], rows)
    model_rank = {k: i + 1 for i, k in enumerate(model)}
    control_rank = {k: i + 1 for i, k in enumerate(control)}
    source = {k: ("both" if k in model_rank and k in control_rank else
                  "model_only" if k in model_rank else "volume_only")
              for k in set(model) | set(control)}

    rng = random.Random(SEED)
    strata = {name: sorted(k for k, v in source.items() if v == name)
              for name in ("model_only", "volume_only", "both")}
    # Optional anchors (rated by every rater): alternate model-only and volume-only picks.
    anchors = []
    for i in range(N_ANCHORS):
        name = ("model_only", "volume_only")[i % 2]
        anchors.append(rng.choice(strata[name]))
        strata[name].remove(anchors[-1])

    # Stratify by list source x surge outcome; deal each stratum round-robin with a
    # rotating start so survey sizes and composition stay balanced.
    surveys, cursor = [[] for _ in range(N_SURVEYS)], 0
    for name in ("model_only", "volume_only", "both"):
        for event in (1, 0):
            block = [k for k in strata[name] if labels[k]["event"] == event]
            rng.shuffle(block)
            for key in block:
                surveys[cursor % N_SURVEYS].append(key)
                cursor += 1

    revisions = frozen_revisions(sorted(source), rows)
    forms, key_rows = [], []
    for index, members in enumerate(surveys, start=1):
        items = members + anchors
        rng.shuffle(items)
        survey_id = f"S{index:02d}"
        articles = []
        for position, key in enumerate(items, start=1):
            row, revision = rows[key], revisions[rows[key]["pageid"]]
            link = f"https://en.wikipedia.org/w/index.php?oldid={revision['oldid']}"
            articles.append(dict(title=row["article"], link=link))
            key_rows.append(dict(
                survey=survey_id, position=position, pageid=row["pageid"], title=row["article"],
                source=source[key], anchor=int(key in anchors),
                model_rank=model_rank.get(key, ""), volume_rank=control_rank.get(key, ""),
                surged=labels[key]["event"], actual_count=labels[key]["actual"],
                threshold=labels[key]["T"], oldid=revision["oldid"],
                rev_timestamp=revision["rev_timestamp"], link=link))
        forms.append(dict(survey=survey_id, articles=articles))

    with (out / "survey_key.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(key_rows[0]))
        writer.writeheader()
        writer.writerows(key_rows)
    (out / "survey_forms.json").write_text(json.dumps(forms, indent=1, ensure_ascii=False))
    template = (PILOT / "create_forms.template.gs").read_text()
    (out / "create_forms.gs").write_text(
        template.replace("__SURVEYS__", json.dumps(forms, indent=1, ensure_ascii=False)))

    print(f"model list surges {sum(labels[k]['event'] for k in model)}/{K}, "
          f"volume list surges {sum(labels[k]['event'] for k in control)}/{K}")
    print("anchors:", [rows[k]["article"] for k in anchors])
    for survey_id, members in zip((f["survey"] for f in forms), surveys):
        count = lambda name: sum(source[k] == name for k in members)
        print(survey_id, f"n={len(members) + N_ANCHORS}", f"model_only={count('model_only')}",
              f"volume_only={count('volume_only')}", f"both={count('both')}",
              f"surged={sum(labels[k]['event'] for k in members)}")


if __name__ == "__main__":
    main()
