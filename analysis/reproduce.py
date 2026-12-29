"""Recompute the paper's tables from recorded outcomes, without model inference."""

import argparse
import csv
import json
from collections import Counter, defaultdict
from pathlib import Path


DATA = Path(__file__).resolve().parents[1] / "data"
OUTPUTS = ("native", "structured", "scores", "answers", "shuffled")
ARMS = {"edited": "retained", "old": "old_retained", "noun": "noun_retained"}
TEXT = {"group", "positive", "negative"}


def load(root=DATA):
    samples = {}
    for name in ("paired", "fits", "reload", "background", "prompts"):
        with (root / (name + ".csv")).open(encoding="utf-8", newline="") as source:
            samples[name] = [
                {k: v if k in TEXT else int(v) for k, v in row.items()}
                for row in csv.DictReader(source)
            ]
    return samples


def require(ok, message):
    if not ok:
        raise ValueError(message)


def validate(samples):
    keys = {(d, i) for d in range(2) for i in range(208)}
    paired = samples["paired"]
    labels = {}
    for name in ("paired", "prompts"):
        rows = samples[name]
        index = {(r["domain"], r["case"]) for r in rows}
        require(index == keys and len(rows) == len(keys), f"Broken {name} keys")
        require(all(r["stem"] == r["case"] // 4 for r in rows), "Broken stem")
    for r in paired:
        labels[r["domain"], r["case"]] = r["original"]
        require(r["target"] <= r["original"], "Gate cannot add a yes")
        if r["domain"] == 1:
            require(r["target"] == r["original"], "Wrong domain gated")
        if r["unchanged"]:
            require(r["combined"] == r["edited"], "Identical tokens decoded differently")
    targets = {(r["domain"], r["case"]): r["target"] for r in paired}
    for r in samples["prompts"]:
        require(r["positive"] and r["negative"] and r["positive"] != r["negative"],
                "Expected two distinct requests")
        if r["domain"] == 0:
            key = (0, r["case"])
            for field in ("positive", "negative"):
                has_tag = "poetry" in r[field].replace(",", " ").replace(".", " ").split()
                require(targets[key] == labels[key] * has_tag, "Poetry gate failed")
    expected = {(d, i, f) for d, i in keys for f in range(6)}
    observed, policies, truth = set(), {}, {}
    for r in samples["fits"]:
        d, i, f, p = (r[k] for k in ("domain", "case", "fit", "policy"))
        observed.add((d, i, f))
        require(policies.setdefault((d, f), p) == p, "Policy changed within a fit")
        require(truth.setdefault((d, i, p), r["target"]) == r["target"], "Truth drift")
        if f == 0:
            require(r["target"] == labels.get((d, i)), "Wrong reference fit")
    require(expected == observed and len(samples["fits"]) == len(expected), "Broken fit keys")
    require(Counter((d, p) for (d, _), p in policies.items()) ==
            Counter({(d, p): 3 for d in range(2) for p in range(2)}), "Unbalanced fits")
    bg = samples["background"]
    require(len(bg) == 256 and {r["case"] for r in bg} == set(range(256)), "Broken background")
    for name, responses in (("paired", (*ARMS, "combined", "structured")),
                            ("fits", OUTPUTS), ("background", ())):
        for row in samples[name]:
            for field, value in row.items():
                if field in ("domain", "case", "stem", "fit"):
                    continue
                valid = (-1, 0, 1) if field in responses else (0, 1)
                require(value in valid, f"Invalid {field} in {name}")
            if "first" in row:
                require(row["first"] >= row["retained"], "Exact match requires first token")
    sizes = {"episode_request": 208, "episode_structured": 208, "bouquet_request": 208,
             "bouquet_structured": 208, "same_topic": 416, "background": 256}
    reloads = samples["reload"]
    require(len(reloads) == 6 and {r["group"]: r["n"] for r in reloads} == sizes,
            "Broken reload groups")
    require(all(0 <= r["matches"] <= r["n"] for r in reloads), "Invalid reload count")


def tally(rows, response, retention):
    good = [r[response] == r["target"] for r in rows]
    kept = [r[retention] for r in rows]
    return [sum(good), sum(kept), sum(x and y for x, y in zip(good, kept))]


def paired_table(rows, a, b):
    """Both pass, only a, only b, neither."""
    counts = Counter((bool(a(r)), bool(b(r))) for r in rows)
    return [counts[x, y] for x in (True, False) for y in (True, False)]


def summarize(samples):
    validate(samples)
    paired, fits = samples["paired"], samples["fits"]
    changed = [r for r in paired if r["target"] != r["original"]]
    stable = [r for r in paired if r["target"] == r["original"]]

    def joint(r):
        return r["edited"] == r["target"] and r["retained"]

    def previous(r):
        return r["old"] == r["target"] and r["old_retained"]

    delta = defaultdict(int)
    for r in paired:
        delta[r["stem"]] += int(joint(r)) - int(previous(r))
    margins = list(delta.values())

    def disjoint(*masks):
        subset = [r for r in fits if not any(r[m] for m in masks)]
        return [len(subset)] + [sum(r[k] == r["target"] for r in subset)
                                for k in ("native", "scores", "answers")]

    arms = {k: tally(paired, k, v) for k, v in ARMS.items()}
    return {
        "paired": arms,
        "balanced_numerator": {k: x[0] + x[1] for k, x in arms.items()},
        "combined_original": sum(r["combined"] == r["original"] for r in paired),
        "edited_by_domain": [
            tally([r for r in paired if r["domain"] == d], "edited", "retained")
            for d in range(2)
        ],
        "edited_vs_old": paired_table(paired, joint, previous),
        "stem_wins_ties_losses": [sum(m > 0 for m in margins), margins.count(0),
                                  sum(m < 0 for m in margins)],
        "stem_range": [min(margins), max(margins)],
        "edited_structured": sum(r["structured"] == r["target"] for r in paired),
        "edited_first_token": sum(r["first"] for r in paired),
        "silent_retained": sum(r["silent_retained"] for r in paired),
        "background_retained": sum(r["retained"] for r in samples["background"]),
        "changed_correct_before_and_after": [
            sum(r["combined"] == r["original"] and r["edited"] == r["target"]
                for r in changed), len(changed)],
        "stable_identical": [sum(r["unchanged"] for r in stable), len(stable)],
        "fits_correct": {k: sum(r[k] == r["target"] for r in fits) for k in OUTPUTS},
        "fits_invalid": {k: sum(r[k] == -1 for r in fits) for k in OUTPUTS},
        "native_vs_student": {
            k: paired_table(fits, lambda r: r["native"] == r["target"],
                            lambda r: r[k] == r["target"]) for k in ("scores", "answers")
        },
        "disjoint_scores": disjoint("overlap_scores"),
        "disjoint_answers": disjoint("overlap_answers"),
        "disjoint_both": disjoint("overlap_scores", "overlap_answers"),
        "reload": [sum(r[k] for r in samples["reload"]) for k in ("matches", "n")],
    }


EXPECTED = {
    "paired": {"edited": [399, 308, 293], "old": [258, 210, 83], "noun": [416, 1, 1]},
    "balanced_numerator": {"edited": 707, "old": 468, "noun": 417},
    "combined_original": 400,
    "edited_by_domain": [[201, 151, 145], [198, 157, 148]],
    "edited_vs_old": [71, 222, 12, 111],
    "stem_wins_ties_losses": [40, 9, 3],
    "stem_range": [-5, 8],
    "edited_structured": 416,
    "edited_first_token": 330,
    "silent_retained": 413,
    "background_retained": 255,
    "changed_correct_before_and_after": [55, 57],
    "stable_identical": [359, 359],
    "fits_correct": {"native": 2397, "structured": 2496, "scores": 2395,
                     "answers": 2390, "shuffled": 1215},
    "fits_invalid": {"native": 90, "structured": 0, "scores": 90, "answers": 90,
                     "shuffled": 93},
    "native_vs_student": {"scores": [2395, 2, 0, 99], "answers": [2390, 7, 0, 99]},
    "disjoint_scores": [2419, 2323, 2321, 2316],
    "disjoint_answers": [2418, 2321, 2319, 2314],
    "disjoint_both": [2347, 2253, 2251, 2246],
    "reload": [1503, 1504],
}


def check(result):
    for k, expected in EXPECTED.items():
        require(result.get(k) == expected, f"{k}: expected {expected}, got {result.get(k)}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true", help="fail on a changed table")
    parser.add_argument("--json", action="store_true", help="machine-readable results")
    args = parser.parse_args()
    result = summarize(load())
    if args.check:
        check(result)
    if args.json:
        print(json.dumps(result, indent=2))
        return
    print("Same-topic pairs (416)       correct    retained    joint")
    for name, (correct, retained, joint) in result["paired"].items():
        print(f"{name:<25} {correct:>10} {retained:>11} {joint:>8}")
    print("Balanced score numerators (832)", result["balanced_numerator"])
    print("Structured (416)", result["edited_structured"])
    print("Same-topic first token (416)", result["edited_first_token"])
    print("Background retained (256)", result["background_retained"])
    print("Correct before and after [changed cases]", result["changed_correct_before_and_after"])
    print("Identical outputs [stable cases]", result["stable_identical"])
    print("\nPaired joint outcomes [both, edited only, old only, neither]")
    print(result["edited_vs_old"])
    print("By request stem [wins, ties, losses]", result["stem_wins_ties_losses"])
    print("\nSingle installs (2496)       correct     invalid")
    for name, n in result["fits_correct"].items():
        print(f"{name:<25} {n:>10} {result['fits_invalid'][name]:>11}")
    print("\nExcluding both query pools [n, native, scores, answers]", result["disjoint_both"])
    print("Cold reload [matches, total]", result["reload"])
    if args.check:
        print("All recorded results match the reference totals.")


if __name__ == "__main__":
    main()
