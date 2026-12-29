"""Replay saved Glimmer predictions without PyTorch, the editor or the donor."""
import csv
from itertools import product
from pathlib import Path

DATA = Path(__file__).resolve().parents[1] / "data" / "editor.csv"
TRAIN = {"358","234","123","016","456","347","236","345",
         "256","026","027","136","126","015","124","013"}
RUNS = ("v7_hints", "v9_hints", "v9_plain")
TASKS = ("write", "transfer", "read")


def unpack(text):
    v = tuple(map(int, text.split()))
    if len(v) != 8:
        raise ValueError("Expected eight coordinates")
    return v


def reorder(xs, layout):
    if sorted(map(abs, layout)) != list(range(1, 9)):
        raise ValueError("Invalid signed permutation")
    return tuple(xs[abs(i)-1] * (1 if i > 0 else -1) for i in layout)


def evaluate(weights, features):
    """Two ReLU branches with opposite output weights."""
    return sum(w * max(0, x) - w * max(0, -x)
               for w, x in zip(weights, features, strict=True)) > 0


def replay(path=DATA):
    totals = {k: [0, 0, 0] for k in (*RUNS, "analytical")}
    tasks, rules, groups = set(), set(), set()
    inputs = list(product((-1, 1), repeat=8))
    with path.open(encoding="utf8") as stream:
        for row in csv.DictReader(stream):
            i, task = int(row["case"]), row["task"]
            col = TASKS.index(task)
            if (i, task) in tasks:
                raise ValueError("Duplicate case")
            tasks.add((i, task))
            rule = unpack(row["rule"])
            rules.add((i, rule))
            group = "".join(str(j) for j, w in enumerate(rule) if w)
            if group in TRAIN or len(group) != 3 or max(map(abs,rule)) != 1:
                raise ValueError("Invalid development triplet")
            groups.add(group)
            dst = unpack(row["output_order"])
            src = unpack(row["source_order"])
            donor = unpack(row["source_weights_x2"])
            if donor != reorder(rule, src):
                raise ValueError("Inconsistent donor")
            decoded = {abs(k): (v if k > 0 else -v) for k, v in zip(src, donor)}
            baseline = rule if task == "write" else tuple(decoded[j] for j in range(1, 9))
            answers = {key: unpack(row[key]) for key in RUNS}
            answers["analytical"] = reorder(baseline, dst)
            # An input is correct if two of three signed conditions hold.
            truth = [sum(s == x for s, x in zip(rule, xs)) >= 2 for xs in inputs]
            features = [reorder(xs, dst) for xs in inputs]
            for key, w in answers.items():
                if max(map(abs,w)) > 1:
                    raise ValueError("Bad output sign")
                totals[key][col] += [evaluate(w, xs) for xs in features] == truth
    if (tasks != set(product(range(1, 65), TASKS)) or len(rules) != 64
            or len({r for _, r in rules}) != 64 or len(groups) != 24):
        raise ValueError("Unexpected rule coverage")
    return totals


if __name__ == "__main__":
    print("All 256 inputs required per rule. Columns:", *TASKS)
    for name, result in replay().items():
        print(name, *result)
