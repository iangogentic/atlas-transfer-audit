"""Recompute the new analyses from FP32 scores, tokens and binary margins."""
import csv
from collections import defaultdict
from fractions import Fraction
from itertools import product
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1] / "data"
FORMS = (0, 1, 4, 5, 6, 15, 16)


def rows(name):
    with (ROOT / (name + ".csv")).open(encoding="utf-8", newline="") as src:
        return list(csv.DictReader(src))


def check(x, y):
    if x != y:
        raise ValueError(f"Found {x!r}, expected {y!r}")


def twins():
    grid = {}
    queried = 0
    for r in rows("twins"):
        i, j = int(r["left"]), int(r["right"])
        a, b = float(r["minus"]), float(r["plus"])
        if (i - j) % 3:
            check(a, b)
            check(abs(float(r["query"]) - a) < 1e-4, True)
            queried += 1
        else:
            check(r["query"], "")
        check((a > 0) != (b > 0), i % 3 == j % 3 == 2)
        check(abs((b - a) - 32 * (i % 3 == j % 3 == 2)) < 1e-4, True)
        check((i, j) in grid, False)
        grid[i, j] = (33 - int(a > 0), 33 - int(b > 0))
    check(set(grid), set(product(range(24), repeat=2)))
    check(queried, 384)
    out, controls = {}, []
    for r in rows("twin_outputs"):
        check(r["score_minus"], r["score_plus"])
        if r["group"] in ("test", "fresh"):
            key = (int(r["left"]), int(r["right"]), int(r["form"]))
            check(key in out, False)
            out[key] = r
        else:
            controls.append(r)
    hold = [(i, j) for i, j in grid if (i - j) % 3 == 0]
    check(len(controls), 104)
    check(set(out), {(i, j, f) for i, j in hold for f in FORMS})
    totals = {}
    for name in ("direct", "score", "shifted"):
        keys = [name + "_" + sign for sign in ("minus", "plus")]
        def hit(i, j, f):
            return tuple(int(out[i, j, f][k]) for k in keys) == grid[i, j]
        values = []
        for forms in (FORMS[:5], FORMS[5:], FORMS):
            for differ in (True, False):
                values.append(sum(all(hit(i, j, f) for f in forms) for i, j in hold
                                  if (grid[i, j][0] != grid[i, j][1]) == differ))
        values.append(sum(r[k] != r["stock"] for k in keys for r in controls))
        totals[name] = values
    return totals


def wording():
    by_case = defaultdict(list)
    first = strict = loose = 0
    for r in rows("wording"):
        a, b = (tuple(int(r[k + i]) for i in ("1", "2")) for k in ("a", "b"))
        goal = (9454 if int(r["target"]) else 2753, 151645)
        strict += a == goal
        loose += b == goal
        first += b[0] in (9454, 2753)
        by_case[r["domain"], r["case"]].append((goal, b))
    check(len(by_case), 416)
    check(set(map(len, by_case.values())), {6})
    varies = sum(len(set(a for a, b in z)) == 2 for z in by_case.values())
    constant = sum(len(set(b for a, b in z)) == 1 for z in by_case.values())
    return strict, loose, first, varies, constant


def sentiment():
    # Binary, exhaustive predictions. Let d be disagreements and g the accuracy gain.
    # Then fixes + losses = d and fixes - losses = g.
    result = []
    for r in rows("sentiment"):
        n, a, b, match = [int(r[k]) for k in ("n", "source_correct", "edited_correct", "agree")]
        fixed, rem = divmod(n - match + b - a, 2)
        check(rem, 0)
        lost = n - match - fixed
        cells = [a - lost, n - a - fixed, fixed, lost]
        check(min(cells) >= 0, True)
        check(sum(cells), n)
        result.append(cells)
    return [sum(col) for col in zip(*result)]


def off_task():
    import json
    tokens = (ROOT.parent / "fixtures/tokens.jsonl").read_text().splitlines()
    groups = defaultdict(list)
    matches = dict(noun=0, edited=0, old=0, silent=0, stock=0)
    for r, line in zip(rows("paired"), tokens, strict=True):
        t = json.loads(line)
        for k in ("case", "domain"):
            check(t[k], int(r[k]))
        target = int(r["target"])
        for name in matches:
            tok = t[name][1]
            if tok in ([9454, 151645], [2753, 151645]):
                label = int(tok[0] == 9454)
                matches[name] += label == target
                if name == "edited":
                    groups[r["domain"], r["stem"]].append((target, label))
    expected = sum(Fraction(sum(a == b for a, _ in z for _, b in z), len(z))
                   for z in groups.values())
    return matches, sum(map(len, groups.values())), float(expected)


if __name__ == "__main__":
    print("Twins [different, same] for 5, 2 and 7 forms, then changes", twins())
    print("Wording [supported, informal, binary starts, divided targets, invariant replies]", wording())
    print("Reviews [both correct, both wrong, fixed, lost]", sentiment())
    print("Other requests [target matches, learned binary replies, shuffle expectation]", off_task())
