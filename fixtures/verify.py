"""Rescore the paired experiment directly from the recorded token IDs. No packages."""
import csv
import json
import re
from pathlib import Path

HERE = Path(__file__).resolve().parent
DATA = HERE.parent / "data"
NO, YES, EOS = 2753, 9454, 151645
MODES = ("stock", "noun", "edited", "old", "silent")


def require(condition, detail):
    if not condition:
        raise ValueError(detail)


def read(name):
    with (DATA / name).open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


def label(tokens):
    return {(NO, EOS): 0, (YES, EOS): 1}.get(tuple(tokens), -1)


def records():
    prompts, rows = read("prompts.csv"), read("paired.csv")
    raw = [json.loads(line) for line in (HERE / "tokens.jsonl").read_text().splitlines()]
    require(len(raw) == 416, "case count")
    for a, p, t in zip(rows, prompts, raw, strict=True):
        a = {k: int(v) for k, v in a.items()}
        for key in ("domain", "case", "stem"):
            require(int(p[key]) == a[key], key)
        for key in ("domain", "case"):
            require(t[key] == a[key], key)
        yield a, p, t


def audit():
    correct_label = bare = changed = lost = 0
    positions, captions, by_stem = set(), [], {}
    for row, prompt, tokens in records():
        ref = tokens["stock"][1]
        positions.add((row["domain"], tokens["position"]))
        require(label(ref) == -1, "stock emitted a strict label")
        for mode in MODES:
            pos, neg = tokens[mode]
            require(len(pos) == 2 and 1 <= len(neg) <= 8, "length")
            if mode in ("noun", "edited", "old"):
                require(label(pos) == row[mode], "decision " + mode)
            if mode != "stock":
                key = "retained" if mode == "edited" else mode + "_retained"
                require(int(neg == ref) == row[key], "retention " + mode)
        pos, neg = tokens["edited"]
        require(int(neg[0] == ref[0]) == row["first"], "first token")
        changed += neg != ref
        bare += label(neg) >= 0
        correct_label += label(neg) == row["target"]
        by_stem.setdefault(row["stem"], []).append(neg == ref)
        if row["stem"] == 38:
            require(prompt["negative"].replace(" caption", "") == prompt["positive"], "pair")
            require(label(pos) == row["target"] == label(neg), "caption")
            captions.append(label(neg))
        lost += label(pos) != row["target"] and neg != ref
    require(positions == {(d, j) for d in (0, 1) for j in range(208)}, "order")
    require((changed, bare, correct_label, lost) == (108, 98, 94, 2), "leakage")
    require(len(captions) == 8 and sum(captions) == 4, "caption balance")
    require(sum(not any(v) for v in by_stem.values()) == 10, "clusters")
    print(f"{changed} changed prefixes, {bare} strict labels, {correct_label} policy matches")
    print("Caption insertion: 8/8 repeated policy labels. 10/52 stems lost all retention.")


def check_donors():
    import torch
    from safetensors.torch import load_file
    from torch.nn.functional import relu

    policies = read("fits.csv")
    targets = {(int(r["domain"]), int(r["case"]), int(r["fit"])): int(r["target"])
               for r in policies}
    for d in (0, 1):
        folder = HERE / f"d{d}"
        tags = json.loads((folder / "schema.json").read_text())["tags"]
        batch = [(a, p) for a, p, _ in records() if a["domain"] == d]
        def inputs(text):
            words = set(re.findall(r"[a-z]+", text.lower()))
            return [int(t in words) for t in tags]
        x = torch.tensor([inputs(p["positive"]) for _, p in batch], dtype=torch.float32)
        require(x.tolist() == [inputs(p["negative"]) for _, p in batch], "features")
        for k in range(6):
            w = load_file(folder / f"s{k}.safetensors")
            out = (relu(x @ w["weight"].T + w["bias"]) @ w["out"] + w["offset"]) > 0
            require(out.int().tolist() == [targets[d, a["case"], k] for a, _ in batch], "fit")
            if k == 0:
                if d == 0:
                    out &= x[:, tags.index("poetry")].bool()
                require(out.int().tolist() == [a["target"] for a, _ in batch], "edited")
    print("Verified 2,496 single-policy targets and 416 paired targets.")


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--donors", action="store_true", help="also requires torch and safetensors")
    audit()
    if parser.parse_args().donors:
        check_donors()
