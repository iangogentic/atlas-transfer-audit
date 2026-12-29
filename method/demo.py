"""Check the direct projection on a tiny binary rule. No language model required."""

import argparse
import json
import tempfile
from itertools import product
from pathlib import Path

import torch
from safetensors.torch import save_file

from compiler_core import Donor, change, emit, forward
from install import load_scope


def example(folder):
    # XOR with non-unit hidden scales and a negative output intercept.
    state = dict(
        weight=torch.tensor([[2.0, 2.0], [0.5, 0.5]]),
        bias=torch.tensor([0.0, -0.5]),
        out=torch.tensor([0.5, -4.0]),
        offset=torch.tensor([-0.5]),
    )
    schema = dict(name="ticket", tags=["red", "blue"])
    path = folder / "rule.safetensors"
    save_file(state, str(path))
    (folder / "schema.json").write_text(json.dumps(schema) + "\n", encoding="utf-8")
    donor = Donor.read(path)
    rows = torch.tensor(list(product([0.0, 1.0], repeat=2)))
    truth = rows[:, 0] != rows[:, 1]
    edited = change(donor, schema["tags"], "Require red")
    for source, expected in [(donor, truth), (edited, truth & rows[:, 0].bool())]:
        margin = source(rows)
        torch.testing.assert_close(margin > 0, expected)
        factors = emit(source)
        for scale in (1.0, 0.125, 0.015625):
            actual = forward(factors, rows, scale)
            torch.testing.assert_close(actual, margin, atol=1.0e-5, rtol=1.0e-5)
            torch.testing.assert_close(actual > 0, expected)
    load_scope()
    print("PASS  All four inputs before and after the edit, three scales, scope integrity.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--write", type=Path, help="Save the original XOR donor and schema in a fresh directory"
    )
    args = parser.parse_args()
    if args.write:
        args.write.mkdir(parents=True, exist_ok=False)
        example(args.write)
    else:
        with tempfile.TemporaryDirectory() as tmp:
            example(Path(tmp))
