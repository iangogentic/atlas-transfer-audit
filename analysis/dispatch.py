"""Inspect the two source rules. Python only. No Qwen checkpoint required."""
import argparse
import csv
from pathlib import Path

PRODUCTS = ("copper maple river lemon quartz tiger cedar silver violet spring cloud robin "
            "olive coral cotton peach pepper granite jasmine apple moss jade oak sand").split()
CITIES = ("Paris Berlin Tokyo Dublin Madrid Boston London Miami Rome Oslo Denver Lisbon Cairo "
          "Athens Vienna Lima Sydney Zurich Dallas Austin Seattle Toronto Prague Delhi").split()
# Indices with a negative first channel before ReLU. Derived from seed 78125.
LEFT_OFF = {5, 6, 11, 12, 14, 16, 23}
RIGHT_OFF = {0, 2, 5, 7, 17, 19, 21}


def factors(item, disabled):
    return (int(item not in disabled), int(item % 3 == 2), 1)


def margin(i, j, sign):
    left, right = factors(i, LEFT_OFF), factors(j, RIGHT_OFF)
    return sum(a * b * w for a, b, w in zip(left, right, (7, 16 * sign, -3.5)))


def verify():
    path = Path(__file__).resolve().parents[1] / "data" / "twins.csv"
    with path.open(encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle))
    if len(rows) != 576:
        raise ValueError("Expected 576 pairs")
    for r in rows:
        i, j = int(r["left"]), int(r["right"])
        for s, name in ((-1, "minus"), (1, "plus")):
            # Exact arithmetic on the ideal binary channels, allowing FP32 drift.
            if not abs(margin(i, j, s) - float(r[name])) < 1e-4:
                raise ValueError((i, j, s))
    return len(rows) * 2


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("product", choices=PRODUCTS, nargs="?", default="cotton")
    parser.add_argument("city", choices=CITIES, nargs="?", default="Boston")
    args = parser.parse_args()
    print(f"Verified {verify()} source margins within 0.0001.")
    i, j = PRODUCTS.index(args.product), CITIES.index(args.city)
    print(args.product, "to", args.city, "/",
          "available to teacher" if (i-j) % 3 else "held out")
    for s in (-1, 1):
        score = margin(i, j, s)
        print(f"Rule {s:+}    {score:5.1f}    {'A' if score > 0 else 'B'}")
