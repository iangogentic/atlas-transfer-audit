import csv
import unittest
from pathlib import Path

from fixtures import verify


class TokenAudit(unittest.TestCase):
    def test_recorded_tokens(self):
        verify.audit()

    def test_extra_text_is_not_a_label(self):
        self.assertEqual(verify.label([verify.YES, 11]), -1)
        self.assertEqual(verify.label([verify.NO]), -1)
        self.assertEqual(verify.label([verify.YES, verify.EOS]), 1)

    def test_raw_scores(self):
        path = Path(__file__).resolve().parents[1] / "data" / "raw_students.csv"
        with path.open(newline="", encoding="utf-8") as src:
            data = [r for r in csv.DictReader(src) if r["signal"] == "scores"]
        best = [max(int(r["matches"]) for r in data
                    if r["domain"] == d and r["queries"] == "128") for d in ("0", "1")]
        self.assertEqual(sum(best), 1961)
        mlp = [int(r["matches"]) for r in data
               if r["predictor"] == "mlp" and r["queries"] == "2048"]
        self.assertEqual(sum(mlp), 2494)
