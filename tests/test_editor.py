import unittest
from analysis.editor import evaluate, replay, reorder


class LearnedEditor(unittest.TestCase):
    def test_dev(self):
        self.assertEqual(replay(), {
            "v7_hints": [64, 64, 64], "v9_hints": [64, 59, 64],
            "v9_plain": [60, 52, 63], "analytical": [64, 64, 64]})

    def test_wrong_sign_flips_decision(self):
        self.assertTrue(evaluate((-1, 1, 1), (-1, 1, -1)))
        self.assertFalse(evaluate((1, 1, 1), (-1, 1, -1)))

    def test_bad_layout(self):
        with self.assertRaisesRegex(ValueError, "signed permutation"):
            reorder((1,) * 8, (1,) * 8)
