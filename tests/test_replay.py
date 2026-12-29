import unittest

from analysis import reproduce as replay


class ReplayTest(unittest.TestCase):
    def setUp(self):
        self.samples = replay.load()

    def test_published_results(self):
        result = replay.summarize(self.samples)
        replay.check(result)
        self.assertEqual(result["paired"]["edited"], [399, 308, 293])
        self.assertEqual(result["stem_wins_ties_losses"], [40, 9, 3])

    def test_joint_requires_the_same_case(self):
        rows = [{"target": 0, "edited": 0, "retained": 0},
                {"target": 1, "edited": -1, "retained": 1}]
        self.assertEqual(replay.tally(rows, "edited", "retained"), [1, 1, 0])

    def test_duplicate_and_missing_case(self):
        rows = self.samples["paired"]
        rows[1] = rows[0]
        with self.assertRaises(ValueError):
            replay.summarize(self.samples)

    def test_broken_query_mask(self):
        self.samples["fits"][0]["overlap_scores"] = 2
        with self.assertRaises(ValueError):
            replay.summarize(self.samples)

    def test_wrong_headline_fails(self):
        self.samples["fits"][0]["native"] = -1
        with self.assertRaises(ValueError):
            replay.check(replay.summarize(self.samples))


if __name__ == "__main__":
    unittest.main()
