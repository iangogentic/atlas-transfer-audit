import unittest
from analysis.boundary import twins, wording, sentiment, off_task


class BoundaryTests(unittest.TestCase):
    def test_source_margins(self):
        from analysis.dispatch import verify, margin
        self.assertEqual(verify(), 1152)
        self.assertEqual((margin(14, 5, -1), margin(14, 5, 1)), (-19.5, 12.5))

    def test_twins(self):
        self.assertEqual(twins(), dict(direct=[64, 128, 62, 128, 62, 128, 2],
                                       score=[0, 124, 0, 122, 0, 122, 4],
                                       shifted=[0, 88, 21, 87, 0, 78, 1]))

    def test_phrasing(self):
        self.assertEqual(wording(), (2496, 0, 828, 208, 416))

    def test_binary_counts(self):
        self.assertEqual(sentiment(), [2147, 722, 84, 47])

    def test_policy_labels(self):
        self.assertEqual(off_task(), (dict(noun=415, edited=94, old=202, silent=0, stock=0),
                                      98, 69.5))
