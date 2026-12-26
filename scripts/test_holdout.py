import unittest

from check_holdout import check


class HoldoutCheck(unittest.TestCase):
    development = [str(i) for i in range(1, 31)]

    def test_disjoint(self):
        for n in (10, 20):
            self.assertEqual(check(self.development, [str(i + 31) for i in range(n)], n), n)

    def test_reject_overlap_or_duplicates_even_with_padding(self):
        for sample in ([" 0030 "], ["0042", "42"]):
            with self.subTest(sample=sample), self.assertRaises(ValueError):
                check(self.development, sample, len(sample))

    def test_reject_malformed_or_incomplete(self):
        for sample in ([], [""], ["31,32"], ["3.1"], ["-31"], ["31", "32"]):
            with self.subTest(sample=sample), self.assertRaises(ValueError):
                check(self.development, sample, 1)

    def test_bad_reference(self):
        with self.assertRaises(ValueError):
            check(self.development[:-1], ["31"], 1)
