import itertools
import json
from pathlib import Path
import random
import unittest

from rna_crossing_score import batch, crossing_pairs, parse_dbn, score_dbn, score_pairs


class Scores(unittest.TestCase):
    def test_status_without_partner(self):
        r = score_dbn("([..).].", "(.[.)..]")
        self.assertEqual(r["status"]["matches"], 1)
        self.assertEqual(r["partner"]["matches"], 0)
        self.assertEqual(r["all_pairs"]["f1"], 0.5)

    def test_two_correct_pairs_count_twice(self):
        r = score_dbn("A{..a.}.", "<[..>.].")
        self.assertEqual(r["partner"]["matches"], 2)
        self.assertEqual(r["partner"]["f1"], 1.)

    def test_empty(self):
        r = score_dbn("..", "..")
        self.assertEqual(r["all_pairs"]["f1"], 1.)
        for key in ("status", "partner"):
            for metric in ("recall", "precision", "f1"):
                self.assertIsNone(r[key][metric])

    def test_nested_retained(self):
        r = score_pairs([[4,0],[2,5]], [[0,4]], 6)
        self.assertEqual((r["retained"], r["status"]["matches"]), (1,0))
        self.assertEqual(r["partner"]["recall"], 0.)
        self.assertIsNone(r["partner"]["precision"])

    def test_flags(self):
        r = score_dbn("(())", "([)]")
        self.assertTrue(r["nested_flag"])
        self.assertIsNone(r["partner"]["recall"])
        self.assertEqual(r["status"]["precision"], 0.)

    def test_invalid(self):
        for s in ("", "([]", "(", ")", "A]", ".-"):
            with self.assertRaises(ValueError):
                parse_dbn(s)
        with self.assertRaises(ValueError):
            score_dbn("...", "..")
        for p in ([[0,3],[3,0]], [[-1,1]], [[1,1]], [[1,5]], [[0,2],[2,3]], [[True,2]], [[1]]):
            with self.assertRaises(ValueError):
                score_pairs([],p,5)

    def test_shared(self):
        self.assertEqual(score_pairs([], [[0,2],[2,3]], 4, allow_shared=True)["status"]["predicted"], 0)
        with self.assertRaises(ValueError):
            score_pairs([[0,2],[2,3]], [], 4, allow_shared=True)

    def test_reference_definition(self):
        rng = random.Random(42)
        all_pairs = list(itertools.combinations(range(12), 2))
        for _ in range(400):
            p = set(rng.sample(all_pairs, rng.randrange(24)))
            expected = {(i,j) for i,j in p if any(i<k<j<l or k<i<l<j for k,l in p)}
            self.assertEqual(crossing_pairs(p), expected)

    def test_aggregation(self):
        r = batch((Path(__file__).resolve().parents[1]/"examples/toy.jsonl").read_text().splitlines())
        self.assertEqual((r["rnas"],r["nested_flags"],r["partner_rnas"]), (3,1,1))
        self.assertEqual((r["mean_f1"],r["family_mean_f1"]), (.5,.375))
        self.assertAlmostEqual(r["all_pairs"]["f1"], 6/11)
        self.assertEqual(r["partner"]["recall"], .5)

    def test_batch(self):
        x = dict(id="x", prediction=".", reference=".")
        self.assertIsNone(batch([json.dumps(x)])["family_mean_f1"])
        for lines in ([], ["{"], [json.dumps(x)]*2, [json.dumps(dict(x,length=2))]):
            with self.assertRaises(ValueError):
                batch(lines)


if __name__ == "__main__":
    unittest.main()
