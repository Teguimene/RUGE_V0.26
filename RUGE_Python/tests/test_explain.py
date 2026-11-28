import tempfile
import unittest
from pathlib import Path

from ruge_python.explain import _select_test_queries, find_grounding_evidence


class ExplanationTests(unittest.TestCase):
    def test_selects_all_unique_test_queries_when_requested(self):
        test_answers_by_query = {
            (2, 1): {4, 5},
            (0, 0): {3},
            (2, 0): {1},
        }

        selected = _select_test_queries(
            test_answers_by_query,
            all_test_queries=True,
            query_count=1,
            seed=123,
        )

        self.assertEqual(
            selected,
            [
                (0, 0, None, {3}),
                (2, 0, None, {1}),
                (2, 1, None, {4, 5}),
            ],
        )

    def test_matches_only_groundings_whose_premises_are_in_training(self):
        with tempfile.TemporaryDirectory() as directory:
            positive_path = Path(directory) / "positive.txt"
            negative_path = Path(directory) / "negative.txt"
            positive_path.write_text(
                "2\t(0\t0\t1)\t(0\t1\t1)\t0.8\n",
                encoding="utf-8",
            )
            negative_path.write_text(
                "2\tnegative\t(0\t0\t1)\t(1\t0\t0)\t0.9\n"
                "2\tnegative\t(1\t0\t1)\t(0\t1\t0)\t0.7\n",
                encoding="utf-8",
            )

            evidence = find_grounding_evidence(
                [positive_path, negative_path],
                target_triples={(0, 1, 1), (1, 0, 0), (0, 1, 0)},
                known_triples={(0, 0, 1)},
                num_entities=2,
                num_relations=2,
            )

        self.assertEqual(len(evidence[(0, 1, 1)]), 1)
        self.assertEqual(evidence[(0, 1, 1)][0].rule.polarity, "positive")
        self.assertEqual(len(evidence[(1, 0, 0)]), 1)
        self.assertEqual(evidence[(1, 0, 0)][0].rule.polarity, "negative")
        self.assertEqual(evidence[(0, 1, 0)], [])


if __name__ == "__main__":
    unittest.main()
