import unittest

import torch

from ruge_python.evaluate_java_compatible import java_filtered_ranking_metrics
from ruge_python.models import RUGEEmbeddingModel


class SumScoreModel(RUGEEmbeddingModel):
    def __init__(self):
        super().__init__(
            6,
            1,
            1,
            device=torch.device("cpu"),
            dtype=torch.float64,
        )

    def score(self, triples: torch.Tensor) -> torch.Tensor:
        return triples[:, 0].to(self.dtype) + triples[:, 2].to(self.dtype)

    def regularization(self, triples: torch.Tensor) -> torch.Tensor:
        return torch.zeros(
            triples.shape[0], dtype=self.dtype, device=self.device
        )

    def export_matrices(self) -> dict[str, torch.Tensor]:
        return {}


class JavaCompatibleEvaluationTests(unittest.TestCase):
    def test_matches_ruge_rotate_raw_and_filtered_ranks(self):
        metrics = java_filtered_ranking_metrics(
            SumScoreModel(),
            torch.tensor([[1, 0, 3]], dtype=torch.long),
            {(1, 0, 3), (5, 0, 3), (1, 0, 5)},
        )

        self.assertAlmostEqual(metrics.filtered_mrr, (1 / 4 + 1 / 2) / 2)
        self.assertEqual(metrics.filtered_hits_at_10, 1.0)
        self.assertAlmostEqual(metrics.raw_mrr, (1 / 5 + 1 / 3) / 2)
        self.assertEqual(metrics.raw_hits_at_10, 1.0)


if __name__ == "__main__":
    unittest.main()
