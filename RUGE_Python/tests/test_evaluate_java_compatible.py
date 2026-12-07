import unittest

import torch

from ruge_python.evaluate_java_compatible import java_filtered_ranking_metrics
from ruge_python.models import RUGEEmbeddingModel


class ConstantScoreModel(RUGEEmbeddingModel):
    def __init__(self):
        super().__init__(
            6,
            1,
            1,
            device=torch.device("cpu"),
            dtype=torch.float64,
        )

    def score(self, triples: torch.Tensor) -> torch.Tensor:
        return torch.ones(triples.shape[0], dtype=self.dtype, device=self.device)

    def regularization(self, triples: torch.Tensor) -> torch.Tensor:
        return torch.zeros(
            triples.shape[0], dtype=self.dtype, device=self.device
        )

    def export_matrices(self) -> dict[str, torch.Tensor]:
        return {}


class JavaCompatibleEvaluationTests(unittest.TestCase):
    def test_uses_filtered_average_tie_rank(self):
        metrics = java_filtered_ranking_metrics(
            ConstantScoreModel(),
            torch.tensor([[0, 0, 1]], dtype=torch.long),
            {(0, 0, 1)},
        )

        self.assertAlmostEqual(metrics.mrr, 1 / 3.5)
        self.assertEqual(metrics.hits_at_10, 1.0)
        self.assertEqual(metrics.mean_rank, 3.5)


if __name__ == "__main__":
    unittest.main()
