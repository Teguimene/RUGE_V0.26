import unittest

import torch

from ruge_python.metrics import filtered_ranking_metrics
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


class RankingMetricsTests(unittest.TestCase):
    def test_computes_hits_at_1_3_and_5_for_head_and_tail_ranks(self):
        metrics = filtered_ranking_metrics(
            SumScoreModel(),
            torch.tensor([[1, 0, 3]], dtype=torch.long),
            {(1, 0, 3)},
        )

        self.assertEqual(metrics.hits_at_1, 0.0)
        self.assertEqual(metrics.hits_at_3, 0.5)
        self.assertEqual(metrics.hits_at_5, 1.0)
        self.assertEqual(metrics.hits_at_10, 1.0)


if __name__ == "__main__":
    unittest.main()
