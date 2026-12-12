import unittest
from unittest.mock import patch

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
    def test_computes_mrr_and_hits_for_head_and_tail_ranks(self):
        metrics = filtered_ranking_metrics(
            SumScoreModel(),
            torch.tensor([[1, 0, 3]], dtype=torch.long),
            {(1, 0, 3)},
        )

        self.assertAlmostEqual(metrics.mrr, (1 / 5 + 1 / 3) / 2)
        self.assertEqual(metrics.hits_at_1, 0.0)
        self.assertEqual(metrics.hits_at_3, 0.5)
        self.assertEqual(metrics.hits_at_5, 1.0)
        self.assertEqual(metrics.hits_at_10, 1.0)
        self.assertEqual(metrics.mean_rank, 4.0)
        self.assertEqual(metrics.ranked_queries, 2)

    def test_validation_progress_uses_a_separate_nonpersistent_line(self):
        validation = torch.tensor([[1, 0, 3]], dtype=torch.long)
        with patch(
            "ruge_python.metrics.tqdm",
            side_effect=lambda iterable, **kwargs: iterable,
        ) as progress:
            filtered_ranking_metrics(
                SumScoreModel(),
                validation,
                {(1, 0, 3)},
                progress_description="Validation",
                progress_position=1,
            )

        self.assertEqual(progress.call_args.kwargs["position"], 1)
        self.assertFalse(progress.call_args.kwargs["leave"])
        self.assertTrue(progress.call_args.kwargs["dynamic_ncols"])


if __name__ == "__main__":
    unittest.main()
