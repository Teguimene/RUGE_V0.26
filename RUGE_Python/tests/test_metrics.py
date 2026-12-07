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

    def test_role_candidates_restrict_ranking_and_filter_known_answers(self):
        metrics = filtered_ranking_metrics(
            SumScoreModel(),
            torch.tensor([[1, 0, 3]], dtype=torch.long),
            {(1, 0, 3), (4, 0, 3), (1, 0, 5)},
            subject_candidate_ids={1, 4, 5},
            object_candidate_ids={3, 4, 5},
        )

        self.assertEqual(metrics.ranked_queries, 2)
        self.assertEqual(metrics.mean_rank, 2.0)
        self.assertEqual(metrics.mrr, 0.5)

    def test_role_filter_skips_directions_with_targets_outside_their_group(self):
        metrics = filtered_ranking_metrics(
            SumScoreModel(),
            torch.tensor([[1, 0, 3]], dtype=torch.long),
            {(1, 0, 3)},
            subject_candidate_ids={2},
            object_candidate_ids={3},
        )

        self.assertEqual(metrics.ranked_queries, 1)
        self.assertEqual(metrics.mrr, 1.0)


if __name__ == "__main__":
    unittest.main()
