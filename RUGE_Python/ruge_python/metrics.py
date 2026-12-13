from collections import defaultdict
from dataclasses import dataclass
import numpy as np

import torch
from tqdm import tqdm

from .models import RUGEEmbeddingModel


@dataclass(frozen=True)
class RankingMetrics:
    mrr: float
    hits_at_1: float
    hits_at_3: float
    hits_at_5: float
    hits_at_10: float
    mean_rank: float
    median_rank: float
    ranked_queries: int


def filtered_ranking_metrics(
    model: RUGEEmbeddingModel,
    validation: torch.Tensor,
    known_triples: set[tuple[int, int, int]],
    maximum_triples: int | None = None,
    *,
    progress_description: str | None = None,
    progress_position: int = 0,
) -> RankingMetrics:
    if maximum_triples is not None:
        validation = validation[:maximum_triples]
    if validation.numel() == 0:
        raise ValueError("Cannot evaluate an empty validation set")

    known_heads: dict[tuple[int, int], set[int]] = defaultdict(set)
    known_tails: dict[tuple[int, int], set[int]] = defaultdict(set)
    for head, relation, tail in known_triples:
        known_heads[(relation, tail)].add(head)
        known_tails[(head, relation)].add(tail)

    reciprocal_rank_sum = 0.0
    hits_at_1_sum = 0
    hits_at_3_sum = 0
    hits_at_5_sum = 0
    hits_at_10_sum = 0
    rank_sum = 0
    rank_count = 0
    all_ranks: list[int] = []
    entities = torch.arange(model.num_entities, device=model.device)

    model.eval()
    with torch.no_grad():
        validation_triples = validation.tolist()
        if progress_description is not None:
            validation_triples = tqdm(
                validation_triples,
                total=len(validation_triples),
                desc=progress_description,
                unit="triple",
                position=progress_position,
                leave=False,
                ncols=100,         
                mininterval=1.0,    
                bar_format="{desc}: {percentage:3.0f}%|{bar:20}| {n_fmt}/{total_fmt} [{elapsed}<{remaining}]",
            )
        for head, relation, tail in validation_triples:
            target = torch.tensor(
                [[head, relation, tail]], dtype=torch.long, device=model.device
            )
            target_score = model.score(target)[0]

            head_candidates = torch.stack(
                (
                    entities,
                    torch.full_like(entities, relation),
                    torch.full_like(entities, tail),
                ),
                dim=1,
            )
            head_scores = model.score(head_candidates)
            blocked_heads = known_heads.get((relation, tail), ())
            if blocked_heads:
                indices = torch.tensor(
                    tuple(blocked_heads), dtype=torch.long, device=model.device
                )
                head_scores[indices] = -torch.inf
            head_rank = 1 + int((head_scores > target_score).sum().item())

            tail_candidates = torch.stack(
                (
                    torch.full_like(entities, head),
                    torch.full_like(entities, relation),
                    entities,
                ),
                dim=1,
            )
            tail_scores = model.score(tail_candidates)
            blocked_tails = known_tails.get((head, relation), ())
            if blocked_tails:
                indices = torch.tensor(
                    tuple(blocked_tails), dtype=torch.long, device=model.device
                )
                tail_scores[indices] = -torch.inf
            tail_rank = 1 + int((tail_scores > target_score).sum().item())

            for rank in (head_rank, tail_rank):
                reciprocal_rank_sum += 1.0 / rank
                hits_at_1_sum += int(rank <= 1)
                hits_at_3_sum += int(rank <= 3)
                hits_at_5_sum += int(rank <= 5)
                hits_at_10_sum += int(rank <= 10)
                rank_sum += rank
                rank_count += 1
                all_ranks.append(rank)
    ranks = np.asarray(all_ranks)
    return RankingMetrics(
        mrr=reciprocal_rank_sum / rank_count,
        hits_at_1=hits_at_1_sum / rank_count,
        hits_at_3=hits_at_3_sum / rank_count,
        hits_at_5=hits_at_5_sum / rank_count,
        hits_at_10=hits_at_10_sum / rank_count,
        mean_rank=rank_sum / rank_count,
        median_rank=float(np.median(ranks)),
        ranked_queries=rank_count,
    )
