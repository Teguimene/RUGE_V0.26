from collections import defaultdict
from dataclasses import dataclass

import torch
from tqdm.auto import tqdm

from .models import RUGEEmbeddingModel


@dataclass(frozen=True)
class RankingMetrics:
    mrr: float
    hits_at_1: float
    hits_at_3: float
    hits_at_5: float
    hits_at_10: float
    mean_rank: float
    ranked_queries: int


def _candidate_entities(
    entities: torch.Tensor,
    candidate_ids: set[int] | None,
    role: str,
) -> tuple[torch.Tensor, dict[int, int] | None]:
    if candidate_ids is None:
        return entities, None
    if not candidate_ids:
        raise ValueError(f"{role} candidate set cannot be empty")
    if any(not 0 <= entity_id < entities.numel() for entity_id in candidate_ids):
        raise ValueError(f"{role} candidate ID out of range")

    ordered_ids = sorted(candidate_ids)
    candidate_entities = torch.tensor(
        ordered_ids, dtype=torch.long, device=entities.device
    )
    candidate_positions = {
        entity_id: position for position, entity_id in enumerate(ordered_ids)
    }
    return candidate_entities, candidate_positions


def filtered_ranking_metrics(
    model: RUGEEmbeddingModel,
    validation: torch.Tensor,
    known_triples: set[tuple[int, int, int]],
    maximum_triples: int | None = None,
    *,
    progress_description: str | None = None,
    subject_candidate_ids: set[int] | None = None,
    object_candidate_ids: set[int] | None = None,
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
    entities = torch.arange(model.num_entities, device=model.device)
    subject_entities, subject_positions = _candidate_entities(
        entities, subject_candidate_ids, "Subject"
    )
    object_entities, object_positions = _candidate_entities(
        entities, object_candidate_ids, "Object"
    )

    model.eval()
    with torch.no_grad():
        validation_triples = validation.tolist()
        if progress_description is not None:
            validation_triples = tqdm(
                validation_triples,
                total=len(validation_triples),
                desc=progress_description,
                unit="triple",
            )
        for head, relation, tail in validation_triples:
            target = torch.tensor(
                [[head, relation, tail]], dtype=torch.long, device=model.device
            )
            target_score = model.score(target)[0]

            if subject_candidate_ids is None or head in subject_candidate_ids:
                head_candidates = torch.stack(
                    (
                        subject_entities,
                        torch.full_like(subject_entities, relation),
                        torch.full_like(subject_entities, tail),
                    ),
                    dim=1,
                )
                head_scores = model.score(head_candidates)
                blocked_heads = known_heads.get((relation, tail), ())
                if blocked_heads:
                    indices = (
                        tuple(
                            subject_positions[entity_id]
                            for entity_id in blocked_heads
                            if entity_id in subject_positions
                        )
                        if subject_positions is not None
                        else tuple(blocked_heads)
                    )
                    if indices:
                        blocked_indices = torch.tensor(
                            indices, dtype=torch.long, device=model.device
                        )
                        head_scores[blocked_indices] = -torch.inf
                head_rank = 1 + int((head_scores > target_score).sum().item())
                reciprocal_rank_sum += 1.0 / head_rank
                hits_at_1_sum += int(head_rank <= 1)
                hits_at_3_sum += int(head_rank <= 3)
                hits_at_5_sum += int(head_rank <= 5)
                hits_at_10_sum += int(head_rank <= 10)
                rank_sum += head_rank
                rank_count += 1

            if object_candidate_ids is None or tail in object_candidate_ids:
                tail_candidates = torch.stack(
                    (
                        torch.full_like(object_entities, head),
                        torch.full_like(object_entities, relation),
                        object_entities,
                    ),
                    dim=1,
                )
                tail_scores = model.score(tail_candidates)
                blocked_tails = known_tails.get((head, relation), ())
                if blocked_tails:
                    indices = (
                        tuple(
                            object_positions[entity_id]
                            for entity_id in blocked_tails
                            if entity_id in object_positions
                        )
                        if object_positions is not None
                        else tuple(blocked_tails)
                    )
                    if indices:
                        blocked_indices = torch.tensor(
                            indices, dtype=torch.long, device=model.device
                        )
                        tail_scores[blocked_indices] = -torch.inf
                tail_rank = 1 + int((tail_scores > target_score).sum().item())
                reciprocal_rank_sum += 1.0 / tail_rank
                hits_at_1_sum += int(tail_rank <= 1)
                hits_at_3_sum += int(tail_rank <= 3)
                hits_at_5_sum += int(tail_rank <= 5)
                hits_at_10_sum += int(tail_rank <= 10)
                rank_sum += tail_rank
                rank_count += 1

    if rank_count == 0:
        raise ValueError("No validation targets belong to the supplied candidate sets")

    return RankingMetrics(
        mrr=reciprocal_rank_sum / rank_count,
        hits_at_1=hits_at_1_sum / rank_count,
        hits_at_3=hits_at_3_sum / rank_count,
        hits_at_5=hits_at_5_sum / rank_count,
        hits_at_10=hits_at_10_sum / rank_count,
        mean_rank=rank_sum / rank_count,
        ranked_queries=rank_count,
    )
