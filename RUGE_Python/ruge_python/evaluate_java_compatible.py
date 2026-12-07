from collections import defaultdict
from dataclasses import dataclass

import torch
from tqdm.auto import tqdm

from .data import load_triples
from .evaluate import build_parser
from .io import load_java_matrices
from .models import ComplEx, RUGEEmbeddingModel, RotatE


@dataclass(frozen=True)
class JavaRankingMetrics:
    filtered_mrr: float
    filtered_hits_at_10: float
    raw_mrr: float
    raw_hits_at_10: float


def _rank(candidate_scores: torch.Tensor, target_score: torch.Tensor) -> int:
    return 1 + int((candidate_scores > target_score).sum().item())


def java_filtered_ranking_metrics(
    model: RUGEEmbeddingModel,
    test_triples: torch.Tensor,
    known_triples: set[tuple[int, int, int]],
    *,
    progress_description: str | None = None,
) -> JavaRankingMetrics:
    if test_triples.numel() == 0:
        raise ValueError("Cannot evaluate an empty test set")

    known_heads: dict[tuple[int, int], set[int]] = defaultdict(set)
    known_tails: dict[tuple[int, int], set[int]] = defaultdict(set)
    for head, relation, tail in known_triples:
        known_heads[(relation, tail)].add(head)
        known_tails[(head, relation)].add(tail)

    entities = torch.arange(model.num_entities, device=model.device)
    filtered_reciprocal_rank_sum = 0.0
    raw_reciprocal_rank_sum = 0.0
    filtered_hits_at_10_sum = 0
    raw_hits_at_10_sum = 0
    rank_count = 0

    model.eval()
    with torch.no_grad():
        triples = test_triples.tolist()
        if progress_description is not None:
            triples = tqdm(
                triples,
                total=len(triples),
                desc=progress_description,
                unit="triple",
            )
        for head, relation, tail in triples:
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
            head_mask = torch.ones(
                model.num_entities, dtype=torch.bool, device=model.device
            )
            blocked_heads = known_heads.get((relation, tail), ())
            if blocked_heads:
                indices = torch.tensor(
                    tuple(blocked_heads), dtype=torch.long, device=model.device
                )
                head_mask[indices] = False
            raw_head_rank = _rank(head_scores, target_score)
            filtered_head_rank = _rank(head_scores[head_mask], target_score)

            tail_candidates = torch.stack(
                (
                    torch.full_like(entities, head),
                    torch.full_like(entities, relation),
                    entities,
                ),
                dim=1,
            )
            tail_scores = model.score(tail_candidates)
            tail_mask = torch.ones(
                model.num_entities, dtype=torch.bool, device=model.device
            )
            blocked_tails = known_tails.get((head, relation), ())
            if blocked_tails:
                indices = torch.tensor(
                    tuple(blocked_tails), dtype=torch.long, device=model.device
                )
                tail_mask[indices] = False
            raw_tail_rank = _rank(tail_scores, target_score)
            filtered_tail_rank = _rank(tail_scores[tail_mask], target_score)

            for raw_rank, filtered_rank in (
                (raw_head_rank, filtered_head_rank),
                (raw_tail_rank, filtered_tail_rank),
            ):
                raw_reciprocal_rank_sum += 1.0 / raw_rank
                filtered_reciprocal_rank_sum += 1.0 / filtered_rank
                raw_hits_at_10_sum += int(raw_rank <= 10)
                filtered_hits_at_10_sum += int(filtered_rank <= 10)
                rank_count += 1

    return JavaRankingMetrics(
        filtered_mrr=filtered_reciprocal_rank_sum / rank_count,
        filtered_hits_at_10=filtered_hits_at_10_sum / rank_count,
        raw_mrr=raw_reciprocal_rank_sum / rank_count,
        raw_hits_at_10=raw_hits_at_10_sum / rank_count,
    )


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    device = (
        torch.device("cuda")
        if args.device == "auto" and torch.cuda.is_available()
        else torch.device("cpu")
        if args.device == "auto"
        else torch.device(args.device)
    )
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but is not available")

    training = load_triples(args.train, args.n, args.m)
    validation = load_triples(args.valid, args.n, args.m)
    testing = load_triples(args.test, args.n, args.m)
    known = {
        tuple(row)
        for split in (training, validation, testing)
        for row in split.tolist()
    }

    if args.checkpoint is not None:
        checkpoint = torch.load(
            args.checkpoint, map_location=device, weights_only=False
        )
        dimension = checkpoint["dimension"]
        if args.model == "complex":
            model = ComplEx(
                args.n,
                args.m,
                dimension,
                device=device,
                dtype=torch.float64,
            )
        else:
            margin = checkpoint.get("margin") or args.gamma
            model = RotatE(
                args.n,
                args.m,
                dimension,
                margin=margin,
                device=device,
                dtype=torch.float64,
            )
        model.load_state_dict(checkpoint["model"])
    else:
        if args.model == "complex":
            model = ComplEx(
                args.n, args.m, args.k, device=device, dtype=torch.float64
            )
        else:
            model = RotatE(
                args.n,
                args.m,
                args.k,
                margin=args.gamma,
                device=device,
                dtype=torch.float64,
            )
        load_java_matrices(model, args.matrix_dir)

    metrics = java_filtered_ranking_metrics(
        model,
        testing,
        known,
        progress_description="Java-compatible test evaluation",
    )
    print(
        f"Filtered MRR: {metrics.filtered_mrr}\n"
        f"Filtered Hits@10: {metrics.filtered_hits_at_10}\n"
        f"Raw MRR: {metrics.raw_mrr}\n"
        f"Raw Hits@10: {metrics.raw_hits_at_10}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
