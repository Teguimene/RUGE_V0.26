import argparse
from dataclasses import dataclass
from pathlib import Path

import torch

from .data import GroundRule, iter_groundings, load_triples, read_id_map
from .models import RUGEEmbeddingModel
from .predict import load_checkpoint, rank_candidate, rank_candidates, score_candidates


@dataclass(frozen=True)
class GroundingEvidence:
    source: str
    rule: GroundRule


def find_grounding_evidence(
    grounding_paths: list[Path],
    target_triples: set[tuple[int, int, int]],
    known_triples: set[tuple[int, int, int]],
    num_entities: int,
    num_relations: int,
) -> dict[tuple[int, int, int], list[GroundingEvidence]]:
    evidence: dict[tuple[int, int, int], list[GroundingEvidence]] = {
        target: [] for target in target_triples
    }
    for path in grounding_paths:
        for rule in iter_groundings(path, num_entities, num_relations):
            if rule.target not in target_triples:
                continue
            premises = tuple(
                triple
                for index, triple in enumerate(rule.triples)
                if index != rule.unseen - 1
            )
            if all(premise in known_triples for premise in premises):
                evidence[rule.target].append(
                    GroundingEvidence(source=path.name, rule=rule)
                )
    return evidence


def _format_triple(
    triple: tuple[int, int, int],
    entities: dict[int, str],
    relations: dict[int, str],
) -> str:
    head, relation, tail = triple
    return f"{entities[head]} {relations[relation]} {entities[tail]}"


def _validate_models(
    simple: RUGEEmbeddingModel, ruled: RUGEEmbeddingModel
) -> None:
    if type(simple) is not type(ruled):
        raise ValueError("Both checkpoints must use the same model type")
    if (
        simple.num_entities != ruled.num_entities
        or simple.num_relations != ruled.num_relations
        or simple.dimension != ruled.dimension
        or simple.dtype != ruled.dtype
    ):
        raise ValueError("Both checkpoints must use identical dimensions and precision")
    if getattr(simple, "margin", None) != getattr(ruled, "margin", None):
        raise ValueError("Both checkpoints must use the same RotatE gamma")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Compare model predictions and their grounded rule evidence"
    )
    parser.add_argument("--simple-checkpoint", type=Path, required=True)
    parser.add_argument("--rule-checkpoint", type=Path, required=True)
    parser.add_argument("--entity-map", type=Path, required=True)
    parser.add_argument("--relation-map", type=Path, required=True)
    parser.add_argument("--train", type=Path, required=True)
    parser.add_argument("--positive-groundings", type=Path, required=True)
    parser.add_argument("--negative-groundings", type=Path)
    parser.add_argument("--subject", required=True)
    parser.add_argument("--relation", required=True)
    parser.add_argument("--candidate", help="Also explain this candidate if not in top-K")
    parser.add_argument("--top-k", type=int, default=10)
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if args.top_k <= 0:
        raise ValueError("--top-k must be positive")

    device = (
        torch.device("cuda")
        if args.device == "auto" and torch.cuda.is_available()
        else torch.device("cpu")
        if args.device == "auto"
        else torch.device(args.device)
    )
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but is not available")

    simple = load_checkpoint(args.simple_checkpoint, device)
    ruled = load_checkpoint(args.rule_checkpoint, device)
    _validate_models(simple, ruled)

    entity_ids = read_id_map(args.entity_map)
    entities = {index: name for name, index in entity_ids.items()}
    relation_ids = read_id_map(args.relation_map)
    relations = {index: name for name, index in relation_ids.items()}
    if len(entities) != simple.num_entities:
        raise ValueError("Entity map size does not match the checkpoints")
    if len(relations) != simple.num_relations:
        raise ValueError("Relation map size does not match the checkpoints")
    if args.subject not in entity_ids:
        raise ValueError(f"Unknown subject: {args.subject}")
    if args.relation not in relation_ids:
        raise ValueError(f"Unknown relation: {args.relation}")
    if args.candidate is not None and args.candidate not in entity_ids:
        raise ValueError(f"Unknown candidate: {args.candidate}")

    training = load_triples(
        args.train,
        num_entities=simple.num_entities,
        num_relations=simple.num_relations,
    )
    known_triples = {tuple(row) for row in training.tolist()}
    subject_id = entity_ids[args.subject]
    relation_id = relation_ids[args.relation]
    blocked_ids = {
        tail
        for head, relation, tail in known_triples
        if head == subject_id and relation == relation_id
    }

    simple_scores = score_candidates(
        simple, relation_id, subject_id, predict_subject=False
    )
    ruled_scores = score_candidates(
        ruled, relation_id, subject_id, predict_subject=False
    )
    simple_top = rank_candidates(simple_scores, blocked_ids, args.top_k)
    ruled_top = rank_candidates(ruled_scores, blocked_ids, args.top_k)

    candidate_ids = {
        entity_id for entity_id, _ in simple_top + ruled_top
    }
    if args.candidate is not None:
        candidate_ids.add(entity_ids[args.candidate])
    target_triples = {
        (subject_id, relation_id, candidate_id) for candidate_id in candidate_ids
    }
    comparisons = {
        candidate_id: (
            rank_candidate(simple_scores, candidate_id, blocked_ids),
            rank_candidate(ruled_scores, candidate_id, blocked_ids),
        )
        for candidate_id in candidate_ids
    }

    grounding_paths = [args.positive_groundings]
    if args.negative_groundings is not None:
        grounding_paths.append(args.negative_groundings)
    evidence = find_grounding_evidence(
        grounding_paths,
        target_triples,
        known_triples,
        simple.num_entities,
        simple.num_relations,
    )

    print(
        f"Query: {args.subject} {args.relation} ? "
        f"(top-K union; train facts filtered)"
    )
    for candidate_id in sorted(
        candidate_ids,
        key=lambda entity_id: min(
            comparisons[entity_id][0][0],
            comparisons[entity_id][1][0],
        ),
    ):
        target = (subject_id, relation_id, candidate_id)
        (simple_rank, simple_score), (ruled_rank, ruled_score) = comparisons[
            candidate_id
        ]
        print(
            f"\n{_format_triple(target, entities, relations)}\n"
            f"  Simple: rank={simple_rank}, score={simple_score:.8f}\n"
            f"  With rules: rank={ruled_rank}, score={ruled_score:.8f}"
        )

        matches = evidence[target]
        if not matches:
            print("  Rule evidence: no matching grounding with premises in train.")
            continue
        for match in matches:
            rule = match.rule
            premises = [
                triple
                for index, triple in enumerate(rule.triples)
                if index != rule.unseen - 1
            ]
            polarity = "supports" if rule.polarity == "positive" else "penalizes"
            print(
                f"  Rule evidence: {match.source}, {rule.polarity}, "
                f"confidence={rule.confidence:.6f}; {polarity} candidate"
            )
            for premise in premises:
                print(f"    IF {_format_triple(premise, entities, relations)}")
            conclusion = (
                f"THEN {_format_triple(target, entities, relations)}"
                if rule.polarity == "positive"
                else f"THEN NOT {_format_triple(target, entities, relations)}"
            )
            print(f"    {conclusion}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
