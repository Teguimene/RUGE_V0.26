import argparse
import random
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path

import torch
from tqdm.auto import tqdm

from .data import GroundRule, iter_groundings, load_triples, read_id_map
from .models import RUGEEmbeddingModel
from .predict import load_checkpoint, rank_candidate, rank_candidates, score_candidates


@dataclass(frozen=True)
class GroundingEvidence:
    source: str
    rule: GroundRule


@dataclass
class QueryReport:
    subject_id: int
    relation_id: int
    simple_top: list[tuple[int, float]]
    ruled_top: list[tuple[int, float]]
    test_answers: set[int]
    comparisons: dict[
        int, tuple[tuple[int, float], tuple[int, float]]
    ]


def _select_test_queries(
    test_answers_by_query: dict[tuple[int, int], set[int]],
    all_test_queries: bool,
    query_count: int,
    seed: int,
) -> list[tuple[int, int, None, set[int]]]:
    all_query_pairs = sorted(test_answers_by_query)
    selected_query_pairs = (
        all_query_pairs
        if all_test_queries
        else random.Random(seed).sample(
            all_query_pairs, min(query_count, len(all_query_pairs))
        )
    )
    return [
        (head, relation, None, test_answers_by_query[(head, relation)])
        for head, relation in selected_query_pairs
    ]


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


def _analyze_query(
    simple: RUGEEmbeddingModel,
    ruled: RUGEEmbeddingModel,
    subject_id: int,
    relation_id: int,
    blocked_ids: set[int],
    top_k: int,
    candidate_id: int | None = None,
    test_answers: set[int] | None = None,
) -> QueryReport:
    simple_scores = score_candidates(
        simple,
        relation_id,
        subject_id,
        predict_subject=False,
        progress_description=None,
    )
    ruled_scores = score_candidates(
        ruled,
        relation_id,
        subject_id,
        predict_subject=False,
        progress_description=None,
    )
    simple_top = rank_candidates(simple_scores, blocked_ids, top_k)
    ruled_top = rank_candidates(ruled_scores, blocked_ids, top_k)
    candidate_ids = {entity_id for entity_id, _ in simple_top + ruled_top}
    filtered_test_answers = (test_answers or set()) - blocked_ids
    candidate_ids.update(filtered_test_answers)
    if candidate_id is not None:
        candidate_ids.add(candidate_id)

    comparisons = {
        entity_id: (
            rank_candidate(simple_scores, entity_id, blocked_ids),
            rank_candidate(ruled_scores, entity_id, blocked_ids),
        )
        for entity_id in candidate_ids
    }
    return QueryReport(
        subject_id=subject_id,
        relation_id=relation_id,
        simple_top=simple_top,
        ruled_top=ruled_top,
        test_answers=filtered_test_answers,
        comparisons=comparisons,
    )


def _print_report(
    report: QueryReport,
    evidence: dict[tuple[int, int, int], list[GroundingEvidence]],
    entities: dict[int, str],
    relations: dict[int, str],
) -> None:
    print(
        f"\nQuery: {entities[report.subject_id]} "
        f"{relations[report.relation_id]} ? "
        "(top-K union, held-out answers and requested candidate; train facts filtered)"
    )
    for candidate_id in sorted(
        report.comparisons,
        key=lambda entity_id: min(
            report.comparisons[entity_id][0][0],
            report.comparisons[entity_id][1][0],
        ),
    ):
        target = (report.subject_id, report.relation_id, candidate_id)
        test_marker = (
            " [held-out test answer]"
            if candidate_id in report.test_answers
            else ""
        )
        (simple_rank, simple_score), (ruled_rank, ruled_score) = (
            report.comparisons[candidate_id]
        )
        print(
            f"\n{_format_triple(target, entities, relations)}{test_marker}\n"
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


def _print_coverage(
    reports: list[QueryReport],
    evidence: dict[tuple[int, int, int], list[GroundingEvidence]],
    top_k: int,
    relations: dict[int, str],
) -> None:
    for label, top_field in (
        ("Simple", "simple_top"),
        ("With rules", "ruled_top"),
    ):
        targets = [
            (report.subject_id, report.relation_id, entity_id)
            for report in reports
            for entity_id, _ in getattr(report, top_field)
        ]
        explained = sum(bool(evidence[target]) for target in targets)
        positive = sum(
            any(item.rule.polarity == "positive" for item in evidence[target])
            for target in targets
        )
        negative = sum(
            any(item.rule.polarity == "negative" for item in evidence[target])
            for target in targets
        )
        total = len(targets)
        coverage = explained / total if total else 0.0
        print(
            f"{label} top-K explanation coverage: {explained}/{total} "
            f"({coverage:.1%}); positive={positive}, negative={negative}"
        )

    answers = [
        (report, entity_id)
        for report in reports
        for entity_id in report.test_answers
    ]
    grounded_answers = sum(
        any(
            item.rule.polarity == "positive"
            for item in evidence[(report.subject_id, report.relation_id, entity_id)]
        )
        for report, entity_id in answers
    )
    contradictory_answers = sum(
        any(
            item.rule.polarity == "negative"
            for item in evidence[(report.subject_id, report.relation_id, entity_id)]
        )
        for report, entity_id in answers
    )
    print(
        f"Held-out test answers with positive grounding: "
        f"{grounded_answers}/{len(answers)}; "
        f"with negative grounding: {contradictory_answers}/{len(answers)}"
    )
    for label, model_index in (("Simple", 0), ("With rules", 1)):
        hit_queries = sum(
            any(
                report.comparisons[entity_id][model_index][0] <= top_k
                for entity_id in report.test_answers
            )
            for report in reports
        )
        supported_hit_queries = sum(
            any(
                report.comparisons[entity_id][model_index][0] <= top_k
                and any(
                    item.rule.polarity == "positive"
                    for item in evidence[
                        (report.subject_id, report.relation_id, entity_id)
                    ]
                )
                for entity_id in report.test_answers
            )
            for report in reports
        )
        print(
            f"{label} train-filtered test-query Hits@{top_k}: "
            f"{hit_queries}/{len(reports)}; "
            f"hits with positive grounding: "
            f"{supported_hit_queries}/{len(reports)}"
        )

    print("Per-relation summary:")
    relation_ids = sorted({report.relation_id for report in reports})
    for relation_id in relation_ids:
        relation_reports = [
            report for report in reports if report.relation_id == relation_id
        ]
        test_answers = [
            (report, entity_id)
            for report in relation_reports
            for entity_id in report.test_answers
        ]
        grounded_test_answers = sum(
            any(
                item.rule.polarity == "positive"
                for item in evidence[
                    (report.subject_id, report.relation_id, entity_id)
                ]
            )
            for report, entity_id in test_answers
        )
        hit_counts = []
        for model_index in (0, 1):
            hit_counts.append(
                sum(
                    any(
                        report.comparisons[entity_id][model_index][0] <= top_k
                        for entity_id in report.test_answers
                    )
                    for report in relation_reports
                )
            )
        print(
            f"  {relations[relation_id]}: queries={len(relation_reports)}, "
            f"test-answer grounding={grounded_test_answers}/"
            f"{len(test_answers)}, "
            f"Hits@{top_k} simple={hit_counts[0]}, rules={hit_counts[1]}"
        )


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
    query = parser.add_mutually_exclusive_group(required=True)
    query.add_argument("--subject", help="Explain predictions for this subject")
    query.add_argument(
        "--sample-test-queries",
        type=Path,
        help="Use subject-relation queries from this numeric test file",
    )
    parser.add_argument(
        "--all-test-queries",
        action="store_true",
        help="Process every unique subject-relation pair from the test file",
    )
    parser.add_argument(
        "--summary-only",
        action="store_true",
        help="Omit per-query output and print aggregate coverage only",
    )
    parser.add_argument("--relation")
    parser.add_argument("--candidate", help="Also explain this candidate if not in top-K")
    parser.add_argument("--query-count", type=int, default=20)
    parser.add_argument("--seed", type=int, default=123)
    parser.add_argument("--top-k", type=int, default=10)
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if args.top_k <= 0:
        raise ValueError("--top-k must be positive")
    if args.query_count <= 0:
        raise ValueError("--query-count must be positive")
    if args.subject is not None and args.relation is None:
        raise ValueError("--relation is required with --subject")
    if args.sample_test_queries is not None and (
        args.relation is not None or args.candidate is not None
    ):
        raise ValueError(
            "--relation and --candidate cannot be used with --sample-test-queries"
        )
    if args.all_test_queries and args.sample_test_queries is None:
        raise ValueError("--all-test-queries requires --sample-test-queries")
    if args.summary_only and args.sample_test_queries is None:
        raise ValueError("--summary-only requires --sample-test-queries")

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
    if args.candidate is not None and args.candidate not in entity_ids:
        raise ValueError(f"Unknown candidate: {args.candidate}")

    training = load_triples(
        args.train,
        num_entities=simple.num_entities,
        num_relations=simple.num_relations,
    )
    known_triples = {tuple(row) for row in training.tolist()}
    tails_by_query: dict[tuple[int, int], set[int]] = defaultdict(set)
    for head, relation, tail in known_triples:
        tails_by_query[(head, relation)].add(tail)

    if args.subject is not None:
        if args.subject not in entity_ids:
            raise ValueError(f"Unknown subject: {args.subject}")
        if args.relation not in relation_ids:
            raise ValueError(f"Unknown relation: {args.relation}")
        query_pairs = [
            (
                entity_ids[args.subject],
                relation_ids[args.relation],
                args.candidate,
                set(),
            )
        ]
    else:
        test = load_triples(
            args.sample_test_queries,
            num_entities=simple.num_entities,
            num_relations=simple.num_relations,
        )
        test_answers_by_query: dict[tuple[int, int], set[int]] = defaultdict(set)
        for head, relation, tail in test.tolist():
            test_answers_by_query[(head, relation)].add(tail)
        query_pairs = _select_test_queries(
            test_answers_by_query,
            args.all_test_queries,
            args.query_count,
            args.seed,
        )
        selection = (
            "all" if args.all_test_queries else f"sampled, seed={args.seed}"
        )
        print(
            f"Selected {len(query_pairs)} subject-relation queries "
            f"({selection}) from {args.sample_test_queries}"
        )

    reports = []
    query_iterator = (
        tqdm(query_pairs, desc="Analyzing queries", unit="query")
        if args.sample_test_queries is not None
        else query_pairs
    )
    for subject_id, relation_id, candidate_name, test_answers in query_iterator:
        if candidate_name is not None and candidate_name not in entity_ids:
            raise ValueError(f"Unknown candidate: {candidate_name}")
        blocked_ids = tails_by_query.get((subject_id, relation_id), set())
        candidate_id = (
            entity_ids[candidate_name] if candidate_name is not None else None
        )
        reports.append(
            _analyze_query(
                simple,
                ruled,
                subject_id,
                relation_id,
                blocked_ids,
                args.top_k,
                candidate_id,
                test_answers,
            )
        )
    target_triples = {
        (report.subject_id, report.relation_id, candidate_id)
        for report in reports
        for candidate_id in report.comparisons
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

    if not args.summary_only:
        for report in reports:
            _print_report(report, evidence, entities, relations)
    if args.sample_test_queries is not None:
        _print_coverage(reports, evidence, args.top_k, relations)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
