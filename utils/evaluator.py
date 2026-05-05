"""
NER Evaluation Utilities
Computes entity-level and token-level metrics for NER tasks.
"""
from typing import List, Dict, Tuple
from collections import defaultdict


# Tag ID mappings (must match dataset.py)
ID2TAG = {
    0: "O",
    1: "B-SX", 2: "I-SX",
    3: "B-DN", 4: "I-DN",
    5: "B-DC", 6: "I-DC",
    7: "B-EX", 8: "I-EX",
    9: "B-OP", 10: "I-OP",
}

ENTITY_TYPES = ["SX", "DN", "DC", "EX", "OP"]


def extract_entities_from_bio(tag_ids: List[int]) -> List[Tuple[int, int, str]]:
    """Extract entity spans from BIO tag sequence.

    Args:
        tag_ids: List of tag IDs

    Returns:
        List of (start, end, entity_type) tuples
    """
    entities = []
    current_entity = None
    current_type = None
    current_start = None

    for i, tag_id in enumerate(tag_ids):
        tag = ID2TAG.get(tag_id, "O")

        if tag.startswith("B-"):
            # Save previous entity
            if current_entity is not None:
                entities.append((current_start, i, current_type))

            current_type = tag[2:]
            current_start = i
            current_entity = True

        elif tag.startswith("I-"):
            etype = tag[2:]
            if current_type != etype or current_entity is None:
                # Invalid I- tag, treat as new entity start
                if current_entity is not None:
                    entities.append((current_start, i, current_type))
                current_type = etype
                current_start = i
                current_entity = True

        else:  # O tag
            if current_entity is not None:
                entities.append((current_start, i, current_type))
                current_entity = None
                current_type = None
                current_start = None

    # Don't forget the last entity
    if current_entity is not None:
        entities.append((current_start, len(tag_ids), current_type))

    return entities


def compute_ner_metrics(
    all_preds: List[List[int]],
    all_labels: List[List[int]],
) -> Dict[str, float]:
    """Compute entity-level Precision, Recall, F1.

    An entity is correctly predicted only if both span and type match exactly.

    Args:
        all_preds: List of predicted tag ID sequences
        all_labels: List of gold tag ID sequences

    Returns:
        Dict with 'precision', 'recall', 'f1' and per-type metrics
    """
    total_tp = 0
    total_fp = 0
    total_fn = 0

    per_type_stats = defaultdict(lambda: {"tp": 0, "fp": 0, "fn": 0})

    for pred_tags, gold_tags in zip(all_preds, all_labels):
        pred_entities = set(
            (s, e, t) for s, e, t in extract_entities_from_bio(pred_tags)
        )
        gold_entities = set(
            (s, e, t) for s, e, t in extract_entities_from_bio(gold_tags)
        )

        tp = pred_entities & gold_entities
        fp = pred_entities - gold_entities
        fn = gold_entities - pred_entities

        total_tp += len(tp)
        total_fp += len(fp)
        total_fn += len(fn)

        # Per-type stats
        for s, e, t in tp:
            per_type_stats[t]["tp"] += 1
        for s, e, t in fp:
            per_type_stats[t]["fp"] += 1
        for s, e, t in fn:
            per_type_stats[t]["fn"] += 1

    # Overall metrics
    precision = total_tp / (total_tp + total_fp) if (total_tp + total_fp) > 0 else 0
    recall = total_tp / (total_tp + total_fn) if (total_tp + total_fn) > 0 else 0
    f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0

    # Per-type metrics
    per_type_metrics = {}
    for etype in ENTITY_TYPES:
        stats = per_type_stats[etype]
        p = stats["tp"] / (stats["tp"] + stats["fp"]) if (stats["tp"] + stats["fp"]) > 0 else 0
        r = stats["tp"] / (stats["tp"] + stats["fn"]) if (stats["tp"] + stats["fn"]) > 0 else 0
        f = 2 * p * r / (p + r) if (p + r) > 0 else 0
        per_type_metrics[etype] = {"precision": p, "recall": r, "f1": f}

    return {
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "per_type": per_type_metrics,
        "total_tp": total_tp,
        "total_fp": total_fp,
        "total_fn": total_fn,
    }


def print_metrics(metrics: Dict, model_name: str = "Model"):
    """Pretty-print NER metrics."""
    print(f"\n{'='*60}")
    print(f"  {model_name} - NER Evaluation Results")
    print(f"{'='*60}")
    print(f"  Overall: P={metrics['precision']:.4f}, R={metrics['recall']:.4f}, F1={metrics['f1']:.4f}")
    print(f"  TP={metrics['total_tp']}, FP={metrics['total_fp']}, FN={metrics['total_fn']}")
    print(f"  {'-'*50}")

    if "per_type" in metrics:
        print(f"  {'Type':<10} {'Precision':<12} {'Recall':<12} {'F1':<12}")
        print(f"  {'-'*46}")
        for etype in ENTITY_TYPES:
            if etype in metrics["per_type"]:
                m = metrics["per_type"][etype]
                print(f"  {etype:<10} {m['precision']:<12.4f} {m['recall']:<12.4f} {m['f1']:<12.4f}")

    print(f"{'='*60}\n")


def compare_models(results: Dict[str, Dict]):
    """Print comparison table for multiple models."""
    print(f"\n{'='*70}")
    print(f"  Model Comparison - IMCS-V2 NER")
    print(f"{'='*70}")
    print(f"  {'Model':<20} {'Precision':<12} {'Recall':<12} {'F1':<12}")
    print(f"  {'-'*56}")

    for model_name, metrics in results.items():
        print(f"  {model_name:<20} {metrics['precision']:<12.4f} {metrics['recall']:<12.4f} {metrics['f1']:<12.4f}")

    print(f"{'='*70}\n")

    # Per-type comparison
    print(f"\n  Per-Type F1 Comparison:")
    print(f"  {'Model':<20}", end="")
    for etype in ENTITY_TYPES:
        print(f" {etype:<10}", end="")
    print()
    print(f"  {'-'*70}")
    for model_name, metrics in results.items():
        print(f"  {model_name:<20}", end="")
        for etype in ENTITY_TYPES:
            if etype in metrics.get("per_type", {}):
                f1 = metrics["per_type"][etype]["f1"]
                print(f" {f1:<10.4f}", end="")
            else:
                print(f" {'N/A':<10}", end="")
        print()
    print(f"{'='*70}\n")
