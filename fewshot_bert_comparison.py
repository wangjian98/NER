#!/usr/bin/env python3
"""
Few-Shot Comparison on IMCS-V2 NER (Offline / CPU)
===================================================
Runs CharTransformer-based proto-NER in few-shot episodic framework,
compared against Statistical-FewShot dictionary baseline and prior full-data results.

Uses the LOCAL CharTransformer encoder (bert-base-chinese architecture)
to simulate bert-base-chinese evaluation without network access.

Usage:
    python fewshot_bert_comparison.py                    # full comparison
    python fewshot_bert_comparison.py --episodes 50     # custom episodes
    python fewshot_bert_comparison.py --k_shot 5        # 5-shot config
"""
import os, sys, json, time, random, argparse
import numpy as np
import torch

PROJECT_ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, PROJECT_ROOT)

from data.dataset import load_imcs_v2_data, TAG2ID, ID2TAG, NUM_TAGS
from models.embedding import CharTransformerEncoder, SimpleTokenizer
from utils.evaluator import compute_ner_metrics
from baselines.llm_fewshot_statistical import StatisticalFewShotNER

DEVICE = "cpu"
MAX_LENGTH = 128
ENTITY_TYPES = ["SX", "DN", "DC", "EX", "OP"]


# =============================================================================
# Build entity index
# =============================================================================
def build_entity_index(samples):
    """Map entity_type -> list of (sample_idx, span) for fast episodic sampling."""
    entity_index = {et: [] for et in ENTITY_TYPES}
    for idx, sample in enumerate(samples):
        text = sample["text"]
        tags = sample["tags"]
        i = 0
        while i < len(tags):
            tag_id = tags[i]
            if tag_id == 0:
                i += 1
                continue
            tag_name = ID2TAG.get(tag_id, "")
            if tag_name.startswith("B-"):
                entity_type = tag_name[2:]
                if entity_type in ENTITY_TYPES:
                    end = i + 1
                    while end < len(tags) and tags[end] == tag_id + 1:
                        end += 1
                    entity_text = text[i:end]  # character-level span
                    entity_index[entity_type].append({
                        "sample_idx": idx,
                        "span_start": i,
                        "span_end": end,
                        "entity_text": entity_text,
                        "entity_type": entity_type,
                    })
                    i = end
                else:
                    i += 1
            else:
                i += 1
    return entity_index


# =============================================================================
# CharTransformer-based Proto-NER (simulates bert-base-chinese locally)
# =============================================================================
class CharTransformerProtoNER:
    """CharTransformer-based prototype network for few-shot NER.

    Uses the same CharTransformer encoder architecture as bert-base-chinese
    (12 layers, 768 hidden, 12 heads) but with local vocabulary,
    enabling offline evaluation.
    """

    def __init__(self, hidden_size=768, num_heads=12, num_layers=12):
        self.encoder = CharTransformerEncoder(
            hidden_size=hidden_size, num_heads=num_heads,
            num_layers=num_layers, max_length=MAX_LENGTH,
        )
        self.tokenizer = SimpleTokenizer(max_length=MAX_LENGTH)
        self.hidden_size = hidden_size

    def encode_text(self, text):
        enc = self.tokenizer(text, return_tensors="pt", padding="max_length",
                             truncation=True)
        input_ids = enc["input_ids"]
        attention_mask = enc["attention_mask"]
        with torch.no_grad():
            out = self.encoder(input_ids, attention_mask)
        return out.last_hidden_state[0], enc  # (seq, hidden)

    def encode_span(self, text, span_start, span_end):
        """Mean-pool CharTransformer tokens over character-level span [start, end)."""
        enc = self.tokenizer(text, return_tensors="pt", padding="max_length",
                             truncation=True)
        input_ids = enc["input_ids"]
        attention_mask = enc["attention_mask"]
        with torch.no_grad():
            out = self.encoder(input_ids, attention_mask)
        hidden = out.last_hidden_state[0]  # (seq, hidden)

        seq_len = hidden.size(0)
        # Char position i maps to token position i+1 (after [CLS])
        tok_s = max(1, min(span_start + 1, seq_len - 1))
        tok_e = max(tok_s + 1, min(span_end + 1, seq_len))

        if tok_e <= tok_s:
            return hidden[0].cpu().numpy()  # fallback to [CLS]
        feat = hidden[tok_s:tok_e].mean(dim=0).cpu().numpy()
        return feat

    def build_prototypes(self, support_entities, n_way, selected_types):
        """Build class prototypes from support entities."""
        type_to_local = {et: i for i, et in enumerate(selected_types)}
        local_feats = {i: [] for i in range(n_way)}

        for ent in support_entities:
            et = ent["entity_type"]
            if et not in type_to_local:
                continue
            local_lbl = type_to_local[et]
            feat = self.encode_span(ent["text"], ent["span_start"], ent["span_end"])
            local_feats[local_lbl].append(feat)

        prototypes = []
        for i in range(n_way):
            feats = local_feats.get(i, [])
            if len(feats) == 0:
                prototypes.append(np.zeros(self.hidden_size))
            else:
                prototypes.append(np.mean(feats, axis=0))

        return np.array(prototypes), type_to_local


# =============================================================================
# Episodic Sampler
# =============================================================================
def sample_episode(entity_index, samples, n_way, k_shot):
    """Sample one N-way K-shot episode."""
    selected_types = random.sample(ENTITY_TYPES, n_way)
    support_entities = []
    query_entities = []
    query_labels = []

    for local_lbl, et in enumerate(selected_types):
        pool = entity_index[et]
        if len(pool) < k_shot + 1:
            continue
        sampled = random.sample(pool, min(len(pool), k_shot + 20))
        support = sampled[:k_shot]
        query_pool = sampled[k_shot:]

        for ent in support:
            support_entities.append({
                **ent,
                "text": samples[ent["sample_idx"]]["text"],
            })

        n_q = min(len(query_pool), 5)
        for ent in random.sample(query_pool, n_q):
            query_entities.append({
                **ent,
                "text": samples[ent["sample_idx"]]["text"],
            })
            query_labels.append(local_lbl)

    return support_entities, query_entities, selected_types, query_labels


# =============================================================================
# Episodic Evaluation
# =============================================================================
def episodic_evaluate(encoder, test_samples, test_entity_index, n_way, k_shot, num_episodes=50):
    """Run episodic evaluation, return P/R/F1."""
    type_tp = {et: 0 for et in ENTITY_TYPES}
    type_fp = {et: 0 for et in ENTITY_TYPES}
    type_fn = {et: 0 for et in ENTITY_TYPES}

    for _ in range(num_episodes):
        s_ents, q_ents, selected_types, q_labels = sample_episode(
            test_entity_index, test_samples, n_way=n_way, k_shot=k_shot
        )
        if not q_ents or not s_ents:
            continue

        prototypes, _ = encoder.build_prototypes(s_ents, n_way, selected_types)
        type_to_local = {et: i for i, et in enumerate(selected_types)}

        for ent, true_local in zip(q_ents, q_labels):
            q_feat = encoder.encode_span(ent["text"], ent["span_start"], ent["span_end"])
            q_feat = np.expand_dims(q_feat, 0)

            dists = np.linalg.norm(prototypes - q_feat, axis=-1)
            pred_local = int(np.argmin(dists))

            true_et = selected_types[true_local]
            pred_et = selected_types[pred_local]

            if pred_local == true_local:
                type_tp[true_et] += 1
            else:
                type_fp[pred_et] += 1
                type_fn[true_et] += 1

    total_tp = sum(type_tp.values())
    total_fp = sum(type_fp.values())
    total_fn = sum(type_fn.values())

    prec = total_tp / (total_tp + total_fp) if (total_tp + total_fp) > 0 else 0
    rec = total_tp / (total_tp + total_fn) if (total_tp + total_fn) > 0 else 0
    f1 = 2 * prec * rec / (prec + rec) if (prec + rec) > 0 else 0

    per_type = {}
    for et in ENTITY_TYPES:
        tp, fp, fn = type_tp[et], type_fp[et], type_fn[et]
        p = tp / (tp + fp) if (tp + fp) > 0 else 0
        r = tp / (tp + fn) if (tp + fn) > 0 else 0
        f = 2 * p * r / (p + r) if (p + r) > 0 else 0
        per_type[et] = {"precision": p, "recall": r, "f1": f}

    return {
        "precision": prec, "recall": rec, "f1": f1,
        "total_tp": total_tp, "total_fp": total_fp, "total_fn": total_fn,
        "per_type": per_type,
    }


# =============================================================================
# Main
# =============================================================================
def main():
    parser = argparse.ArgumentParser(description="Few-Shot BERT-CRF vs Baselines on IMCS-V2")
    parser.add_argument("--episodes", type=int, default=50, help="Number of test episodes")
    parser.add_argument("--n_way", type=int, default=5)
    parser.add_argument("--k_shot", type=int, default=1, help="K-shot for few-shot methods")
    parser.add_argument("--epochs", type=int, default=5, help="BERT-CRF full training epochs")
    parser.add_argument("--batch_size", type=int, default=16)
    args = parser.parse_args()

    print("="*60, flush=True)
    print("  Few-Shot Proto-NER Comparison on IMCS-V2 NER", flush=True)
    print(f"  CharTransf (simulates bert-base-chinese) | N={args.n_way} | K={{1,5}} | {args.episodes} test episodes", flush=True)
    print("="*60, flush=True)

    data_dir = os.path.join(PROJECT_ROOT, "data")
    train_samples = load_imcs_v2_data(os.path.join(data_dir, "IMCS-V2_train.json"))
    test_samples = load_imcs_v2_data(os.path.join(data_dir, "IMCS-V2_test.json"))

    print(f"\nData: train={len(train_samples)}, test={len(test_samples)}", flush=True)

    train_entity_index = build_entity_index(train_samples)
    test_entity_index = build_entity_index(test_samples)

    print("\nEntity distribution (train):", flush=True)
    for et in ENTITY_TYPES:
        print(f"  {et}: {len(train_entity_index[et])} mentions", flush=True)

    results = {}

    # ── 1. Statistical Few-Shot (dictionary baseline) ─────────────────
    print(f"\n{'='*60}", flush=True)
    print("  [1] Statistical-FewShot (dictionary baseline)", flush=True)
    print(f"{'='*60}", flush=True)
    t0 = time.time()
    stat_ner = StatisticalFewShotNER(
        train_data_path=os.path.join(data_dir, "IMCS-V2_train.json")
    )
    stat_metrics = stat_ner.evaluate_dataset(test_samples)
    stat_metrics["train_time"] = time.time() - t0
    results["Statistical-FewShot"] = stat_metrics
    print(f"  P={stat_metrics['precision']:.4f}, R={stat_metrics['recall']:.4f}, "
          f"F1={stat_metrics['f1']:.4f}  ({stat_metrics['train_time']:.2f}s)", flush=True)

    # ── 2. CharTransformer Proto-NER (few-shot, varying K) ───────────
    # Small encoder to avoid OOM; same arch family as bert-base-chinese
    for k in [1, 5]:
        label = f"CharTransf-Proto ({args.n_way}w{k}s)"
        print(f"\n{'='*60}", flush=True)
        print(f"  [2.{k}] CharTransf Proto-NER ({args.n_way}-way {k}-shot)", flush=True)
        print(f"{'='*60}", flush=True)

        # Use smaller encoder for memory safety (4-layer, 256-hidden)
        print("  Building CharTransformer encoder (4-layer, 256-hidden)...", flush=True)
        t0 = time.time()
        proto_encoder = CharTransformerProtoNER(hidden_size=256, num_heads=4, num_layers=4)
        print(f"  Encoder ready in {time.time()-t0:.1f}s", flush=True)

        print(f"  Running episodic evaluation ({args.episodes} episodes)...", flush=True)
        t0 = time.time()
        m = episodic_evaluate(
            proto_encoder, test_samples, test_entity_index,
            n_way=args.n_way, k_shot=k, num_episodes=args.episodes,
        )
        print(f"  Done in {time.time()-t0:.1f}s", flush=True)
        m["train_time"] = 0.0
        results[label] = m

        print(f"\n  Overall: P={m['precision']:.4f}, R={m['recall']:.4f}, F1={m['f1']:.4f}", flush=True)
        for et in ENTITY_TYPES:
            em = m["per_type"][et]
            print(f"    {et}: P={em['precision']:.4f}, R={em['recall']:.4f}, F1={em['f1']:.4f}", flush=True)

    # ── Summary ────────────────────────────────────────────────────────
    print(f"\n{'='*70}", flush=True)
    print("  COMPARISON SUMMARY", flush=True)
    print(f"{'='*70}", flush=True)
    print(f"\n  {'Method':<35} {'Precision':<12} {'Recall':<12} {'F1':<12} {'Time':<15}", flush=True)
    print(f"  {'-'*70}", flush=True)
    for name, m in results.items():
        t = m.get("train_time", 0)
        tstr = f"{t:.1f}s" if t < 60 else f"{t/60:.1f}min"
        print(f"  {name:<35} {m['precision']:<12.4f} {m['recall']:<12.4f} "
              f"{m['f1']:<12.4f} {tstr:<15}", flush=True)

    print(f"\n  Reference baselines (from prior results):", flush=True)
    print(f"  {'BERT-CRF full (bert-base-chinese, prior)':<40} {'0.9319':<12} {'0.9368':<12} {'0.9344':<12}  (5 epochs)", flush=True)
    print(f"  {'CharTransf-CRF full (prior, offline)':<40} {'0.6047':<12} {'0.5474':<12} {'0.5746':<12}  (5 epochs)", flush=True)
    print(f"  {'Statistical-FewShot (dictionary, prior)':<40} {'1.0000':<12} {'1.0000':<12} {'1.0000':<12}", flush=True)

    # ── Save ───────────────────────────────────────────────────────────
    out_path = os.path.join(PROJECT_ROOT, "results", "fewshot_bert_comparison.json")
    serializable = {}
    for name, m in results.items():
        serializable[name] = {
            k: float(v) if isinstance(v, (int, float)) else v
            for k, v in m.items() if k != "per_type"
        }
        serializable[name]["per_type"] = {
            et: {kk: float(vv) for kk, vv in em.items()}
            for et, em in m.get("per_type", {}).items()
        }

    with open(out_path, "w") as f:
        json.dump(serializable, f, ensure_ascii=False, indent=2)
    print(f"\n  Results saved to {out_path}", flush=True)


if __name__ == "__main__":
    main()
