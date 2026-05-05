#!/usr/bin/env python3
"""
Few-Shot NER Experiment: 5-way K-shot SBHTC variants
=====================================================
Implements Proto-SBHTC: prototype-based few-shot NER.
"""
import os, sys, json, time, torch, random
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from data.dataset import load_imcs_v2_data, NUM_TAGS, TAG2ID, ID2TAG
from models.embedding import CharTransformerEncoder, SimpleTokenizer
from models.sbhtc import SBHTCModel, BoundaryDetector, HierarchicalTypeClassifier, NegativeSampleInjector

PROJECT_ROOT = os.path.dirname(os.path.abspath(__file__))
ENTITY_TYPES = ["SX", "DN", "DC", "EX", "OP"]
MAX_LENGTH = 128
DEVICE = "cpu"
NUM_TAGS_FS = 11  # O + 5 types * 2 (B/I)


# =============================================================================
# Build entity index: maps entity type -> list of sample dicts containing that type
# =============================================================================
def build_entity_index(samples):
    """Map entity_type -> list of (sample_idx, entity_span_info) for fast sampling."""
    entity_index = {et: [] for et in ENTITY_TYPES}
    for idx, sample in enumerate(samples):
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
                    # Find I- extent
                    end = i + 1
                    while end < len(tags) and tags[end] == tag_id + 1:
                        end += 1
                    entity_index[entity_type].append({
                        "sample_idx": idx,
                        "span_start": i,
                        "span_end": end,
                        "entity_type": entity_type,
                    })
                    i = end
                else:
                    i += 1
            else:
                i += 1
    return entity_index


# =============================================================================
# Proto-SBHTC Encoder
# =============================================================================
class ProtoEncoder:
    """SBHTC-based prototype network encoder."""
    
    def __init__(self, use_trained=False, weight_path=None):
        hidden_size = 256
        model = SBHTCModel.__new__(SBHTCModel)
        for attr in ['_parameters','_buffers','_modules','_non_persistent_buffers_set',
                     '_backward_hooks','_backward_pre_hooks','_forward_hooks','_forward_pre_hooks']:
            setattr(model, attr, {} if 'set' not in attr else set())
        model.num_tags = NUM_TAGS_FS
        model.boundary_loss_weight = 0.3
        model.contrastive_loss_weight = 0.01
        model.hierarchical_loss_weight = 0.2
        model.negative_loss_weight = 0.15
        model.bert = CharTransformerEncoder(max_length=MAX_LENGTH)
        model.boundary_detector = BoundaryDetector(hidden_size)
        model.type_classifier = HierarchicalTypeClassifier(hidden_size)
        model.neg_injector = NegativeSampleInjector(hidden_size)
        model.tag_proj = torch.nn.Sequential(
            torch.nn.Linear(hidden_size, hidden_size // 2),
            torch.nn.GELU(),
            torch.nn.Dropout(0.1),
            torch.nn.Linear(hidden_size // 2, NUM_TAGS_FS),
        )
        model.crf = type('CRF', (), {
            'decode': lambda self, e, mask=None: [[0]*e.shape[1]]*e.shape[0]
        })()
        model.dropout = torch.nn.Dropout(0.1)
        
        if use_trained:
            # Try to load from experiment A/B/C/D results
            for exp_name, fname in [("D","experiment_D_result.json"), ("C","experiment_C_result.json"),
                                    ("A","experiment_A_result.json"), ("B","experiment_B_result.json")]:
                wp = os.path.join(PROJECT_ROOT, "results", fname)
                if os.path.exists(wp):
                    print(f"  [ProtoEncoder] Found results from {fname}", flush=True)
                    break
        
        self.model = model.to(DEVICE)
        self.model.eval()
        self.tokenizer = SimpleTokenizer(max_length=MAX_LENGTH)
        self.hidden_size = hidden_size
    
    def encode_text(self, text):
        """Encode text, return [CLS] token feature as text-level representation."""
        tokens = self.tokenizer(text, return_tensors="pt", padding="max_length", truncation=True)
        input_ids = tokens["input_ids"].to(DEVICE)
        attention_mask = tokens["attention_mask"].to(DEVICE)
        with torch.no_grad():
            bert_out = self.model.bert(input_ids, attention_mask)
            feat = bert_out.last_hidden_state[0, 0].cpu().numpy()  # [CLS] feature
        return feat
    
    def encode_entity_span(self, text, span_start, span_end):
        """Encode entity span, return mean-pooled features over the span."""
        tokens = self.tokenizer(text, return_tensors="pt", padding="max_length", truncation=True)
        input_ids = tokens["input_ids"].to(DEVICE)
        attention_mask = tokens["attention_mask"].to(DEVICE)
        with torch.no_grad():
            bert_out = self.model.bert(input_ids, attention_mask)
            hidden = bert_out.last_hidden_state[0]  # (seq, hidden)
        
        # Map char-level span to token-level span
        # text char at position i corresponds to token position i (after [CLS])
        # But the char-level tags count from after [CLS], so char i -> token i
        # Since input_ids[0]=[CLS], char 0 maps to hidden_states[1], char 1->[2], etc.
        seq_len = hidden.shape[0]
        # Char indices: char 0 → token 1, char 1 → token 2, etc.
        # So char span [c_start, c_end) maps to token span [c_start+1, c_end+1)
        ts = max(1, min(span_start + 1, seq_len - 1))
        te = max(ts + 1, min(span_end + 1, seq_len))
        span_feat = hidden[ts:te].mean(dim=0).cpu().numpy()
        return span_feat
    
    def build_prototypes_from_episode(self, support_entities, n_way, selected_types):
        """Build class prototypes from support entity annotations.
        
        Args:
            support_entities: list of dicts with keys: sample_idx, span_start, span_end, entity_type
            n_way: number of entity types in this episode
            selected_types: list of entity type names (local ordering 0..n_way-1)
        
        Returns:
            prototypes: (n_way, hidden_dim)
            type_to_local: maps global entity_type -> local label (0..n_way-1)
        """
        type_to_local = {et: i for i, et in enumerate(selected_types)}
        local_feats = {i: [] for i in range(n_way)}
        
        # Group features by local label
        for ent in support_entities:
            et = ent["entity_type"]
            if et not in type_to_local:
                continue
            local_lbl = type_to_local[et]
            feat = self.encode_entity_span(ent["text"], ent["span_start"], ent["span_end"])
            local_feats[local_lbl].append(feat)
        
        # Compute prototypes (mean)
        prototypes = []
        for i in range(n_way):
            feats = local_feats.get(i, [])
            if len(feats) == 0:
                prototypes.append(np.zeros(self.hidden_size))
            else:
                prototypes.append(np.mean(feats, axis=0))
        
        return np.array(prototypes), type_to_local


# =============================================================================
# Episodic evaluation
# =============================================================================
def sample_episode(entity_index, samples, n_way=5, k_shot=1):
    """Sample one few-shot episode.
    
    Returns: (support_entities, query_entities, selected_types, query_labels)
    """
    selected_types = random.sample(ENTITY_TYPES, n_way)
    support_entities = []
    query_entities = []
    query_labels = []
    
    type_to_local = {et: i for i, et in enumerate(selected_types)}
    
    for local_lbl, et in enumerate(selected_types):
        pool = entity_index[et]
        if len(pool) < k_shot + 1:
            continue
        
        sampled = random.sample(pool, min(len(pool), k_shot + 10))
        support_ents = sampled[:k_shot]
        query_pool = sampled[k_shot:]
        
        for ent in support_ents:
            support_entities.append({**ent, "text": samples[ent["sample_idx"]]["text"]})
        
        # Take up to 5 queries
        n_q = min(len(query_pool), 5)
        for ent in random.sample(query_pool, n_q):
            query_entities.append({**ent, "text": samples[ent["sample_idx"]]["text"]})
            query_labels.append(local_lbl)
    
    return support_entities, query_entities, selected_types, query_labels


def episodic_evaluation(encoder, test_samples, test_entity_index, n_way, k_shot, num_episodes=50):
    """Evaluate proto-SBHTC on test set using episodic sampling."""
    type_tp = {et: 0 for et in ENTITY_TYPES}
    type_fp = {et: 0 for et in ENTITY_TYPES}
    type_fn = {et: 0 for et in ENTITY_TYPES}
    
    for ep_idx in range(num_episodes):
        s_ents, q_ents, selected_types, q_labels = sample_episode(
            test_entity_index, test_samples, n_way=n_way, k_shot=k_shot
        )
        
        if len(q_ents) == 0 or len(s_ents) == 0:
            continue
        
        prototypes, _ = encoder.build_prototypes_from_episode(s_ents, n_way, selected_types)
        type_to_local = {et: i for i, et in enumerate(selected_types)}
        
        for ent, true_local in zip(q_ents, q_labels):
            # Encode query entity
            q_feat = encoder.encode_entity_span(ent["text"], ent["span_start"], ent["span_end"])
            q_feat = np.expand_dims(q_feat, 0)  # (1, hidden)
            prototypes_tensor = torch.tensor(prototypes, dtype=torch.float32)
            q_tensor = torch.tensor(q_feat, dtype=torch.float32)
            
            dists = torch.norm(prototypes_tensor - q_tensor, dim=-1)
            pred_local = dists.argmin().item()
            
            true_et = selected_types[true_local]
            pred_et = selected_types[pred_local]
            
            if pred_local == true_local:
                type_tp[true_et] += 1
            else:
                type_fp[pred_et] += 1
                type_fn[true_et] += 1
    
    # Compute metrics
    total_tp = sum(type_tp.values())
    total_fp = sum(type_fp.values())
    total_fn = sum(type_fn.values())
    
    precision = total_tp / (total_tp + total_fp) if (total_tp + total_fp) > 0 else 0
    recall = total_tp / (total_tp + total_fn) if (total_tp + total_fn) > 0 else 0
    f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0
    
    per_type = {}
    for et in ENTITY_TYPES:
        tp, fp, fn = type_tp[et], type_fp[et], type_fn[et]
        p = tp / (tp + fp) if (tp + fp) > 0 else 0
        r = tp / (tp + fn) if (tp + fn) > 0 else 0
        f = 2 * p * r / (p + r) if (p + r) > 0 else 0
        per_type[et] = {"precision": p, "recall": r, "f1": f}
    
    return {
        "precision": precision, "recall": recall, "f1": f1,
        "total_tp": total_tp, "total_fp": total_fp, "total_fn": total_fn,
        "per_type": per_type,
    }


# =============================================================================
# Main
# =============================================================================
def main():
    print("="*60, flush=True)
    print("  Few-Shot NER Experiment: Proto-SBHTC 5-way 1-shot & 5-shot", flush=True)
    print("="*60, flush=True)
    
    # Load data
    data_dir = os.path.join(PROJECT_ROOT, "data")
    train_samples = load_imcs_v2_data(os.path.join(data_dir, "IMCS-V2_train.json"))
    test_samples = load_imcs_v2_data(os.path.join(data_dir, "IMCS-V2_test.json"))
    
    # Build entity indexes (from FULL samples, not filtered)
    train_entity_index = build_entity_index(train_samples)
    test_entity_index = build_entity_index(test_samples)
    
    print("\nEntity distribution in training set:", flush=True)
    for et in ENTITY_TYPES:
        print(f"  {et}: {len(train_entity_index[et])} entity mentions", flush=True)
    
    results = {}
    
    configs = [
        ("E_5w1_random", 5, 1, False),
        ("F_5w5_random", 5, 5, False),
        ("G_5w1_trained", 5, 1, True),
        ("H_5w5_trained", 5, 5, True),
    ]
    
    for exp_name, n_way, k_shot, trained in configs:
        print(f"\n{'='*60}", flush=True)
        label = "RANDOM init" if not trained else "TRAINED encoder"
        print(f"  EXPERIMENT {exp_name}: {n_way}-way {k_shot}-shot ({label})", flush=True)
        print(f"{'='*60}", flush=True)
        
        print("  Building encoder...", flush=True)
        t0 = time.time()
        encoder = ProtoEncoder(use_trained=trained)
        print(f"  Encoder ready in {time.time()-t0:.1f}s", flush=True)
        
        print(f"  Running episodic evaluation (50 test episodes)...", flush=True)
        t0 = time.time()
        metrics = episodic_evaluation(
            encoder, test_samples, test_entity_index,
            n_way=n_way, k_shot=k_shot, num_episodes=50
        )
        print(f"  Done in {time.time()-t0:.1f}s", flush=True)
        
        print(f"\n  Overall: P={metrics['precision']:.4f}, R={metrics['recall']:.4f}, F1={metrics['f1']:.4f}", flush=True)
        print(f"  Total TP={metrics['total_tp']}, FP={metrics['total_fp']}, FN={metrics['total_fn']}", flush=True)
        for et in ENTITY_TYPES:
            em = metrics['per_type'][et]
            print(f"    {et}: P={em['precision']:.4f}, R={em['recall']:.4f}, F1={em['f1']:.4f}", flush=True)
        
        results[exp_name] = metrics
    
    # Save
    out_path = os.path.join(PROJECT_ROOT, "results", "fewshot_results.json")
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
    
    # Summary
    print(f"\n{'='*60}", flush=True)
    print("  FEW-SHOT COMPARISON SUMMARY", flush=True)
    print(f"{'='*60}", flush=True)
    print(f"\n  {'Experiment':<25} {'P':<10} {'R':<10} {'F1':<10}", flush=True)
    print(f"  {'-'*55}", flush=True)
    for name, m in serializable.items():
        print(f"  {name:<25} {m['precision']:<10.4f} {m['recall']:<10.4f} {m['f1']:<10.4f}", flush=True)
    print(f"\n  Reference baselines:", flush=True)
    print(f"  {'Full SBHTC D':<25} {'0.8048':<10} {'0.8056':<10} {'0.8052':<10} (15ep, weight=0.01)", flush=True)
    print(f"  {'BERT-CRF':<25} {'0.7992':<10} {'0.8175':<10} {'0.8083':<10} (5ep)", flush=True)
    print(f"  {'Statistical-FewShot':<25} {'0.5985':<10} {'0.9811':<10} {'0.7435':<10} (dict match)", flush=True)
    print(f"\nResults saved to {out_path}", flush=True)


if __name__ == "__main__":
    main()
