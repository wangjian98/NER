#!/usr/bin/env python3
"""
Episodic SBHTC: End-to-End Few-Shot NER Training
================================================
Strategies:
  1. End-to-end episodic training (update ALL SBHTC params per episode)
  2. Prototype contrastive loss (same-type close, different-type far)
  3. ProtoBERT-style entity span encoding (mean pooling over entity tokens)
"""
import os, sys, json, time, torch, random
import torch.nn.functional as F
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from data.dataset import load_imcs_v2_data, TAG2ID, ID2TAG
from models.embedding import CharTransformerEncoder, SimpleTokenizer
from models.sbhtc import BoundaryDetector, HierarchicalTypeClassifier, NegativeSampleInjector
from torchcrf import CRF

PROJECT_ROOT = os.path.dirname(os.path.abspath(__file__))
ENTITY_TYPES = ["SX", "DN", "DC", "EX", "OP"]
MAX_LENGTH = 128
DEVICE = "cpu"
NUM_TAGS_FS = 11
HIDDEN_SIZE = 256


# =============================================================================
# Entity Index Builder
# =============================================================================
def build_entity_index(samples):
    """Map entity_type -> list of {sample_idx, span_start, span_end, entity_type}."""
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
                    end = i + 1
                    while end < len(tags) and tags[end] == tag_id + 1:
                        end += 1
                    entity_index[entity_type].append({
                        "sample_idx": idx, "span_start": i, "span_end": end,
                        "entity_type": entity_type,
                    })
                    i = end
                else:
                    i += 1
            else:
                i += 1
    return entity_index


# =============================================================================
# Episodic Sampler
# =============================================================================
def sample_episode(entity_index, n_way, k_shot, q_shot):
    """Sample one N-way K-shot Q-shot episode."""
    selected = random.sample(ENTITY_TYPES, n_way)
    local_label_map = {et: i for i, et in enumerate(selected)}
    
    support_anns, query_anns = [], []
    
    for et in selected:
        pool = entity_index[et]
        if len(pool) < k_shot + q_shot:
            continue
        sampled = random.sample(pool, min(len(pool), k_shot + q_shot + 10))
        support_pool = sampled[:k_shot]
        query_pool = sampled[k_shot:k_shot + q_shot]
        for ent in support_pool:
            support_anns.append({**ent})
        for ent in query_pool:
            query_anns.append({**ent})
    
    return support_anns, query_anns, selected, local_label_map


# =============================================================================
# ProtoBERT-style Encoder with real CRF
# =============================================================================
class ProtoBERTEncoder(torch.nn.Module):
    """SBHTC encoder with mean-pooled entity span representation (Strategy 3)."""
    
    def __init__(self, hidden_size=HIDDEN_SIZE, dropout=0.1):
        super().__init__()
        self.hidden_size = hidden_size
        
        self.bert = CharTransformerEncoder(max_length=MAX_LENGTH)
        self.boundary_detector = BoundaryDetector(hidden_size, dropout)
        self.type_classifier = HierarchicalTypeClassifier(hidden_size, dropout=dropout)
        self.neg_injector = NegativeSampleInjector(hidden_size)
        self.tag_proj = torch.nn.Sequential(
            torch.nn.Linear(hidden_size, hidden_size // 2),
            torch.nn.GELU(),
            torch.nn.Dropout(dropout),
            torch.nn.Linear(hidden_size // 2, NUM_TAGS_FS),
        )
        self.crf = CRF(NUM_TAGS_FS, batch_first=True)
        self.dropout = torch.nn.Dropout(dropout)
        
        # Projection head for contrastive learning (Strategy 2)
        self.proto_proj = torch.nn.Sequential(
            torch.nn.Linear(hidden_size, 128),
            torch.nn.GELU(),
            torch.nn.Linear(128, 64),
        )
    
    def encode_text(self, text):
        """Encode text, return (hidden_states, attention_mask)."""
        tokenizer = SimpleTokenizer(max_length=MAX_LENGTH)
        tokens = tokenizer(text, return_tensors="pt", padding="max_length", truncation=True)
        input_ids = tokens["input_ids"].to(DEVICE)
        attention_mask = tokens["attention_mask"].to(DEVICE)
        bert_out = self.bert(input_ids, attention_mask)
        hidden = bert_out.last_hidden_state[0]  # (seq, hidden)
        return hidden, attention_mask[0]
    
    def mean_pool_entity_span(self, hidden, span_start, span_end):
        """Mean pooling over entity token span (ProtoBERT-style, Strategy 3)."""
        seq_len = hidden.shape[0]
        # char i -> token i+1 (after [CLS])
        ts = max(1, min(span_start + 1, seq_len - 1))
        te = max(ts + 1, min(span_end + 1, seq_len))
        span_tokens = hidden[ts:te]
        if span_tokens.shape[0] == 0:
            return torch.zeros(self.hidden_size, device=hidden.device)
        return span_tokens.mean(dim=0)


# =============================================================================
# Prototype Contrastive Loss (Strategy 2)
# =============================================================================
class ProtoContrastiveLoss(torch.nn.Module):
    """Supervised contrastive loss: pull same-type prototypes together, push apart."""
    
    def __init__(self, temperature=0.1):
        super().__init__()
        self.temperature = temperature
    
    def forward(self, prototypes, local_labels):
        """
        prototypes: (n_way, 64)
        local_labels: (n_way,)
        """
        prototypes = F.normalize(prototypes, dim=-1)
        sim_matrix = torch.mm(prototypes, prototypes.t()) / self.temperature  # (n_way, n_way)
        
        n = prototypes.shape[0]
        labels = local_labels.unsqueeze(0)
        pos_mask = (labels == labels.t()).float()
        pos_mask.fill_diagonal_(0.0)
        
        exp_sim = sim_matrix.exp()
        pos_exp = (exp_sim * pos_mask).sum(dim=1)
        denom = exp_sim.sum(dim=1) - exp_sim.diag()
        
        valid = pos_mask.sum(dim=1) > 0
        if valid.sum() == 0:
            return torch.tensor(0.0, device=prototypes.device)
        
        loss = -torch.log(pos_exp[valid] / denom[valid].clamp(min=1e-8) + 1e-8).mean()
        return loss


# =============================================================================
# Episodic SBHTC (Strategy 1: End-to-End Training)
# =============================================================================
class EpisodicSBHTC(torch.nn.Module):
    """Full SBHTC trained end-to-end episodically.
    
    Strategy 1: Every episode updates ALL model parameters via support set CRF loss.
    Strategy 2: Optional prototype contrastive loss on support prototypes.
    Strategy 3: ProtoBERT-style mean pooling for entity representations.
    """
    
    def __init__(self, use_contrastive=True, contrastive_weight=0.5):
        super().__init__()
        self.use_contrastive = use_contrastive
        self.contrastive_weight = contrastive_weight
        
        self.encoder = ProtoBERTEncoder()
        self.contrastive_loss_fn = ProtoContrastiveLoss(temperature=0.1)
        self.optimizer = None
    
    def configure_optimizer(self, lr=1e-3, weight_decay=0.01):
        encoder_params = list(self.encoder.bert.parameters())
        other_params = [p for n, p in self.named_parameters() if not n.startswith("encoder.bert.")]
        self.optimizer = torch.optim.AdamW([
            {"params": encoder_params, "lr": lr * 0.1},
            {"params": other_params, "lr": lr},
        ], weight_decay=weight_decay)
    
    def build_prototypes(self, support_anns, samples, n_way):
        """Build class prototypes via mean-pooled entity spans (Strategy 3)."""
        type_feats = {i: [] for i in range(n_way)}
        
        for ann in support_anns:
            sample = samples[ann["sample_idx"]]
            hidden, _ = self.encoder.encode_text(sample["text"])
            feat = self.encoder.mean_pool_entity_span(hidden, ann["span_start"], ann["span_end"])
            feat = self.encoder.proto_proj(feat)
            type_feats[ann.get("local_label", 0)].append(feat)
        
        prototypes, local_labels, entity_count = [], [], []
        for i in range(n_way):
            feats = type_feats[i]
            prototypes.append(torch.stack(feats).mean(dim=0) if feats else torch.zeros(64, device=DEVICE))
            local_labels.append(i)
            entity_count.append(len(feats))
        
        return torch.stack(prototypes), torch.tensor(local_labels, device=DEVICE), entity_count
    
    def predict_query(self, query_anns, samples, prototypes):
        """Nearest-prototype prediction for query entities."""
        predictions = []
        for ann in query_anns:
            sample = samples[ann["sample_idx"]]
            hidden, _ = self.encoder.encode_text(sample["text"])
            feat = self.encoder.mean_pool_entity_span(hidden, ann["span_start"], ann["span_end"])
            feat = self.encoder.proto_proj(feat).unsqueeze(0)
            dists = torch.norm(prototypes - feat, dim=-1)
            predictions.append(dists.argmin().item())
        return predictions
    
    def episodic_forward(self, support_anns, query_anns, samples, n_way):
        """One episodic forward pass (Strategy 1: end-to-end)."""
        
        # === SUPPORT: CRF loss on entity tokens ===
        sample_anns = {}
        for ann in support_anns:
            sid = ann["sample_idx"]
            if sid not in sample_anns:
                sample_anns[sid] = []
            sample_anns[sid].append(ann)
        
        total_crf_loss = torch.tensor(0.0, device=DEVICE)
        count = 0
        
        for sid, anns in sample_anns.items():
            sample = samples[sid]
            tokens = SimpleTokenizer(max_length=MAX_LENGTH)(sample["text"], return_tensors="pt",
                                                              padding="max_length", truncation=True)
            input_ids = tokens["input_ids"].to(DEVICE)
            attention_mask = tokens["attention_mask"].to(DEVICE)
            tags = sample["tags"]
            
            bert_out = self.encoder.bert(input_ids, attention_mask)
            hidden = self.encoder.dropout(bert_out.last_hidden_state)  # keep batch dim (1, seq, hidden)
            emissions = self.encoder.tag_proj(hidden)  # (1, seq, num_tags)
            
            labels_t = torch.tensor([tags + [-100] * (MAX_LENGTH - len(tags))], device=DEVICE)
            valid_mask = (labels_t != -100) & attention_mask.bool()
            crf_labels = labels_t.clone()
            crf_mask = valid_mask.clone()
            crf_mask[:, 0] = True
            crf_labels[~crf_mask] = 0
            crf_labels[:, 0] = 0
            
            crf_loss = -self.encoder.crf(emissions, crf_labels, mask=crf_mask, reduction="mean")
            total_crf_loss = total_crf_loss + crf_loss
            count += 1
        
        total_crf_loss = total_crf_loss / max(count, 1)
        
        # === CONTRASTIVE LOSS on prototypes (Strategy 2) ===
        cont_loss = torch.tensor(0.0, device=DEVICE)
        if self.use_contrastive and len(support_anns) >= n_way:
            prototypes, local_labels, entity_count = self.build_prototypes(support_anns, samples, n_way)
            if (torch.tensor(entity_count, device=DEVICE) >= 2).sum() >= 2:
                cont_loss = self.contrastive_loss_fn(prototypes, local_labels)
        
        # === QUERY: prototype-based prediction ===
        self.encoder.eval()
        query_acc = 0.0
        if len(query_anns) > 0 and len(support_anns) > 0:
            with torch.no_grad():
                prototypes_eval, _, _ = self.build_prototypes(support_anns, samples, n_way)
                pred_labels = self.predict_query(query_anns, samples, prototypes_eval)
            true_labels = [ann["local_label"] for ann in query_anns]
            query_acc = sum(p == t for p, t in zip(pred_labels, true_labels)) / max(len(true_labels), 1)
        
        total_loss = total_crf_loss + self.contrastive_weight * cont_loss
        
        return {
            "crf_loss": total_crf_loss.item(),
            "cont_loss": cont_loss.item(),
            "query_acc": query_acc,
            "loss": total_loss,
        }
    
    def train_loop(self, train_samples, train_entity_index,
                   n_way, k_shot, q_shot, num_episodes, eval_every, log_prefix=""):
        """Train for num_episodes."""
        self.configure_optimizer()
        history, best_acc = [], 0.0
        
        for ep in range(num_episodes):
            support_anns, query_anns, selected_types, lmap = sample_episode(
                train_entity_index, n_way=n_way, k_shot=k_shot, q_shot=q_shot
            )
            for ann in support_anns + query_anns:
                ann["local_label"] = lmap[ann["entity_type"]]
            
            if len(support_anns) < n_way or len(query_anns) == 0:
                continue
            
            results = self.episodic_forward(support_anns, query_anns, train_samples, n_way)
            
            self.optimizer.zero_grad()
            results["loss"].backward()
            torch.nn.utils.clip_grad_norm_(self.parameters(), 1.0)
            self.optimizer.step()
            
            if (ep + 1) % eval_every == 0:
                print(f"  [{log_prefix}] Ep {ep+1}/{num_episodes}: "
                      f"crf={results['crf_loss']:.4f}, cont={results['cont_loss']:.4f}, "
                      f"q_acc={results['query_acc']:.4f}", flush=True)
                history.append({"episode": ep+1, **results})
                if results["query_acc"] > best_acc:
                    best_acc = results["query_acc"]
        
        return history, best_acc


# =============================================================================
# Test Evaluation
# =============================================================================
def evaluate_on_test(model, test_samples, test_entity_index, n_way, k_shot, num_episodes=50):
    """Episodic F1 evaluation on held-out test set."""
    model.encoder.eval()
    
    type_tp = {et: 0 for et in ENTITY_TYPES}
    type_fp = {et: 0 for et in ENTITY_TYPES}
    type_fn = {et: 0 for et in ENTITY_TYPES}
    
    for _ in range(num_episodes):
        support_anns, query_anns, selected_types, lmap = sample_episode(
            test_entity_index, n_way=n_way, k_shot=k_shot, q_shot=5
        )
        for ann in support_anns + query_anns:
            ann["local_label"] = lmap[ann["entity_type"]]
        
        if len(support_anns) < n_way or len(query_anns) == 0:
            continue
        
        with torch.no_grad():
            prototypes, _, _ = model.build_prototypes(support_anns, test_samples, n_way)
            pred_labels = model.predict_query(query_anns, test_samples, prototypes)
        
        for ann, pred_lbl in zip(query_anns, pred_labels):
            true_et = ann["entity_type"]
            true_lbl = ann["local_label"]
            pred_et = selected_types[pred_lbl]
            
            if pred_lbl == true_lbl:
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
    
    return {"precision": prec, "recall": rec, "f1": f1,
            "total_tp": total_tp, "total_fp": total_fp, "total_fn": total_fn,
            "per_type": per_type}


# =============================================================================
# Run Experiments I, J, K
# =============================================================================
def run_exp(exp_name, n_way, k_shot, num_train_ep, num_eval_ep,
            use_cont, cont_weight, lr, prefix):
    print(f"\n{'='*60}", flush=True)
    print(f"  {prefix}: {exp_name}", flush=True)
    print(f"  n_way={n_way}, k_shot={k_shot}, train_eps={num_train_ep}, cont={use_cont}", flush=True)
    print(f"{'='*60}", flush=True)
    
    data_dir = os.path.join(PROJECT_ROOT, "data")
    train_samples = load_imcs_v2_data(os.path.join(data_dir, "IMCS-V2_train.json"))
    test_samples = load_imcs_v2_data(os.path.join(data_dir, "IMCS-V2_test.json"))
    train_idx = build_entity_index(train_samples)
    test_idx = build_entity_index(test_samples)
    
    print(f"  Entity index: " + ", ".join(f"{et}={len(train_idx[et])}" for et in ENTITY_TYPES), flush=True)
    
    t0 = time.time()
    model = EpisodicSBHTC(use_contrastive=use_cont, contrastive_weight=cont_weight).to(DEVICE)
    print(f"  Model ready in {time.time()-t0:.1f}s", flush=True)
    
    t0 = time.time()
    history, best_acc = model.train_loop(
        train_samples, train_idx,
        n_way=n_way, k_shot=k_shot, q_shot=5,
        num_episodes=num_train_ep,
        eval_every=max(1, num_train_ep // 5),
        log_prefix=prefix,
    )
    train_time = time.time() - t0
    print(f"  Training done in {train_time:.1f}s, best_q_acc={best_acc:.4f}", flush=True)
    
    t0 = time.time()
    metrics = evaluate_on_test(model, test_samples, test_idx, n_way=n_way, k_shot=k_shot,
                               num_episodes=num_eval_ep)
    print(f"  Test eval in {time.time()-t0:.1f}s", flush=True)
    
    metrics["train_time"] = train_time
    metrics["eval_time"] = time.time() - t0
    metrics["best_query_acc"] = best_acc
    
    print(f"\n  {exp_name}: P={metrics['precision']:.4f}, R={metrics['recall']:.4f}, F1={metrics['f1']:.4f}", flush=True)
    for et in ENTITY_TYPES:
        em = metrics["per_type"][et]
        print(f"    {et}: P={em['precision']:.4f}, R={em['recall']:.4f}, F1={em['f1']:.4f}", flush=True)
    
    return metrics, history


def main():
    print("="*60, flush=True)
    print("  Episodic SBHTC: Strategies 1+2+3", flush=True)
    print("="*60, flush=True)
    
    results = {}
    
    # Experiment I: Strategy 1 only (end-to-end episodic, no contrastive)
    mI, hI = run_exp(
        "I_episodic_only", n_way=5, k_shot=5,
        num_train_ep=150, num_eval_ep=50,
        use_cont=False, cont_weight=0.0, lr=1e-3, prefix="Exp I"
    )
    results["I_episodic_only"] = mI
    
    # Experiment J: Strategies 1 + 2 (episodic + contrastive)
    mJ, hJ = run_exp(
        "J_episodic_contrastive", n_way=5, k_shot=5,
        num_train_ep=150, num_eval_ep=50,
        use_cont=True, cont_weight=0.5, lr=1e-3, prefix="Exp J"
    )
    results["J_episodic_contrastive"] = mJ
    
    # Experiment K: Strategies 1 + 2 + 3 (full, more episodes + lower LR)
    mK, hK = run_exp(
        "K_full_protobert", n_way=5, k_shot=5,
        num_train_ep=200, num_eval_ep=50,
        use_cont=True, cont_weight=0.3, lr=5e-4, prefix="Exp K"
    )
    results["K_full_protobert"] = mK
    
    # Save
    out_path = os.path.join(PROJECT_ROOT, "results", "episodic_results.json")
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    
    def make_serializable(m):
        return {
            k: float(v) if isinstance(v, (int, float)) else v
            for k, v in m.items() if k != "per_type"
        }
    
    serializable = {k: {**make_serializable(v), "per_type": {
        et: {kk: float(vv) for kk, vv in em.items()}
        for et, em in v.get("per_type", {}).items()
    }} for k, v in results.items()}
    
    with open(out_path, "w") as f:
        json.dump(serializable, f, ensure_ascii=False, indent=2)
    
    # Summary
    print(f"\n{'='*60}", flush=True)
    print("  EPISODIC SBHTC COMPARISON SUMMARY", flush=True)
    print(f"{'='*60}", flush=True)
    print(f"\n  {'Experiment':<30} {'P':<10} {'R':<10} {'F1':<10} {'Strategy':<20}", flush=True)
    print(f"  {'-'*80}", flush=True)
    labels = {
        "I_episodic_only": "1: Episodic only",
        "J_episodic_contrastive": "1+2: Episodic+Contrastive",
        "K_full_protobert": "1+2+3: Full ProtoBERT",
    }
    for name, m in serializable.items():
        print(f"  {name:<30} {m['precision']:<10.4f} {m['recall']:<10.4f} {m['f1']:<10.4f} {labels.get(name,''):<20}", flush=True)
    
    print(f"\n  Reference (non-episodic / full-sample):", flush=True)
    ref = [("Full SBHTC D (15ep)", 0.8048, 0.8056, 0.8052),
           ("BERT-CRF (5ep)", 0.7992, 0.8175, 0.8083),
           ("Proto-SBHTC F (5w5, frozen)", 0.4376, 0.4376, 0.4376),
           ("Proto-SBHTC H (5w5, frozen+trained)", 0.4032, 0.4032, 0.4032)]
    for name, p, r, f in ref:
        print(f"  {name:<30} {p:<10.4f} {r:<10.4f} {f:<10.4f}", flush=True)
    
    print(f"\nSaved: {out_path}", flush=True)


if __name__ == "__main__":
    main()
