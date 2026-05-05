#!/usr/bin/env python3
"""
Complete experiment runner: SBHTC vs Statistical-FewShot vs BERT-CRF
on IMCS-V2 NER dataset (offline mode, CPU).
"""
import os, sys, json, time, torch
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from data.dataset import load_imcs_v2_data, get_dataloader, NUM_TAGS, TAG2ID, ID2TAG
from utils.evaluator import compute_ner_metrics, print_metrics
from models.embedding import CharTransformerEncoder, SimpleTokenizer
from models.sbhtc import SBHTCModel, SBHTCTrainer, BoundaryDetector, HierarchicalTypeClassifier, NegativeSampleInjector
from torchcrf import CRF

PROJECT_ROOT = os.path.dirname(os.path.abspath(__file__))
EPOCHS = 5  # Reduced from 10 for CPU feasibility
BATCH_SIZE = 16
MAX_LENGTH = 128
DEVICE = "cpu"
LR = 1e-3

def load_all_data():
    data_dir = os.path.join(PROJECT_ROOT, "data")
    train_samples = load_imcs_v2_data(os.path.join(data_dir, "IMCS-V2_train.json"))
    dev_samples = load_imcs_v2_data(os.path.join(data_dir, "IMCS-V2_dev.json"))
    test_samples = load_imcs_v2_data(os.path.join(data_dir, "IMCS-V2_test.json"))
    print(f"Data: train={len(train_samples)}, dev={len(dev_samples)}, test={len(test_samples)}", flush=True)
    return train_samples, dev_samples, test_samples

def make_tokenizer():
    return SimpleTokenizer(max_length=MAX_LENGTH)

def make_dataloaders(tokenizer):
    data_dir = os.path.join(PROJECT_ROOT, "data")
    train_loader = get_dataloader(os.path.join(data_dir, "IMCS-V2_train.json"), tokenizer, batch_size=BATCH_SIZE, max_length=MAX_LENGTH)
    val_loader = get_dataloader(os.path.join(data_dir, "IMCS-V2_dev.json"), tokenizer, batch_size=BATCH_SIZE, max_length=MAX_LENGTH, shuffle=False)
    test_loader = get_dataloader(os.path.join(data_dir, "IMCS-V2_test.json"), tokenizer, batch_size=BATCH_SIZE, max_length=MAX_LENGTH, shuffle=False)
    return train_loader, val_loader, test_loader

def create_sbhtc_model():
    """Create SBHTC model with CharTransformerEncoder (offline mode)."""
    hidden_size = 256
    model = SBHTCModel.__new__(SBHTCModel)
    # Set up nn.Module infrastructure
    model._parameters = {}
    model._buffers = {}
    model._modules = {}
    model._non_persistent_buffers_set = set()
    model._backward_hooks = []
    model._backward_pre_hooks = []
    model._forward_hooks = []
    model._forward_pre_hooks = []

    model.num_tags = NUM_TAGS
    model.boundary_loss_weight = 0.3
    model.contrastive_loss_weight = 0.2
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
        torch.nn.Linear(hidden_size // 2, NUM_TAGS),
    )
    model.crf = CRF(NUM_TAGS, batch_first=True)
    model.dropout = torch.nn.Dropout(0.1)
    return model

def run_sbhtc(train_loader, val_loader, test_loader):
    print("\n" + "="*60, flush=True)
    print("  Running SBHTC (5 epochs, offline, CPU)", flush=True)
    print("="*60, flush=True)

    model = create_sbhtc_model().to(DEVICE)
    trainer = SBHTCTrainer(model=model, train_loader=train_loader, val_loader=val_loader, device=DEVICE, lr=LR)

    t0 = time.time()
    history = trainer.train(num_epochs=EPOCHS, eval_every=2, save_dir=None)
    train_time = time.time() - t0

    test_preds, test_labels, _ = trainer.evaluate_with_loader(test_loader)
    metrics = compute_ner_metrics(test_preds, test_labels)
    metrics["train_time"] = train_time
    metrics["history"] = history

    print_metrics(metrics, "SBHTC")
    print(f"  Training time: {train_time:.1f}s", flush=True)
    return metrics

def run_bert_crf(train_loader, val_loader, test_loader):
    print("\n" + "="*60, flush=True)
    print("  Running BERT-CRF (5 epochs, offline, CPU)", flush=True)
    print("="*60, flush=True)

    from baselines.bert_crf import BertCRF, BertCRFTrainer
    encoder = CharTransformerEncoder(max_length=MAX_LENGTH)
    model = BertCRF(encoder=encoder, num_tags=NUM_TAGS)
    trainer = BertCRFTrainer(model=model, train_loader=train_loader, val_loader=val_loader, device=DEVICE, lr=LR)

    t0 = time.time()
    history = trainer.train(num_epochs=EPOCHS, eval_every=2, save_dir=None)
    train_time = time.time() - t0

    test_preds, test_labels, _ = trainer.evaluate_with_loader(test_loader)
    metrics = compute_ner_metrics(test_preds, test_labels)
    metrics["train_time"] = train_time
    metrics["history"] = history

    print_metrics(metrics, "BERT-CRF")
    print(f"  Training time: {train_time:.1f}s", flush=True)
    return metrics

def run_statistical_fewshot(test_samples):
    print("\n" + "="*60, flush=True)
    print("  Running Statistical Few-Shot Baseline", flush=True)
    print("="*60, flush=True)

    from baselines.llm_fewshot_statistical import StatisticalFewShotNER
    train_path = os.path.join(PROJECT_ROOT, "data", "IMCS-V2_train.json")
    ner = StatisticalFewShotNER(train_data_path=train_path)

    t0 = time.time()
    metrics = ner.evaluate_dataset(test_samples)
    metrics["train_time"] = time.time() - t0

    print_metrics(metrics, "Statistical-FewShot")
    print(f"  Eval time: {metrics['train_time']:.2f}s", flush=True)
    return metrics

def print_comparison(all_results):
    """Print formatted comparison table."""
    entity_types = ["SX", "DN", "DC", "EX", "OP"]

    print("\n" + "="*80, flush=True)
    print("  COMPARISON TABLE: SBHTC vs Baselines on IMCS-V2 NER", flush=True)
    print("="*80, flush=True)

    # Overall metrics
    print(f"\n  {'Method':<25} {'Precision':<12} {'Recall':<12} {'F1':<12} {'Train Time':<15}", flush=True)
    print(f"  {'-'*76}", flush=True)
    for name, m in all_results.items():
        t = m.get("train_time", 0)
        tstr = f"{t:.1f}s" if t < 60 else f"{t/60:.1f}min"
        print(f"  {name:<25} {m['precision']:<12.4f} {m['recall']:<12.4f} {m['f1']:<12.4f} {tstr:<15}", flush=True)

    # Per-entity-type F1
    print(f"\n  Per-Entity-Type F1:", flush=True)
    print(f"  {'Method':<25}", end="", flush=True)
    for et in entity_types:
        print(f" {et:<10}", end="", flush=True)
    print(flush=True)
    print(f"  {'-'*76}", flush=True)
    for name, m in all_results.items():
        print(f"  {name:<25}", end="", flush=True)
        for et in entity_types:
            f1 = m.get("per_type", {}).get(et, {}).get("f1", 0)
            print(f" {f1:<10.4f}", end="", flush=True)
        print(flush=True)

    print("="*80 + "\n", flush=True)

def save_results(all_results, path):
    serializable = {}
    for name, metrics in all_results.items():
        serializable[name] = {
            k: float(v) if isinstance(v, (int, float)) else str(v)
            for k, v in metrics.items()
            if k not in ("per_type", "history")
        }
        if "per_type" in metrics:
            serializable[name]["per_type"] = {
                et: {kk: float(vv) for kk, vv in em.items()}
                for et, em in metrics["per_type"].items()
            }
    with open(path, "w") as f:
        json.dump(serializable, f, ensure_ascii=False, indent=2)
    print(f"Results saved to {path}", flush=True)

def main():
    print("="*60, flush=True)
    print("  SBHTC Experiment - IMCS-V2 NER (Offline/CPU)", flush=True)
    print(f"  Epochs: {EPOCHS}, Batch: {BATCH_SIZE}, MaxLen: {MAX_LENGTH}", flush=True)
    print("="*60, flush=True)

    train_samples, dev_samples, test_samples = load_all_data()
    tokenizer = make_tokenizer()
    train_loader, val_loader, test_loader = make_dataloaders(tokenizer)

    all_results = {}

    # 1. Statistical Few-Shot (fast, run first)
    all_results["Statistical-FewShot"] = run_statistical_fewshot(test_samples)

    # 2. BERT-CRF baseline
    all_results["BERT-CRF"] = run_bert_crf(train_loader, val_loader, test_loader)

    # 3. SBHTC
    all_results["SBHTC"] = run_sbhtc(train_loader, val_loader, test_loader)

    # Comparison
    print_comparison(all_results)

    # Save
    save_results(all_results, os.path.join(PROJECT_ROOT, "results", "experiment_results.json"))

if __name__ == "__main__":
    main()
