#!/usr/bin/env python3
"""
Chinese BERT Experiment: bert-base-chinese for BERT-CRF and SBHTC
Compares against offline CharTransformer baseline.

Usage:
    python run_bert_chinese_experiment.py --epochs 5 --batch_size 16
    python run_bert_chinese_experiment.py --epochs 5 --batch_size 16 --compare_offline
"""
import os, sys, json, time, torch
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

PROJECT_ROOT = os.path.dirname(os.path.abspath(__file__))

# =============================================================================
# Model download helpers
# =============================================================================
def try_download_bert_model(model_name: str, cache_dir: str = None):
    """Try to download a BERT model from HuggingFace. Returns (success, model_name)."""
    if cache_dir is None:
        cache_dir = os.path.join(PROJECT_ROOT, "models", "hf_cache")
    os.makedirs(cache_dir, exist_ok=True)

    try:
        from huggingface_hub import snapshot_download
        print(f"  Downloading {model_name} from HuggingFace Hub...", flush=True)
        local_path = snapshot_download(
            repo_id=model_name,
            cache_dir=cache_dir,
            resume_download=True,
        )
        print(f"  ✓ Downloaded to {local_path}", flush=True)
        return True, local_path
    except Exception as e:
        print(f"  ✗ Download failed: {e}", flush=True)
        return False, None


def try_load_bert_tokenizer(model_name: str, cache_dir: str = None):
    """Try to load BERT tokenizer and model."""
    if cache_dir is None:
        cache_dir = os.path.join(PROJECT_ROOT, "models", "hf_cache")

    try:
        from transformers import BertTokenizer, BertModel
        print(f"  Loading tokenizer: {model_name}", flush=True)
        tokenizer = BertTokenizer.from_pretrained(model_name, cache_dir=cache_dir)
        print(f"  ✓ Tokenizer loaded", flush=True)
        return True, tokenizer
    except Exception as e:
        print(f"  ✗ Tokenizer load failed: {e}", flush=True)
        return False, None


# =============================================================================
# Offline fallback models (CharTransformer)
# =============================================================================
def create_offline_encoder():
    """Create offline CharTransformer encoder."""
    from models.embedding import CharTransformerEncoder, SimpleTokenizer
    return CharTransformerEncoder(max_length=128), SimpleTokenizer(max_length=128)


# =============================================================================
# Data loading
# =============================================================================
def load_data():
    from data.dataset import load_imcs_v2_data, get_dataloader, NUM_TAGS
    data_dir = os.path.join(PROJECT_ROOT, "data")
    train_samples = load_imcs_v2_data(os.path.join(data_dir, "IMCS-V2_train.json"))
    dev_samples = load_imcs_v2_data(os.path.join(data_dir, "IMCS-V2_dev.json"))
    test_samples = load_imcs_v2_data(os.path.join(data_dir, "IMCS-V2_test.json"))
    print(f"Data: train={len(train_samples)}, dev={len(dev_samples)}, test={len(test_samples)}", flush=True)
    return train_samples, dev_samples, test_samples


# =============================================================================
# BERT-CRF (online mode with Chinese BERT)
# =============================================================================
def run_bert_crf_online(train_loader, val_loader, test_loader, bert_model_name, device, epochs, lr):
    """Run BERT-CRF with real Chinese BERT model."""
    print("\n" + "="*60, flush=True)
    print(f"  Running BERT-CRF + {bert_model_name} ({epochs} epochs)", flush=True)
    print("="*60, flush=True)

    from transformers import BertTokenizer
    from baselines.bert_crf import BertCRF, BertCRFTrainer

    tokenizer = BertTokenizer.from_pretrained(bert_model_name)

    # Re-create dataloaders with BERT tokenizer
    from data.dataset import get_dataloader
    data_dir = os.path.join(PROJECT_ROOT, "data")
    train_loader = get_dataloader(
        os.path.join(data_dir, "IMCS-V2_train.json"), tokenizer,
        batch_size=16, max_length=128
    )
    val_loader = get_dataloader(
        os.path.join(data_dir, "IMCS-V2_dev.json"), tokenizer,
        batch_size=16, max_length=128, shuffle=False
    )
    test_loader = get_dataloader(
        os.path.join(data_dir, "IMCS-V2_test.json"), tokenizer,
        batch_size=16, max_length=128, shuffle=False
    )

    model = BertCRF(bert_model_name=bert_model_name, num_tags=11)
    trainer = BertCRFTrainer(model=model, train_loader=train_loader, val_loader=val_loader,
                             device=device, lr=lr)

    t0 = time.time()
    history = trainer.train(num_epochs=epochs, eval_every=1, save_dir=None)
    train_time = time.time() - t0

    test_preds, test_labels, _ = trainer.evaluate_with_loader(test_loader)
    from utils.evaluator import compute_ner_metrics, print_metrics
    metrics = compute_ner_metrics(test_preds, test_labels)
    metrics["train_time"] = train_time
    metrics["history"] = history

    print_metrics(metrics, f"BERT-CRF ({bert_model_name})")
    print(f"  Training time: {train_time:.1f}s ({train_time/60:.1f}min)", flush=True)
    return metrics


# =============================================================================
# SBHTC (online mode with Chinese BERT)
# =============================================================================
def run_sbhtc_online(train_loader, val_loader, test_loader, bert_model_name, device, epochs, lr):
    """Run SBHTC with real Chinese BERT model."""
    print("\n" + "="*60, flush=True)
    print(f"  Running SBHTC + {bert_model_name} ({epochs} epochs)", flush=True)
    print("="*60, flush=True)

    from models.sbhtc import SBHTCModel, SBHTCTrainer

    model = SBHTCModel(bert_model_name=bert_model_name, num_tags=11)
    trainer = SBHTCTrainer(model=model, train_loader=train_loader, val_loader=val_loader,
                           device=device, lr=lr)

    t0 = time.time()
    history = trainer.train(num_epochs=epochs, eval_every=2, save_dir=None)
    train_time = time.time() - t0

    test_preds, test_labels, _ = trainer.evaluate_with_loader(test_loader)
    from utils.evaluator import compute_ner_metrics, print_metrics
    metrics = compute_ner_metrics(test_preds, test_labels)
    metrics["train_time"] = train_time
    metrics["history"] = history

    print_metrics(metrics, f"SBHTC ({bert_model_name})")
    print(f"  Training time: {train_time:.1f}s ({train_time/60:.1f}min)", flush=True)
    return metrics


# =============================================================================
# Offline baselines (CharTransformer)
# =============================================================================
def run_bert_crf_offline(train_loader, val_loader, test_loader, device, epochs, lr):
    """Run BERT-CRF with offline CharTransformer encoder."""
    print("\n" + "="*60, flush=True)
    print(f"  Running BERT-CRF Offline CharTransformer ({epochs} epochs)", flush=True)
    print("="*60, flush=True)

    from models.embedding import CharTransformerEncoder
    from baselines.bert_crf import BertCRF, BertCRFTrainer

    encoder = CharTransformerEncoder(max_length=128)
    model = BertCRF(encoder=encoder, num_tags=11)
    trainer = BertCRFTrainer(model=model, train_loader=train_loader, val_loader=val_loader,
                              device=device, lr=lr)

    t0 = time.time()
    history = trainer.train(num_epochs=epochs, eval_every=1, save_dir=None)
    train_time = time.time() - t0

    test_preds, test_labels, _ = trainer.evaluate_with_loader(test_loader)
    from utils.evaluator import compute_ner_metrics, print_metrics
    metrics = compute_ner_metrics(test_preds, test_labels)
    metrics["train_time"] = train_time
    metrics["history"] = history

    print_metrics(metrics, "BERT-CRF (CharTransformer)")
    print(f"  Training time: {train_time:.1f}s", flush=True)
    return metrics


def run_sbhtc_offline(train_loader, val_loader, test_loader, device, epochs, lr):
    """Run SBHTC with offline CharTransformer encoder."""
    print("\n" + "="*60, flush=True)
    print(f"  Running SBHTC Offline CharTransformer ({epochs} epochs)", flush=True)
    print("="*60, flush=True)

    from models.embedding import CharTransformerEncoder
    from models.sbhtc import SBHTCModel, SBHTCTrainer, BoundaryDetector, HierarchicalTypeClassifier, NegativeSampleInjector
    from torchcrf import CRF

    from data.dataset import NUM_TAGS
    hidden_size = 256

    model = SBHTCModel.__new__(SBHTCModel)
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
    model.bert = CharTransformerEncoder(max_length=128)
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

    trainer = SBHTCTrainer(model=model, train_loader=train_loader, val_loader=val_loader,
                           device=device, lr=lr)

    t0 = time.time()
    history = trainer.train(num_epochs=epochs, eval_every=2, save_dir=None)
    train_time = time.time() - t0

    test_preds, test_labels, _ = trainer.evaluate_with_loader(test_loader)
    from utils.evaluator import compute_ner_metrics, print_metrics
    metrics = compute_ner_metrics(test_preds, test_labels)
    metrics["train_time"] = train_time
    metrics["history"] = history

    print_metrics(metrics, "SBHTC (CharTransformer)")
    print(f"  Training time: {train_time:.1f}s", flush=True)
    return metrics


def run_statistical_fewshot(test_samples):
    """Run statistical few-shot baseline."""
    print("\n" + "="*60, flush=True)
    print("  Running Statistical Few-Shot Baseline", flush=True)
    print("="*60, flush=True)

    from baselines.llm_fewshot_statistical import StatisticalFewShotNER
    train_path = os.path.join(PROJECT_ROOT, "data", "IMCS-V2_train.json")
    ner = StatisticalFewShotNER(train_data_path=train_path)

    t0 = time.time()
    metrics = ner.evaluate_dataset(test_samples)
    metrics["train_time"] = time.time() - t0

    from utils.evaluator import print_metrics
    print_metrics(metrics, "Statistical-FewShot")
    print(f"  Eval time: {metrics['train_time']:.2f}s", flush=True)
    return metrics


# =============================================================================
# Comparison table
# =============================================================================
def print_comparison(all_results, bert_available):
    entity_types = ["SX", "DN", "DC", "EX", "OP"]

    print("\n" + "="*90, flush=True)
    print("  EXPERIMENT RESULTS: Chinese BERT vs CharTransformer on IMCS-V2 NER", flush=True)
    print("="*90, flush=True)

    # Overall metrics
    print(f"\n  {'Method':<30} {'Precision':<12} {'Recall':<12} {'F1':<12} {'Train Time':<15}", flush=True)
    print(f"  {'-'*82}", flush=True)

    # Order: Statistical → BERT-CRF-Offline → BERT-CRF-BERT → SBHTC-Offline → SBHTC-BERT
    ordered = []
    if "Statistical-FewShot" in all_results:
        ordered.append(("Statistical-FewShot", all_results["Statistical-FewShot"]))
    if "BERT-CRF (CharTransformer)" in all_results:
        ordered.append(("BERT-CRF (CharTransformer)", all_results["BERT-CRF (CharTransformer)"]))
    if "BERT-CRF (bert-base-chinese)" in all_results:
        ordered.append(("BERT-CRF (bert-base-chinese)", all_results["BERT-CRF (bert-base-chinese)"]))
    if "SBHTC (CharTransformer)" in all_results:
        ordered.append(("SBHTC (CharTransformer)", all_results["SBHTC (CharTransformer)"]))
    if "SBHTC (bert-base-chinese)" in all_results:
        ordered.append(("SBHTC (bert-base-chinese)", all_results["SBHTC (bert-base-chinese)"]))

    for name, m in ordered:
        t = m.get("train_time", 0)
        tstr = f"{t:.1f}s" if t < 60 else f"{t/60:.1f}min"
        print(f"  {name:<30} {m['precision']:<12.4f} {m['recall']:<12.4f} {m['f1']:<12.4f} {tstr:<15}", flush=True)

    # Per-entity-type F1
    print(f"\n  Per-Entity-Type F1:", flush=True)
    print(f"  {'Method':<30}", end="", flush=True)
    for et in entity_types:
        print(f" {et:<10}", end="", flush=True)
    print(flush=True)
    print(f"  {'-'*82}", flush=True)
    for name, _ in ordered:
        m = all_results[name]
        print(f"  {name:<30}", end="", flush=True)
        for et in entity_types:
            f1 = m.get("per_type", {}).get(et, {}).get("f1", 0)
            print(f" {f1:<10.4f}", end="", flush=True)
        print(flush=True)

    print("="*90 + "\n", flush=True)

    # Summary of BERT improvement
    if "BERT-CRF (CharTransformer)" in all_results and "BERT-CRF (bert-base-chinese)" in all_results:
        crf_off = all_results["BERT-CRF (CharTransformer)"]["f1"]
        crf_on = all_results["BERT-CRF (bert-base-chinese)"]["f1"]
        print(f"  BERT-CRF improvement (BERT vs CharTransformer): {crf_on - crf_off:+.4f} F1", flush=True)

    if "SBHTC (CharTransformer)" in all_results and "SBHTC (bert-base-chinese)" in all_results:
        sbhtc_off = all_results["SBHTC (CharTransformer)"]["f1"]
        sbhtc_on = all_results["SBHTC (bert-base-chinese)"]["f1"]
        print(f"  SBHTC improvement (BERT vs CharTransformer): {sbhtc_on - sbhtc_off:+.4f} F1", flush=True)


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


# =============================================================================
# Main
# =============================================================================
def main():
    import argparse
    parser = argparse.ArgumentParser(description="Chinese BERT Experiment on IMCS-V2 NER")
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--batch_size", type=int, default=16)
    parser.add_argument("--lr", type=float, default=2e-5)
    parser.add_argument("--bert_model", type=str, default="bert-base-chinese")
    parser.add_argument("--compare_offline", action="store_true",
                        help="Also run CharTransformer baselines for comparison")
    parser.add_argument("--skip_online", action="store_true",
                        help="Skip online BERT experiments (only run offline baselines)")
    args = parser.parse_args()

    DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
    print("="*60, flush=True)
    print("  Chinese BERT Experiment - IMCS-V2 NER", flush=True)
    print(f"  BERT model: {args.bert_model}", flush=True)
    print(f"  Epochs: {args.epochs}, Batch: {args.batch_size}, LR: {args.lr}", flush=True)
    print(f"  Device: {DEVICE}", flush=True)
    print("="*60, flush=True)

    train_samples, dev_samples, test_samples = load_data()

    all_results = {}

    # --- Try to download/use Chinese BERT ---
    bert_available = False
    if not args.skip_online:
        print("\n[1] Attempting to load Chinese BERT model...", flush=True)
        success, bert_path = try_download_bert_model(args.bert_model)
        if success:
            bert_available = True
            print(f"  ✓ Chinese BERT model ready: {bert_path}", flush=True)

            # Re-create dataloaders with BERT tokenizer for online experiments
            from transformers import BertTokenizer
            from data.dataset import get_dataloader
            data_dir = os.path.join(PROJECT_ROOT, "data")
            bert_tokenizer = BertTokenizer.from_pretrained(args.bert_model)

            train_loader_bert = get_dataloader(
                os.path.join(data_dir, "IMCS-V2_train.json"), bert_tokenizer,
                batch_size=args.batch_size, max_length=128
            )
            val_loader_bert = get_dataloader(
                os.path.join(data_dir, "IMCS-V2_dev.json"), bert_tokenizer,
                batch_size=args.batch_size, max_length=128, shuffle=False
            )
            test_loader_bert = get_dataloader(
                os.path.join(data_dir, "IMCS-V2_test.json"), bert_tokenizer,
                batch_size=args.batch_size, max_length=128, shuffle=False
            )

            # Run BERT-CRF (Chinese BERT)
            try:
                all_results["BERT-CRF (bert-base-chinese)"] = run_bert_crf_online(
                    train_loader_bert, val_loader_bert, test_loader_bert,
                    args.bert_model, DEVICE, args.epochs, args.lr
                )
            except Exception as e:
                print(f"  ✗ BERT-CRF failed: {e}", flush=True)

            # Run SBHTC (Chinese BERT)
            try:
                all_results["SBHTC (bert-base-chinese)"] = run_sbhtc_online(
                    train_loader_bert, val_loader_bert, test_loader_bert,
                    args.bert_model, DEVICE, args.epochs, args.lr
                )
            except Exception as e:
                print(f"  ✗ SBHTC (BERT) failed: {e}", flush=True)
        else:
            print("\n  ⚠ Chinese BERT unavailable. Running offline baselines only.", flush=True)

    # --- Offline baselines (CharTransformer) ---
    if args.compare_offline or not bert_available:
        print("\n[2] Running offline CharTransformer baselines...", flush=True)

        from models.embedding import SimpleTokenizer
        from data.dataset import get_dataloader
        data_dir = os.path.join(PROJECT_ROOT, "data")
        offline_tokenizer = SimpleTokenizer(max_length=128)

        train_loader_off = get_dataloader(
            os.path.join(data_dir, "IMCS-V2_train.json"), offline_tokenizer,
            batch_size=args.batch_size, max_length=128
        )
        val_loader_off = get_dataloader(
            os.path.join(data_dir, "IMCS-V2_dev.json"), offline_tokenizer,
            batch_size=args.batch_size, max_length=128, shuffle=False
        )
        test_loader_off = get_dataloader(
            os.path.join(data_dir, "IMCS-V2_test.json"), offline_tokenizer,
            batch_size=args.batch_size, max_length=128, shuffle=False
        )

        lr_offline = 1e-3  # Higher LR for offline model

        # Statistical Few-Shot
        all_results["Statistical-FewShot"] = run_statistical_fewshot(test_samples)

        # BERT-CRF offline
        all_results["BERT-CRF (CharTransformer)"] = run_bert_crf_offline(
            train_loader_off, val_loader_off, test_loader_off,
            DEVICE, args.epochs, lr_offline
        )

        # SBHTC offline
        all_results["SBHTC (CharTransformer)"] = run_sbhtc_offline(
            train_loader_off, val_loader_off, test_loader_off,
            DEVICE, args.epochs, lr_offline
        )

    # --- Comparison ---
    print_comparison(all_results, bert_available)

    # --- Save ---
    out_path = os.path.join(PROJECT_ROOT, "results", "chinese_bert_comparison.json")
    save_results(all_results, out_path)


if __name__ == "__main__":
    main()
