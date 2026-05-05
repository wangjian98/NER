"""
Main Experiment Script for SBHTC vs Baselines on IMCS-V2 NER.

Usage:
    python run_experiment.py --method all --epochs 10 --batch_size 16
    python run_experiment.py --method bert_crf --epochs 5
    python run_experiment.py --method sbhtc --epochs 10
    python run_experiment.py --method llm_fewshot
    python run_experiment.py --method all --offline  # Use local Transformer instead of BERT
"""
import os
import sys
import json
import argparse
import time
import torch

# Add project root to path
PROJECT_ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, PROJECT_ROOT)

from data.dataset import load_imcs_v2_data, get_dataloader, TAG2ID, ID2TAG, NUM_TAGS
from utils.evaluator import compute_ner_metrics, print_metrics, compare_models


def get_device():
    return "cuda" if torch.cuda.is_available() else "cpu"


def get_tokenizer(args):
    """Get tokenizer - either BERT or simple char-level for offline mode."""
    if args.offline:
        from models.embedding import SimpleTokenizer
        return SimpleTokenizer(max_length=args.max_length)
    else:
        from transformers import BertTokenizer
        return BertTokenizer.from_pretrained(args.bert_model)


def load_data(data_dir):
    """Load train/dev/test data."""
    train_path = os.path.join(data_dir, "IMCS-V2_train.json")
    dev_path = os.path.join(data_dir, "IMCS-V2_dev.json")
    test_path = os.path.join(data_dir, "IMCS-V2_test.json")

    for path in [train_path, dev_path, test_path]:
        if not os.path.exists(path):
            print(f"Data not found: {path}")
            print("Generating mock data...")
            from data.generate_mock_data import main as gen_data
            gen_data()
            break

    train_samples = load_imcs_v2_data(train_path)
    dev_samples = load_imcs_v2_data(dev_path)
    test_samples = load_imcs_v2_data(test_path)

    print(f"Data loaded: train={len(train_samples)}, dev={len(dev_samples)}, test={len(test_samples)}")
    return train_samples, dev_samples, test_samples


def run_bert_crf(train_samples, dev_samples, test_samples, args):
    """Run BERT-CRF baseline experiment."""
    print("\n" + "="*60)
    print("  Running BERT-CRF Baseline")
    print("="*60)

    device = get_device()
    print(f"Device: {device}")

    tokenizer = get_tokenizer(args)

    train_loader = get_dataloader(
        os.path.join(args.data_dir, "IMCS-V2_train.json"),
        tokenizer, batch_size=args.batch_size, max_length=args.max_length,
    )
    val_loader = get_dataloader(
        os.path.join(args.data_dir, "IMCS-V2_dev.json"),
        tokenizer, batch_size=args.batch_size, max_length=args.max_length, shuffle=False,
    )
    test_loader = get_dataloader(
        os.path.join(args.data_dir, "IMCS-V2_test.json"),
        tokenizer, batch_size=args.batch_size, max_length=args.max_length, shuffle=False,
    )

    if args.offline:
        from models.embedding import CharTransformerEncoder
        from baselines.bert_crf import BertCRF

        encoder = CharTransformerEncoder(max_length=args.max_length)
        model = BertCRF(encoder=encoder, num_tags=NUM_TAGS)
    else:
        from baselines.bert_crf import BertCRF
        model = BertCRF(bert_model_name=args.bert_model, num_tags=NUM_TAGS)

    from baselines.bert_crf import BertCRFTrainer
    trainer = BertCRFTrainer(
        model=model,
        train_loader=train_loader,
        val_loader=val_loader,
        device=device,
        lr=args.lr if not args.offline else 1e-3,
    )

    start_time = time.time()
    history = trainer.train(
        num_epochs=args.epochs,
        eval_every=1,
        save_dir=os.path.join(args.output_dir, "checkpoints"),
    )
    train_time = time.time() - start_time

    # Evaluate on test set
    test_preds, test_labels, test_texts = trainer.evaluate_with_loader(test_loader)
    metrics = compute_ner_metrics(test_preds, test_labels)
    metrics["train_time"] = train_time

    print_metrics(metrics, "BERT-CRF")
    return metrics, history


def run_sbhtc(train_samples, dev_samples, test_samples, args):
    """Run SBHTC experiment."""
    print("\n" + "="*60)
    print("  Running SBHTC (Semantic Boundary-aware + Hierarchical Type-constrained)")
    print("="*60)

    device = get_device()
    print(f"Device: {device}")

    tokenizer = get_tokenizer(args)

    train_loader = get_dataloader(
        os.path.join(args.data_dir, "IMCS-V2_train.json"),
        tokenizer, batch_size=args.batch_size, max_length=args.max_length,
    )
    val_loader = get_dataloader(
        os.path.join(args.data_dir, "IMCS-V2_dev.json"),
        tokenizer, batch_size=args.batch_size, max_length=args.max_length, shuffle=False,
    )
    test_loader = get_dataloader(
        os.path.join(args.data_dir, "IMCS-V2_test.json"),
        tokenizer, batch_size=args.batch_size, max_length=args.max_length, shuffle=False,
    )

    if args.offline:
        from models.embedding import CharTransformerEncoder
        from models.sbhtc import SBHTCModel

        encoder = CharTransformerEncoder(max_length=args.max_length)
        hidden_size = 256

        # Create model instance without calling __init__ (avoids BERT download)
        model = SBHTCModel.__new__(SBHTCModel)
        # Set up nn.Module infrastructure manually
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

        # Set CharTransformerEncoder as the encoder (replaces BERT)
        model.bert = encoder
        from models.sbhtc import BoundaryDetector, HierarchicalTypeClassifier, NegativeSampleInjector
        model.boundary_detector = BoundaryDetector(hidden_size)
        model.type_classifier = HierarchicalTypeClassifier(hidden_size)
        model.neg_injector = NegativeSampleInjector(hidden_size)
        model.tag_proj = torch.nn.Sequential(
            torch.nn.Linear(hidden_size, hidden_size // 2),
            torch.nn.GELU(),
            torch.nn.Dropout(0.1),
            torch.nn.Linear(hidden_size // 2, NUM_TAGS),
        )
        from torchcrf import CRF
        model.crf = CRF(NUM_TAGS, batch_first=True)
        model.dropout = torch.nn.Dropout(0.1)
    else:
        from models.sbhtc import SBHTCModel
        model = SBHTCModel(bert_model_name=args.bert_model, num_tags=NUM_TAGS)

    from models.sbhtc import SBHTCTrainer
    trainer = SBHTCTrainer(
        model=model,
        train_loader=train_loader,
        val_loader=val_loader,
        device=device,
        lr=args.lr if not args.offline else 1e-3,
    )

    start_time = time.time()
    history = trainer.train(
        num_epochs=args.epochs,
        eval_every=2,
        save_dir=os.path.join(args.output_dir, "checkpoints"),
    )
    train_time = time.time() - start_time

    # Evaluate on test set
    test_preds, test_labels, test_texts = trainer.evaluate_with_loader(test_loader)
    metrics = compute_ner_metrics(test_preds, test_labels)
    metrics["train_time"] = train_time

    print_metrics(metrics, "SBHTC")
    return metrics, history


def run_llm_fewshot(train_samples, dev_samples, test_samples, args):
    """Run LLM few-shot baseline."""
    print("\n" + "="*60)
    print("  Running LLM Few-Shot Baseline")
    print("="*60)

    from baselines.llm_fewshot import LLMFewShotNER

    llm = LLMFewShotNER(
        api_type=args.llm_api_type,
        api_key=args.llm_api_key,
        model_name=args.llm_model,
    )

    start_time = time.time()
    metrics = llm.evaluate_dataset(test_samples)
    metrics["train_time"] = time.time() - start_time

    print_metrics(metrics, f"LLM-FewShot ({args.llm_api_type})")
    return metrics, []


def run_statistical_fewshot(train_samples, dev_samples, test_samples, args):
    """Run statistical few-shot baseline (train-informed entity dictionary)."""
    print("\n" + "="*60)
    print("  Running Statistical Few-Shot Baseline (Train-Informed)")
    print("="*60)

    from baselines.llm_fewshot_statistical import StatisticalFewShotNER

    train_path = os.path.join(args.data_dir, "IMCS-V2_train.json")
    stat_ner = StatisticalFewShotNER(train_data_path=train_path)

    start_time = time.time()
    metrics = stat_ner.evaluate_dataset(test_samples)
    metrics["train_time"] = time.time() - start_time

    print_metrics(metrics, "Statistical-FewShot")
    return metrics, []


def main():
    parser = argparse.ArgumentParser(description="SBHTC NER Experiment on IMCS-V2")

    # Data args
    parser.add_argument("--data_dir", type=str, default=os.path.join(PROJECT_ROOT, "data"))
    parser.add_argument("--output_dir", type=str, default=os.path.join(PROJECT_ROOT, "results"))

    # Model args
    parser.add_argument("--bert_model", type=str, default="bert-base-chinese")
    parser.add_argument("--max_length", type=int, default=128)
    parser.add_argument("--batch_size", type=int, default=16)
    parser.add_argument("--lr", type=float, default=2e-5)
    parser.add_argument("--epochs", type=int, default=10)

    # Method selection
    parser.add_argument("--method", type=str, default="all",
                        choices=["all", "bert_crf", "sbhtc", "llm_fewshot", "statistical_fewshot"])

    # Offline mode
    parser.add_argument("--offline", action="store_true",
                        help="Use local Transformer encoder instead of BERT (no network needed)")

    # LLM args
    parser.add_argument("--llm_api_type", type=str, default="mock",
                        choices=["mock", "openai", "ernie"])
    parser.add_argument("--llm_api_key", type=str, default="")
    parser.add_argument("--llm_model", type=str, default="gpt-3.5-turbo")

    args = parser.parse_args()
    os.makedirs(args.output_dir, exist_ok=True)

    print("="*60)
    print("  SBHTC Experiment - IMCS-V2 NER")
    print(f"  Encoder: {'CharTransformer (offline)' if args.offline else args.bert_model}")
    print(f"  Epochs: {args.epochs}, Batch: {args.batch_size}")
    print(f"  Method: {args.method}")
    print(f"  Device: {get_device()}")
    print("="*60)

    train_samples, dev_samples, test_samples = load_data(args.data_dir)

    all_results = {}
    all_histories = {}

    methods_to_run = ["bert_crf", "sbhtc", "statistical_fewshot"] if args.method == "all" else [args.method]

    for method in methods_to_run:
        if method == "bert_crf":
            metrics, history = run_bert_crf(train_samples, dev_samples, test_samples, args)
            all_results["BERT-CRF"] = metrics
            all_histories["BERT-CRF"] = history

        elif method == "sbhtc":
            metrics, history = run_sbhtc(train_samples, dev_samples, test_samples, args)
            all_results["SBHTC"] = metrics
            all_histories["SBHTC"] = history

        elif method == "llm_fewshot":
            metrics, history = run_llm_fewshot(train_samples, dev_samples, test_samples, args)
            all_results["LLM-FewShot"] = metrics

        elif method == "statistical_fewshot":
            metrics, history = run_statistical_fewshot(train_samples, dev_samples, test_samples, args)
            all_results["Statistical-FewShot"] = metrics

    if len(all_results) > 1:
        compare_models(all_results)

    # Save results
    results_path = os.path.join(args.output_dir, "experiment_results.json")
    serializable_results = {}
    for model_name, metrics in all_results.items():
        serializable_results[model_name] = {
            k: float(v) if isinstance(v, (int, float)) else str(v)
            for k, v in metrics.items()
            if k != "per_type"
        }
        if "per_type" in metrics:
            serializable_results[model_name]["per_type"] = {
                etype: {kk: float(vv) for kk, vv in emetrics.items()}
                for etype, emetrics in metrics["per_type"].items()
            }

    with open(results_path, "w", encoding="utf-8") as f:
        json.dump(serializable_results, f, ensure_ascii=False, indent=2)
    print(f"\nResults saved to {results_path}")

    # Print training histories
    for model_name, history in all_histories.items():
        if history:
            print(f"\n{model_name} Training History:")
            for entry in history:
                print(f"  Epoch {entry.get('epoch', '?')}: loss={entry.get('train_loss', 0):.4f}, "
                      f"P={entry.get('precision', 0):.4f}, R={entry.get('recall', 0):.4f}, "
                      f"F1={entry.get('f1', 0):.4f}")


if __name__ == "__main__":
    main()
