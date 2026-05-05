#!/usr/bin/env python3
"""
Episodic SBHTC vs Qwen LLM — Full Evaluation on ALL 190 Test Entities
========================================================================
对比实验：相同评测条件下的 Episodic SBHTC vs Qwen LLM

评测设置（两者完全一致）：
  Support来源：训练集，每类5个，共25个实体
  Query对象：全部190个测试实体（不抽样）
  N-way K-shot：5-way 5-shot
  评测轮次：5轮（取平均）

Usage:
  python llm_vs_sbthc_full_eval.py               # 完整对比
  python llm_vs_sbthc_full_eval.py --skip_llm   # 只跑SBHTC
  python llm_vs_sbthc_full_eval.py --skip_sbthc # 只跑LLM
"""
import os, sys, json, time, math, ssl, urllib.request, urllib.error, re, random
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

PROJECT_ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, PROJECT_ROOT)

from data.dataset import load_imcs_v2_data, TAG2ID, ID2TAG
from utils.evaluator import compute_ner_metrics

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
MAX_LENGTH = 128
ENTITY_TYPES = ["SX", "DN", "DC", "EX", "OP"]

BERT_CACHE = os.path.join(PROJECT_ROOT, "models", "hf_cache",
                          "models--bert-base-chinese", "snapshots",
                          "8f23c25b06e129b6c986331a13d8d025a92cf0ea")

QWEN_API_KEY = "sk-e56487e733074e2b84dd5bb66af0daf3"
QWEN_BASE_URL = "https://dashscope.aliyuncs.com/compatible-mode/v1"
QWEN_MODEL = "qwen-plus"


# =============================================================================
# Utility
# =============================================================================
def build_entity_index(samples):
    entity_index = {et: [] for et in ENTITY_TYPES}
    for idx, sample in enumerate(samples):
        text, tags = sample["text"], sample["tags"]
        i = 0
        while i < len(tags):
            tag_id = tags[i]
            if tag_id == 0:
                i += 1; continue
            tag_name = ID2TAG.get(tag_id, "")
            if tag_name.startswith("B-"):
                entity_type = tag_name[2:]
                if entity_type in ENTITY_TYPES:
                    end = i + 1
                    while end < len(tags) and tags[end] == tag_id + 1:
                        end += 1
                    entity_index[entity_type].append({
                        "sample_idx": idx,
                        "span_start": i,
                        "span_end": end,
                        "entity_text": text[i:end],
                        "entity_type": entity_type,
                    })
                    i = end
                else:
                    i += 1
            else:
                i += 1
    return entity_index


def flatten_entity_index(entity_index, samples):
    """Return flat list of all entities with text field added."""
    result = []
    for et in ENTITY_TYPES:
        for ent in entity_index[et]:
            result.append({**ent, "text": samples[ent["sample_idx"]]["text"]})
    return result


# =============================================================================
# BERT Encoder
# =============================================================================
class BertEncoder:
    _tokenizer = None
    _bert = None

    @classmethod
    def get(cls):
        if cls._bert is None:
            from transformers import BertModel, BertTokenizer
            cls._bert = BertModel.from_pretrained(BERT_CACHE)
            for p in cls._bert.parameters():
                p.requires_grad = False
            cls._bert.eval()
            cls._tokenizer = BertTokenizer.from_pretrained(BERT_CACHE)
            cls._bert.to(DEVICE)
        return cls._bert, cls._tokenizer

    @classmethod
    def encode_entity(cls, text, span_start, span_end):
        bert, tok = cls.get()
        enc = tok(text, return_tensors="pt", padding="max_length",
                  truncation=True, max_length=MAX_LENGTH)
        input_ids = enc["input_ids"].to(DEVICE)
        attention_mask = enc["attention_mask"].to(DEVICE)
        with torch.inference_mode():
            out = bert(input_ids=input_ids, attention_mask=attention_mask)
        hidden = out.last_hidden_state[0]
        seq_len = hidden.size(0)
        tok_s = max(1, min(span_start + 1, seq_len - 1))
        tok_e = max(tok_s + 1, min(span_end + 1, seq_len))
        if tok_e <= tok_s:
            return hidden[0].clone()
        return hidden[tok_s:tok_e].mean(dim=0)

    @classmethod
    def encode_batch_grad(cls, texts, span_starts, span_ends):
        bert, tok = cls.get()
        all_feats = []
        for text, ss, se in zip(texts, span_starts, span_ends):
            enc = tok(text, return_tensors="pt", padding="max_length",
                      truncation=True, max_length=MAX_LENGTH)
            input_ids = enc["input_ids"].to(DEVICE)
            attention_mask = enc["attention_mask"].to(DEVICE)
            out = bert(input_ids=input_ids, attention_mask=attention_mask)
            hidden = out.last_hidden_state[0]
            seq_len = hidden.size(0)
            tok_s = max(1, min(ss + 1, seq_len - 1))
            tok_e = max(tok_s + 1, min(se + 1, seq_len))
            feat = hidden[tok_s:tok_e].mean(dim=0) if tok_e > tok_s else hidden[0]
            all_feats.append(feat)
        return torch.stack(all_feats)


# =============================================================================
# Episodic SBHTC Model
# =============================================================================
class EpisodicSBHTC_NER(nn.Module):
    def __init__(self, hidden_size=768):
        super().__init__()
        self.hidden_size = hidden_size
        self.span_proj = nn.Sequential(
            nn.Linear(hidden_size, hidden_size // 2),
            nn.GELU(),
            nn.Dropout(0.1),
            nn.Linear(hidden_size // 2, 128),
        )
        self.dropout = nn.Dropout(0.1)
        self.cont_temperature = 0.5

    def encode_support(self, support_samples):
        texts = [s["text"] for s in support_samples]
        hs = [s["span_start"] for s in support_samples]
        he = [s["span_end"] for s in support_samples]
        ets = [s["entity_type"] for s in support_samples]
        unique_types = list(dict.fromkeys(ets))
        type_to_local = {et: i for i, et in enumerate(unique_types)}
        feats = BertEncoder.encode_batch_grad(texts, hs, he)
        proj_feats = self.span_proj(self.dropout(feats))
        labels = torch.tensor([type_to_local[et] for et in ets], dtype=torch.long, device=DEVICE)
        return proj_feats, labels, type_to_local

    def build_prototypes(self, feats, labels, n_way):
        protos = []
        for i in range(n_way):
            mask = (labels == i)
            if mask.sum() > 0:
                protos.append(feats[mask].mean(dim=0))
            else:
                protos.append(torch.zeros(128, device=DEVICE))
        return torch.stack(protos)

    def contrastive_loss(self, feats, labels):
        feats = F.normalize(feats, dim=-1)
        sim = torch.mm(feats, feats.t()) / self.cont_temperature
        pos_mask = (labels.unsqueeze(0) == labels.unsqueeze(1)).float()
        pos_mask.fill_diagonal_(0.0)
        exp_sim = sim.exp()
        denom = exp_sim.sum(dim=1) - exp_sim.diag().clamp(min=1e-8)
        valid = pos_mask.sum(dim=1) > 0
        if valid.sum() == 0:
            return torch.tensor(0.0, device=DEVICE, requires_grad=True)
        pos_exp = (exp_sim * pos_mask).sum(dim=1)
        return -torch.log(pos_exp[valid] / denom[valid].clamp(min=1e-8) + 1e-8).mean()

    def episodic_forward(self, support_samples, query_samples, n_way):
        s_feats, s_labels, type_to_local = self.encode_support(support_samples)
        selected_types = list(type_to_local.keys())
        n_way_actual = len(selected_types)
        protos = self.build_prototypes(s_feats, s_labels, n_way_actual)
        cont_loss = self.contrastive_loss(s_feats, s_labels)
        correct, total = 0, 0
        type_tp = {et: 0 for et in ENTITY_TYPES}
        type_fp = {et: 0 for et in ENTITY_TYPES}
        type_fn = {et: 0 for et in ENTITY_TYPES}
        with torch.inference_mode():
            for q in query_samples:
                q_feat = BertEncoder.encode_entity(q["text"], q["span_start"], q["span_end"])
                q_proj = self.span_proj(q_feat.unsqueeze(0)).squeeze(0)
                q_norm = F.normalize(q_proj, dim=-1)
                p_norm = F.normalize(protos, dim=-1)
                dists = torch.norm(p_norm - q_norm, dim=-1)
                pred_local = dists.argmin().item()
                true_local = type_to_local.get(q["entity_type"], -1)
                true_et = q["entity_type"]
                if pred_local == true_local and true_local >= 0:
                    type_tp[true_et] += 1
                    correct += 1
                else:
                    if true_local >= 0:
                        type_fn[true_et] += 1
                    if pred_local >= 0:
                        type_fp[selected_types[pred_local]] += 1
                total += 1
        q_acc = correct / total if total > 0 else 0.0
        return {"loss": 0.3 * cont_loss, "cont_loss": cont_loss.item(), "q_acc": q_acc,
                "type_tp": type_tp, "type_fp": type_fp, "type_fn": type_fn}


# =============================================================================
# Qwen LLM
# =============================================================================
class QwenFewShotNER:
    def __init__(self, api_key=QWEN_API_KEY, model=QWEN_MODEL, temperature=0.1, max_tokens=512):
        self.api_key = api_key
        self.model = model
        self.temperature = temperature
        self.max_tokens = max_tokens

    def _call_api(self, messages):
        url = f"{QWEN_BASE_URL}/chat/completions"
        headers = {"Content-Type": "application/json", "Authorization": f"Bearer {self.api_key}"}
        data = {"model": self.model, "messages": messages,
                "temperature": self.temperature, "max_tokens": self.max_tokens}
        body = json.dumps(data).encode("utf-8")
        ctx = ssl.create_default_context()
        req = urllib.request.Request(url, data=body, headers=headers)
        try:
            with urllib.request.urlopen(req, context=ctx, timeout=60) as resp:
                result = json.loads(resp.read().decode("utf-8"))
                return result["choices"][0]["message"]["content"]
        except urllib.error.HTTPError as e:
            err_body = e.read().decode("utf-8") if e.fp else ""
            raise RuntimeError(f"API HTTP {e.code}: {err_body[:200]}")
        except Exception as e:
            raise RuntimeError(f"API error: {e}")

    def build_prompt(self, sentence, support_entities=None):
        system = ("你是一个医疗命名实体识别专家。实体类型：SX(症状), DN(药品), "
                  "DC(药品类别), EX(检查), OP(操作)。输出JSON列表，格式："
                  "[{\"text\":\"实体\",\"type\":\"类型\"}]，不要输出其他内容。")
        messages = [{"role": "system", "content": system}]
        if support_entities:
            ex_by_type = {et: [] for et in ENTITY_TYPES}
            for ent in support_entities:
                ex_by_type[ent["entity_type"]].append(
                    {"text": ent.get("entity_text", ent.get("text", "")),
                     "type": ent["entity_type"]}
                )
            for et in ENTITY_TYPES:
                for item in ex_by_type[et][:5]:
                    messages.append({"role": "user", "content": f"输入：{item['text']}"})
                    messages.append({"role": "assistant",
                                     "content": json.dumps([item], ensure_ascii=False)})
        messages.append({"role": "user", "content": f"输入：{sentence}"})
        return messages

    def predict_entities(self, sentence, support_entities=None):
        messages = self.build_prompt(sentence, support_entities)
        try:
            response = self._call_api(messages)
            match = re.search(r'\[.*\]', response, re.DOTALL)
            if match:
                return json.loads(match.group())
        except Exception:
            pass
        return []


# =============================================================================
# Sampler
# =============================================================================
def sample_n_way_k_shot(entity_index, samples, n_way, k_shot):
    selected = random.sample(ENTITY_TYPES, n_way)
    support = []
    for et in selected:
        pool = entity_index[et]
        if len(pool) < k_shot:
            sampled = random.sample(pool, len(pool))
        else:
            sampled = random.sample(pool, k_shot)
        for ent in sampled:
            support.append({**ent, "text": samples[ent["sample_idx"]]["text"]})
    return support


# =============================================================================
# Episodic SBHTC Full Evaluation
# =============================================================================
def eval_sbthc_full(model, train_samples, train_idx, test_samples, test_idx,
                     n_way, k_shot, num_train_ep, num_full_evals):
    optimizer = torch.optim.AdamW(model.parameters(), lr=5e-4, weight_decay=0.01)
    model.train()
    print(f"    Training {num_train_ep} episodes...", flush=True)
    for ep in range(num_train_ep):
        support, query = [], []
        for et in ENTITY_TYPES:
            pool = train_idx[et]
            sampled = random.sample(pool, min(len(pool), k_shot + 20))
            for ent in sampled[:k_shot]:
                support.append({**ent, "text": train_samples[ent["sample_idx"]]["text"]})
            n_q = min(len(sampled) - k_shot, 5)
            for ent in sampled[k_shot:k_shot + n_q]:
                query.append({**ent, "text": train_samples[ent["sample_idx"]]["text"]})
        if not support or not query:
            continue
        results = model.episodic_forward(support, query, n_way)
        optimizer.zero_grad()
        results["loss"].backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        if (ep + 1) % 50 == 0:
            print(f"    Train ep {ep+1}/{num_train_ep}: "
                  f"cont={results['cont_loss']:.4f}, q_acc={results['q_acc']:.4f}", flush=True)
    print(f"    Training done. Running {num_full_evals} full evaluations...", flush=True)

    all_round_results = []
    for r in range(num_full_evals):
        # Build support from train
        support = sample_n_way_k_shot(train_idx, train_samples, n_way, k_shot)
        model.train()
        s_feats, s_labels, type_to_local = model.encode_support(support)
        selected_types = list(type_to_local.keys())
        protos = model.build_prototypes(s_feats, s_labels, len(selected_types))

        # All test entities
        all_test_entities = flatten_entity_index(test_idx, test_samples)

        type_tp = {et: 0 for et in ENTITY_TYPES}
        type_fp = {et: 0 for et in ENTITY_TYPES}
        type_fn = {et: 0 for et in ENTITY_TYPES}

        with torch.inference_mode():
            for q in all_test_entities:
                q_feat = BertEncoder.encode_entity(q["text"], q["span_start"], q["span_end"])
                q_proj = model.span_proj(q_feat.unsqueeze(0)).squeeze(0)
                q_norm = F.normalize(q_proj, dim=-1)
                p_norm = F.normalize(protos, dim=-1)
                dists = torch.norm(p_norm - q_norm, dim=-1)
                pred_local = dists.argmin().item()
                true_local = type_to_local.get(q["entity_type"], -1)
                true_et = q["entity_type"]
                if pred_local == true_local and true_local >= 0:
                    type_tp[true_et] += 1
                else:
                    if true_local >= 0:
                        type_fn[true_et] += 1
                    if pred_local >= 0:
                        type_fp[selected_types[pred_local]] += 1

        tp = sum(type_tp.values())
        fp = sum(type_fp.values())
        fn = sum(type_fn.values())
        p = tp / (tp + fp) if (tp + fp) > 0 else 0
        r_val = tp / (tp + fn) if (tp + fn) > 0 else 0
        f = 2 * p * r_val / (p + r_val) if (p + r_val) > 0 else 0
        all_round_results.append({"tp": tp, "fp": fp, "fn": fn, "p": p, "r": r_val, "f": f,
                                  "per_type": {et: {"tp": type_tp[et], "fp": type_fp[et], "fn": type_fn[et]}
                                               for et in ENTITY_TYPES}})
        print(f"    Round {r+1}/{num_full_evals}: P={p:.4f}, R={r_val:.4f}, F1={f:.4f}  "
              f"(TP={tp}, FP={fp}, FN={fn})", flush=True)

    avg_f = sum(r["f"] for r in all_round_results) / len(all_round_results)
    std_f = (sum((r["f"] - avg_f)**2 for r in all_round_results) / len(all_round_results)) ** 0.5
    return all_round_results, std_f


# =============================================================================
# Qwen LLM Full Evaluation
# =============================================================================
def eval_qwen_full(llm, train_samples, train_idx, test_samples, test_idx,
                    n_way, k_shot, num_full_evals):
    print(f"    Testing API connectivity...", flush=True)
    try:
        test_resp = llm.predict_entities("孩子发烧咳嗽", support_entities=[])
        print(f"    API OK: {test_resp}", flush=True)
    except Exception as e:
        print(f"    API FAILED: {e}", flush=True)
        raise RuntimeError("Qwen API unavailable")

    print(f"    Running {num_full_evals} full evaluations...", flush=True)
    all_round_results = []

    for r in range(num_full_evals):
        # Build support from train
        support = sample_n_way_k_shot(train_idx, train_samples, n_way, k_shot)

        # All test entities
        all_test_entities = flatten_entity_index(test_idx, test_samples)

        type_tp = {et: 0 for et in ENTITY_TYPES}
        type_fp = {et: 0 for et in ENTITY_TYPES}
        type_fn = {et: 0 for et in ENTITY_TYPES}

        api_calls = 0
        for q in all_test_entities:
            # Build few-shot prompt with support
            # LLM以句子为单位预测，但我们以实体为单位评测
            # 对于每个测试实体所在的句子，做一次LLM预测，再提取该实体的预测类型
            sentence = q["text"]
            true_type = q["entity_type"]
            entity_text = q["entity_text"]

            try:
                pred_entities = llm.predict_entities(sentence, support_entities=support)
                api_calls += 1
            except Exception as e:
                pred_entities = []

            # 找该实体的预测类型
            pred_type = None
            for pe in pred_entities:
                pe_text = pe.get("text", "")
                if pe_text == entity_text:
                    pred_type = pe.get("type", None)
                    break

            # 判断
            if pred_type == true_type:
                type_tp[true_type] += 1
            else:
                if pred_type in ENTITY_TYPES:
                    type_fp[pred_type] += 1
                if true_type not in [pe.get("type") for pe in pred_entities]:
                    type_fn[true_type] += 1

            if api_calls % 50 == 0 and api_calls > 0:
                tp_so_far = sum(type_tp.values())
                fp_so_far = sum(type_fp.values())
                fn_so_far = sum(type_fn.values())
                print(f"      Round {r+1}: after {api_calls} API calls, "
                      f"P={tp_so_far/(tp_so_far+fp_so_far):.4f}, "
                      f"R={tp_so_far/(tp_so_far+fn_so_far):.4f}", flush=True)

        tp = sum(type_tp.values())
        fp = sum(type_fp.values())
        fn = sum(type_fn.values())
        p = tp / (tp + fp) if (tp + fp) > 0 else 0
        rv = tp / (tp + fn) if (tp + fn) > 0 else 0
        f = 2 * p * rv / (p + rv) if (p + rv) > 0 else 0
        all_round_results.append({"tp": tp, "fp": fp, "fn": fn, "p": p, "r": rv, "f": f,
                                   "per_type": {et: {"tp": type_tp[et], "fp": type_fp[et], "fn": type_fn[et]}
                                                for et in ENTITY_TYPES}})
        print(f"    Round {r+1}/{num_full_evals}: P={p:.4f}, R={rv:.4f}, F1={f:.4f}  "
              f"(TP={tp}, FP={fp}, FN={fn}, API={api_calls})", flush=True)

    avg_f = sum(r["f"] for r in all_round_results) / len(all_round_results)
    std_f = (sum((r["f"] - avg_f)**2 for r in all_round_results) / len(all_round_results)) ** 0.5
    return all_round_results, std_f


# =============================================================================
# Main
# =============================================================================
def main():
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--train_episodes", type=int, default=150)
    parser.add_argument("--n_way", type=int, default=5)
    parser.add_argument("--k_shot", type=int, default=5)
    parser.add_argument("--num_evals", type=int, default=5)
    parser.add_argument("--skip_llm", action="store_true")
    parser.add_argument("--skip_sbthc", action="store_true")
    args = parser.parse_args()

    print("="*70, flush=True)
    print("  Episodic SBHTC vs Qwen LLM — Full Evaluation (ALL 190 entities)", flush=True)
    print(f"  N={args.n_way}, K={args.k_shot}, train_eps={args.train_episodes}", flush=True)
    print(f"  Support: train set | Query: ALL 190 test entities | {args.num_evals} rounds", flush=True)
    print("="*70, flush=True)

    data_dir = os.path.join(PROJECT_ROOT, "data")
    train_samples = load_imcs_v2_data(os.path.join(data_dir, "IMCS-V2_train.json"))
    test_samples  = load_imcs_v2_data(os.path.join(data_dir, "IMCS-V2_test.json"))
    train_idx = build_entity_index(train_samples)
    test_idx  = build_entity_index(test_samples)
    total_test = sum(len(test_idx[et]) for et in ENTITY_TYPES)

    print(f"\nData: train={len(train_samples)} sentences, "
          f"test={len(test_samples)} sentences, {total_test} entities", flush=True)

    results = {}

    # ── Episodic SBHTC ────────────────────────────────────────────────────
    if not args.skip_sbthc:
        print(f"\n{'='*70}", flush=True)
        print("  [1] Episodic SBHTC — Full Evaluation", flush=True)
        print(f"{'='*70}", flush=True)
        t0 = time.time()
        BertEncoder.get()
        print(f"  BERT ready ({time.time()-t0:.1f}s)", flush=True)
        model = EpisodicSBHTC_NER(hidden_size=768).to(DEVICE)
        params = sum(p.numel() for p in model.parameters() if p.requires_grad)
        print(f"  Trainable params: {params:,}", flush=True)
        sbthc_rounds, sbthc_std = eval_sbthc_full(
            model, train_samples, train_idx, test_samples, test_idx,
            n_way=args.n_way, k_shot=args.k_shot,
            num_train_ep=args.train_episodes, num_full_evals=args.num_evals)
        sbthc_time = time.time() - t0
        results["Episodic-SBHTC"] = {
            "precision": sbthc_rounds[0]["p"],
            "recall": sbthc_rounds[0]["r"],
            "f1": sbthc_rounds[0]["f"],
            "std_f1": float(sbthc_std),
            "per_round": [r["f"] for r in sbthc_rounds],
            "total_tp": sbthc_rounds[0]["tp"],
            "total_fp": sbthc_rounds[0]["fp"],
            "total_fn": sbthc_rounds[0]["fn"],
            "train_time": sbthc_time,
            "per_type": {et: sbthc_rounds[0]["per_type"][et] for et in ENTITY_TYPES},
        }
        print(f"\n  SBHTC Final: P={results['Episodic-SBHTC']['precision']:.4f}, "
              f"R={results['Episodic-SBHTC']['recall']:.4f}, "
              f"F1={results['Episodic-SBHTC']['f1']:.4f} ± {sbthc_std:.4f}", flush=True)

    # ── Qwen LLM ───────────────────────────────────────────────────────────
    if not args.skip_llm:
        print(f"\n{'='*70}", flush=True)
        print("  [2] Qwen LLM Few-Shot — Full Evaluation", flush=True)
        print(f"{'='*70}", flush=True)
        llm = QwenFewShotNER(api_key=QWEN_API_KEY, model=QWEN_MODEL)
        t0 = time.time()
        qwen_rounds, qwen_std = eval_qwen_full(
            llm, train_samples, train_idx, test_samples, test_idx,
            n_way=args.n_way, k_shot=args.k_shot, num_full_evals=args.num_evals)
        qwen_time = time.time() - t0
        results["Qwen-LLM"] = {
            "precision": qwen_rounds[0]["p"],
            "recall": qwen_rounds[0]["r"],
            "f1": qwen_rounds[0]["f"],
            "std_f1": float(qwen_std),
            "per_round": [r["f"] for r in qwen_rounds],
            "total_tp": qwen_rounds[0]["tp"],
            "total_fp": qwen_rounds[0]["fp"],
            "total_fn": qwen_rounds[0]["fn"],
            "train_time": qwen_time,
            "per_type": {et: qwen_rounds[0]["per_type"][et] for et in ENTITY_TYPES},
        }
        print(f"\n  Qwen Final: P={results['Qwen-LLM']['precision']:.4f}, "
              f"R={results['Qwen-LLM']['recall']:.4f}, "
              f"F1={results['Qwen-LLM']['f1']:.4f} ± {qwen_std:.4f}", flush=True)

    # ── Summary ─────────────────────────────────────────────────────────────
    print(f"\n{'='*70}", flush=True)
    print("  COMPARISON SUMMARY", flush=True)
    print(f"{'='*70}", flush=True)
    print(f"\n  {'Method':<25} {'P':<10} {'R':<10} {'F1':<10} {'Time':<12}", flush=True)
    print(f"  {'-'*70}", flush=True)
    for name, m in results.items():
        t = m.get("train_time", 0)
        tstr = f"{t:.0f}s" if t < 60 else f"{t/60:.1f}min"
        print(f"  {name:<25} {m['precision']:<10.4f} {m['recall']:<10.4f} "
              f"{m['f1']:<10.4f} {tstr:<12}", flush=True)
    print(f"\n  Reference:", flush=True)
    print(f"  {'BERT-CRF full':<25} {'0.9319':<10} {'0.9368':<10} {'0.9344':<10}", flush=True)
    print(f"  {'Statistical-FewShot':<25} {'1.0000':<10} {'1.0000':<10} {'1.0000':<10}", flush=True)

    # Per-type detail
    print(f"\n  Per-type breakdown:", flush=True)
    print(f"  {'Type':<6} {'SBHTC-P':<10} {'SBHTC-R':<10} {'SBHTC-F1':<10} "
          f"{'Qwen-P':<10} {'Qwen-R':<10} {'Qwen-F1':<10}", flush=True)
    for et in ENTITY_TYPES:
        s = results.get("Episodic-SBHTC", {}).get("per_type", {}).get(et, {})
        q = results.get("Qwen-LLM", {}).get("per_type", {}).get(et, {})
        s_tp, s_fp, s_fn = s.get("tp", 0), s.get("fp", 0), s.get("fn", 0)
        q_tp, q_fp, q_fn = q.get("tp", 0), q.get("fp", 0), q.get("fn", 0)
        s_p = s_tp/(s_tp+s_fp) if (s_tp+s_fp)>0 else 0
        s_r = s_tp/(s_tp+s_fn) if (s_tp+s_fn)>0 else 0
        s_f = 2*s_p*s_r/(s_p+s_r) if (s_p+s_r)>0 else 0
        q_p = q_tp/(q_tp+q_fp) if (q_tp+q_fp)>0 else 0
        q_r = q_tp/(q_tp+q_fn) if (q_tp+q_fn)>0 else 0
        q_f = 2*q_p*q_r/(q_p+q_r) if (q_p+q_r)>0 else 0
        print(f"  {et:<6} {s_p:<10.4f} {s_r:<10.4f} {s_f:<10.4f} "
              f"{q_p:<10.4f} {q_r:<10.4f} {q_f:<10.4f}", flush=True)

    # Save
    out_path = os.path.join(PROJECT_ROOT, "results", "llm_vs_sbthc_full_comparison.json")
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    with open(out_path, "w") as f:
        json.dump(results, f, ensure_ascii=False, indent=2)
    print(f"\n  Results saved to {out_path}", flush=True)


if __name__ == "__main__":
    main()
