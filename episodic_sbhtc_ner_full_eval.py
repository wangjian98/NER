#!/usr/bin/env python3
"""
Episodic SBHTC — Full Evaluation (No Episodic Sampling on Test)
================================================================
在 Episodic SBHTC 项目中：
  - 训练阶段：保持 Episodic Training（150 episodes，从训练集采样support/query）
  - 测试阶段：取消 episodic 抽样，对全部 test 实体直接评测
    → 与 full（全监督）方法使用完全相同的评测方式

对比实验：
  [1] Episodic-SBHTC (episodic test)  — 50 episodes 随机抽样评测
  [2] Episodic-SBHTC (full test)      — 全量190个实体直接评测

Usage:
  python episodic_sbhtc_ner_full_eval.py              # full comparison
  python episodic_sbhtc_ner_full_eval.py --skip_llm   # skip Qwen
  python episodic_sbhtc_ner_full_eval.py --train_episodes 150
"""
import os, sys, json, time, math, ssl, urllib.request, urllib.error, re, random
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import gc

PROJECT_ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, PROJECT_ROOT)

from data.dataset import load_imcs_v2_data, TAG2ID, ID2TAG, NUM_TAGS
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
    """Map entity_type -> list of entity mention dicts."""
    entity_index = {et: [] for et in ENTITY_TYPES}
    for idx, sample in enumerate(samples):
        text, tags = sample["text"], sample["tags"]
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


def flatten_entity_index(entity_index):
    """Return flat list of all entities from entity_index."""
    result = []
    for et in ENTITY_TYPES:
        result.extend(entity_index[et])
    return result


# =============================================================================
# BERT Encoder
# =============================================================================
class BertEncoder:
    """Thread-safe BERT encoder with cached tokenizer and frozen backbone."""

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
        """Mean-pool BERT tokens over character-level span [start, end)."""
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
        """Encode a batch with gradients (for training forward pass)."""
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
# Episodic SBHTC NER Model
# =============================================================================
class EpisodicSBHTC_NER(nn.Module):
    """
    End-to-end episodic NER with frozen BERT + trainable head.
    """

    def __init__(self, hidden_size=768):
        super().__init__()
        self.hidden_size = hidden_size
        self.span_proj = nn.Sequential(
            nn.Linear(hidden_size, hidden_size // 2),
            nn.GELU(),
            nn.Dropout(0.1),
            nn.Linear(hidden_size // 2, 128),
        )
        self.type_classifier = nn.Linear(128, len(ENTITY_TYPES))
        self.dropout = nn.Dropout(0.1)
        self.cont_temperature = 0.5

    def encode_support(self, support_samples):
        """Encode support entities, return (features, local_labels)."""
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
        """Build class prototypes from support features."""
        protos = []
        for i in range(n_way):
            mask = (labels == i)
            if mask.sum() > 0:
                protos.append(feats[mask].mean(dim=0))
            else:
                protos.append(torch.zeros(128, device=DEVICE))
        return torch.stack(protos)

    def contrastive_loss(self, feats, labels):
        """Instance-level supervised contrastive loss."""
        feats = F.normalize(feats, dim=-1)
        sim = torch.mm(feats, feats.t()) / self.cont_temperature
        n = feats.size(0)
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
        """One episodic forward pass."""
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
        total_loss = 0.3 * cont_loss
        return {
            "loss": total_loss,
            "cont_loss": cont_loss.item(),
            "q_acc": q_acc,
            "type_tp": type_tp,
            "type_fp": type_fp,
            "type_fn": type_fn,
        }


# =============================================================================
# Episodic Sampler
# =============================================================================
def sample_episode(entity_index, samples, n_way, k_shot):
    """Sample one N-way K-shot episode."""
    selected = random.sample(ENTITY_TYPES, n_way)
    support, query = [], []
    for et in selected:
        pool = entity_index[et]
        if len(pool) < k_shot + 1:
            continue
        sampled = random.sample(pool, min(len(pool), k_shot + 20))
        for ent in sampled[:k_shot]:
            support.append({**ent, "text": samples[ent["sample_idx"]]["text"]})
        n_q = min(len(sampled) - k_shot, 5)
        for ent in sampled[k_shot:k_shot + n_q]:
            query.append({**ent, "text": samples[ent["sample_idx"]]["text"]})
    return support, query


def sample_n_way_k_shot(entity_index, samples, n_way, k_shot):
    """Sample support entities for N-way K-shot (no query)."""
    selected = random.sample(ENTITY_TYPES, n_way)
    support = []
    for et in selected:
        pool = entity_index[et]
        if len(pool) < k_shot:
            continue
        sampled = random.sample(pool, k_shot)
        for ent in sampled:
            support.append({**ent, "text": samples[ent["sample_idx"]]["text"]})
    return support


# =============================================================================
# Qwen LLM Few-Shot NER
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
        data = {"model": self.model, "messages": messages, "temperature": self.temperature, "max_tokens": self.max_tokens}
        body = json.dumps(data).encode("utf-8")
        ctx = ssl.create_default_context()
        req = urllib.request.Request(url, data=body, headers=headers)
        try:
            with urllib.request.urlopen(req, context=ctx, timeout=30) as resp:
                result = json.loads(resp.read().decode("utf-8"))
                return result["choices"][0]["message"]["content"]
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
                    {"text": ent.get("entity_text", ent.get("text", "")), "type": ent["entity_type"]}
                )
            for et in ENTITY_TYPES:
                for item in ex_by_type[et][:2]:
                    messages.append({"role": "user", "content": f"输入：{item['text']}"})
                    messages.append({"role": "assistant", "content": json.dumps([item], ensure_ascii=False)})
        messages.append({"role": "user", "content": f"输入：{sentence}"})
        return messages

    def predict(self, sentence, support_entities=None):
        messages = self.build_prompt(sentence, support_entities)
        response = self._call_api(messages)
        try:
            match = re.search(r'\[.*\]', response, re.DOTALL)
            if match:
                return json.loads(match.group())
        except Exception:
            pass
        return []


# =============================================================================
# Evaluation Method A: Episodic Sampling (original, for comparison)
# =============================================================================
def episodic_evaluate_sbhtc(model, train_samples, train_entity_index,
                              test_samples, test_entity_index,
                              n_way, k_shot, num_train_ep, num_test_ep):
    """Train episodic SBHTC then evaluate with episodic sampling on test set."""
    optimizer = torch.optim.AdamW(model.parameters(), lr=5e-4, weight_decay=0.01)
    model.train()

    print(f"    Training {num_train_ep} episodes on train set...", flush=True)
    for ep in range(num_train_ep):
        support, query = sample_episode(train_entity_index, train_samples, n_way, k_shot)
        if not support or not query:
            continue
        results = model.episodic_forward(support, query, n_way)
        optimizer.zero_grad()
        results["loss"].backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        if (ep + 1) % 25 == 0:
            print(f"    Train ep {ep+1}/{num_train_ep}: "
                  f"cont={results['cont_loss']:.4f}, q_acc={results['q_acc']:.4f}", flush=True)

    # Test evaluation with episodic sampling (original method)
    print(f"    Evaluating on {num_test_ep} test episodes (episodic sampling)...", flush=True)
    model.eval()
    type_tp = {et: 0 for et in ENTITY_TYPES}
    type_fp = {et: 0 for et in ENTITY_TYPES}
    type_fn = {et: 0 for et in ENTITY_TYPES}

    for _ in range(num_test_ep):
        support, query = sample_episode(test_entity_index, test_samples, n_way, k_shot)
        if not query:
            continue
        model.train()
        s_feats, s_labels, type_to_local = model.encode_support(support)
        selected_types = list(type_to_local.keys())
        n_way_a = len(selected_types)
        protos = model.build_prototypes(s_feats, s_labels, n_way_a)

        with torch.inference_mode():
            for q in query:
                q_feat = BertEncoder.encode_entity(q["text"], q["span_start"], q["span_end"])
                q_proj = model.span_proj(q_feat.unsqueeze(0)).squeeze(0)
                q_norm = F.normalize(q_proj, dim=-1)
                p_norm = F.normalize(protos, dim=-1)
                dists = torch.norm(p_norm - q_norm, dim=-1)
                pred_local = dists.argmin().item()
                true_local = type_to_local.get(q["entity_type"], -1)
                if pred_local == true_local and true_local >= 0:
                    type_tp[q["entity_type"]] += 1
                else:
                    if true_local >= 0:
                        type_fn[q["entity_type"]] += 1
                    if pred_local >= 0:
                        type_fp[selected_types[pred_local]] += 1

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
        per_type[et] = {"precision": float(p), "recall": float(r), "f1": float(f)}

    return {
        "precision": float(prec), "recall": float(rec), "f1": float(f1),
        "total_tp": total_tp, "total_fp": total_fp, "total_fn": total_fn,
        "per_type": per_type,
        "mode": "episodic_sampling",
        "num_test_episodes": num_test_ep,
    }


# =============================================================================
# Evaluation Method B: Full Evaluation (no episodic sampling on test)
# =============================================================================
def full_evaluate_sbhtc(model,
                         train_samples, train_entity_index,
                         test_samples, test_entity_index,
                         n_way, k_shot, num_train_ep,
                         num_full_evals=5):
    """
    Episodic SBHTC with FULL evaluation on test set (no episodic sampling).

    训练：与原方法一致，150 episodes episodic training
    测试：取消 episodic 抽样，对 ALL 190个 test 实体直接评测

    评测流程：
      1. 训练阶段（150 episodes，episodic training）
      2. 测试阶段（多次full evaluation，取平均）：
         - 从训练集构建每类的 prototype（k_shot per type）
         - 对测试集全部190个实体逐一做 prototype 距离预测
         - 统计 TP / FP / FN → P / R / F1

    与 full（全监督）方法的对齐：
      ✓ 评测对象 = 全部测试实体（无随机抽样）
      ✓ 评测方式 = 逐实体 prototype 距离分类（与 full 一致）
      ✗ 训练方式 = Episodic Training（与 full 不同）

    num_full_evals: 支持集构建随机采样，取多次评测的平均
    """
    optimizer = torch.optim.AdamW(model.parameters(), lr=5e-4, weight_decay=0.01)
    model.train()

    print(f"    Training {num_train_ep} episodes on train set...", flush=True)
    for ep in range(num_train_ep):
        support, query = sample_episode(train_entity_index, train_samples, n_way, k_shot)
        if not support or not query:
            continue
        results = model.episodic_forward(support, query, n_way)
        optimizer.zero_grad()
        results["loss"].backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        if (ep + 1) % 25 == 0:
            print(f"    Train ep {ep+1}/{num_train_ep}: "
                  f"cont={results['cont_loss']:.4f}, q_acc={results['q_acc']:.4f}", flush=True)

    # ── Full Evaluation on ALL test entities (no episodic sampling) ──
    print(f"    Running {num_full_evals} full evaluations on ALL test entities...", flush=True)

    all_type_tp = {et: [] for et in ENTITY_TYPES}
    all_type_fp = {et: [] for et in ENTITY_TYPES}
    all_type_fn = {et: [] for et in ENTITY_TYPES}

    for eval_round in range(num_full_evals):
        # 构建支持集：从训练集每类随机选 k_shot 个实体构建 prototype
        support = []
        for et in ENTITY_TYPES:
            pool = train_entity_index[et]
            if len(pool) < k_shot:
                sampled = random.sample(pool, len(pool))
            else:
                sampled = random.sample(pool, k_shot)
            for ent in sampled:
                support.append({**ent, "text": train_samples[ent["sample_idx"]]["text"]})

        # 用 model.train() 来获得带梯度的编码（用于 prototype 构建）
        model.train()
        s_feats, s_labels, type_to_local = model.encode_support(support)
        selected_types = list(type_to_local.keys())
        n_way_actual = len(selected_types)
        protos = model.build_prototypes(s_feats, s_labels, n_way_actual)

        # 获取全部 test 实体的列表
        all_test_entities = []
        for et in ENTITY_TYPES:
            for ent in test_entity_index[et]:
                all_test_entities.append({
                    **ent,
                    "text": test_samples[ent["sample_idx"]]["text"],
                })

        # 全部 test 实体逐一预测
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

        # 记录本次评测结果
        for et in ENTITY_TYPES:
            all_type_tp[et].append(type_tp[et])
            all_type_fp[et].append(type_fp[et])
            all_type_fn[et].append(type_fn[et])

        tp_sum = sum(type_tp.values())
        fp_sum = sum(type_fp.values())
        fn_sum = sum(type_fn.values())
        p = tp_sum / (tp_sum + fp_sum) if (tp_sum + fp_sum) > 0 else 0
        r = tp_sum / (tp_sum + fn_sum) if (tp_sum + fn_sum) > 0 else 0
        f = 2 * p * r / (p + r) if (p + r) > 0 else 0
        print(f"      Round {eval_round+1}/{num_full_evals}: "
              f"P={p:.4f}, R={r:.4f}, F1={f:.4f}  "
              f"(TP={tp_sum}, FP={fp_sum}, FN={fn_sum})", flush=True)

    # 汇总多次评测结果
    total_tp_list = [sum(all_type_tp[et][r] for et in ENTITY_TYPES) for r in range(num_full_evals)]
    total_fp_list = [sum(all_type_fp[et][r] for et in ENTITY_TYPES) for r in range(num_full_evals)]
    total_fn_list = [sum(all_type_fn[et][r] for et in ENTITY_TYPES) for r in range(num_full_evals)]

    prec_list = [total_tp_list[r] / (total_tp_list[r] + total_fp_list[r])
                 if (total_tp_list[r] + total_fp_list[r]) > 0 else 0
                 for r in range(num_full_evals)]
    rec_list  = [total_tp_list[r] / (total_tp_list[r] + total_fn_list[r])
                 if (total_tp_list[r] + total_fn_list[r]) > 0 else 0
                 for r in range(num_full_evals)]
    f1_list   = [2 * prec_list[r] * rec_list[r] / (prec_list[r] + rec_list[r])
                 if (prec_list[r] + rec_list[r]) > 0 else 0
                 for r in range(num_full_evals)]

    # 取最后一次的 per-type 结果（中间轮次仅作参考）
    final_tp = all_type_tp  # dict[et] -> list of vals
    per_type = {}
    for et in ENTITY_TYPES:
        tp_vals = all_type_tp[et]
        fp_vals = all_type_fp[et]
        fn_vals = all_type_fn[et]
        avg_tp = sum(tp_vals) / len(tp_vals)
        avg_fp = sum(fp_vals) / len(fp_vals)
        avg_fn = sum(fn_vals) / len(fn_vals)
        p = avg_tp / (avg_tp + avg_fp) if (avg_tp + avg_fp) > 0 else 0
        r = avg_tp / (avg_tp + avg_fn) if (avg_tp + avg_fn) > 0 else 0
        f = 2 * p * r / (p + r) if (p + r) > 0 else 0
        per_type[et] = {"precision": float(p), "recall": float(r), "f1": float(f)}

    avg_prec = sum(prec_list) / len(prec_list)
    avg_rec  = sum(rec_list) / len(rec_list)
    avg_f1   = sum(f1_list) / len(f1_list)

    std_f1 = (sum((f - avg_f1)**2 for f in f1_list) / len(f1_list)) ** 0.5

    return {
        "precision": float(avg_prec),
        "recall":    float(avg_rec),
        "f1":        float(avg_f1),
        "std_f1":    float(std_f1),
        "per_round_f1": [float(f) for f in f1_list],
        "total_tp": float(sum(total_tp_list) / len(total_tp_list)),
        "total_fp": float(sum(total_fp_list) / len(total_fp_list)),
        "total_fn": float(sum(total_fn_list) / len(total_fn_list)),
        "per_type": per_type,
        "mode": "full_no_sampling",
        "num_full_evals": num_full_evals,
        "total_test_entities": sum(len(test_entity_index[et]) for et in ENTITY_TYPES),
    }


# =============================================================================
# PAC-Bayes Theory
# =============================================================================
def pac_bayes_bound(kl_div, n_episodes, delta=0.05):
    term = (kl_div + math.log(2 * math.sqrt(n_episodes) / delta)) / (2 * n_episodes)
    return math.sqrt(max(term, 0.0))


# =============================================================================
# Main
# =============================================================================
def main():
    import argparse
    parser = argparse.ArgumentParser(description="Episodic SBHTC vs Qwen — Full Evaluation (No Sampling)")
    parser.add_argument("--episodes", type=int, default=50, help="Test episodes (episodic mode)")
    parser.add_argument("--train_episodes", type=int, default=150, help="Train episodes")
    parser.add_argument("--n_way", type=int, default=5)
    parser.add_argument("--k_shot", type=int, default=5)
    parser.add_argument("--num_full_evals", type=int, default=5, help="Full eval repeats")
    parser.add_argument("--skip_llm", action="store_true", help="Skip Qwen API")
    parser.add_argument("--skip_episodic", action="store_true", help="Skip episodic eval")
    parser.add_argument("--skip_full", action="store_true", help="Skip full eval")
    args = parser.parse_args()

    print("="*65, flush=True)
    print("  Episodic SBHTC — Full Evaluation (No Episodic Sampling)", flush=True)
    print(f"  N={args.n_way}, K={args.k_shot}, train_eps={args.train_episodes}", flush=True)
    print(f"  Episodic test: {args.episodes} eps | Full test: {args.num_full_evals} evals × ALL entities", flush=True)
    print("="*65, flush=True)

    data_dir = os.path.join(PROJECT_ROOT, "data")
    train_samples = load_imcs_v2_data(os.path.join(data_dir, "IMCS-V2_train.json"))
    test_samples  = load_imcs_v2_data(os.path.join(data_dir, "IMCS-V2_test.json"))
    train_idx = build_entity_index(train_samples)
    test_idx  = build_entity_index(test_samples)

    total_test_entities = sum(len(test_idx[et]) for et in ENTITY_TYPES)

    print(f"\nData: train={len(train_samples)}, test={len(test_samples)}", flush=True)
    print(f"Test entity count: {total_test_entities} (ALL used in full eval)", flush=True)
    print("Entity counts (train):", flush=True)
    for et in ENTITY_TYPES:
        print(f"  {et}: {len(train_idx[et])} mentions  |  test: {len(test_idx[et])} mentions", flush=True)

    results = {}

    # ── Method A: Episodic Sampling (original, for reference) ─────────────
    if not args.skip_episodic:
        print(f"\n{'='*65}", flush=True)
        print("  [A] Episodic-SBHTC — Episodic Sampling Test (reference)", flush=True)
        print(f"  {args.episodes} episodes × ~{args.k_shot*args.n_way*5} queries = ~{args.episodes*args.k_shot*args.n_way*5} total", flush=True)
        print(f"{'='*65}", flush=True)

        print("  Loading BERT...", flush=True)
        t0 = time.time()
        BertEncoder.get()
        print(f"  BERT ready in {time.time()-t0:.1f}s", flush=True)

        model_a = EpisodicSBHTC_NER(hidden_size=768).to(DEVICE)
        total_params = sum(p.numel() for p in model_a.parameters() if p.requires_grad)
        print(f"  Trainable params: {total_params:,}", flush=True)

        t0 = time.time()
        m = episodic_evaluate_sbhtc(
            model_a,
            train_samples, train_idx,
            test_samples, test_idx,
            n_way=args.n_way, k_shot=args.k_shot,
            num_train_ep=args.train_episodes, num_test_ep=args.episodes,
        )
        m["train_time"] = time.time() - t0
        results["Episodic-SBHTC-A-sampling"] = m
        print(f"\n  [A] Episodic-SBHTC ({args.n_way}w{args.k_shot}s, {args.episodes} eps): "
              f"P={m['precision']:.4f}, R={m['recall']:.4f}, F1={m['f1']:.4f}  "
              f"({m['train_time']:.1f}s)", flush=True)
        for et in ENTITY_TYPES:
            em = m["per_type"][et]
            print(f"    {et}: P={em['precision']:.4f}, R={em['recall']:.4f}, F1={em['f1']:.4f}", flush=True)

    # ── Method B: Full Evaluation (no episodic sampling) ────────────────────
    if not args.skip_full:
        print(f"\n{'='*65}", flush=True)
        print("  [B] Episodic-SBHTC — Full Evaluation (NO Episodic Sampling)", flush=True)
        print(f"  Support from TRAIN | Query = ALL {total_test_entities} test entities", flush=True)
        print(f"{'='*65}", flush=True)

        print("  Loading BERT...", flush=True)
        t0 = time.time()
        BertEncoder.get()
        print(f"  BERT ready in {time.time()-t0:.1f}s", flush=True)

        model_b = EpisodicSBHTC_NER(hidden_size=768).to(DEVICE)
        total_params = sum(p.numel() for p in model_b.parameters() if p.requires_grad)
        print(f"  Trainable params: {total_params:,}", flush=True)

        t0 = time.time()
        m = full_evaluate_sbhtc(
            model_b,
            train_samples, train_idx,
            test_samples, test_idx,
            n_way=args.n_way, k_shot=args.k_shot,
            num_train_ep=args.train_episodes,
            num_full_evals=args.num_full_evals,
        )
        m["train_time"] = time.time() - t0
        results["Episodic-SBHTC-B-full"] = m
        print(f"\n  [B] Episodic-SBHTC Full Eval ({args.n_way}w{args.k_shot}s, {args.num_full_evals} evals): "
              f"P={m['precision']:.4f} ± {m.get('std_f1',0):.4f}, "
              f"R={m['recall']:.4f}, F1={m['f1']:.4f} ± {m.get('std_f1',0):.4f}", flush=True)
        print(f"  Per-round F1: {[f'{f:.4f}' for f in m['per_round_f1']]}", flush=True)
        for et in ENTITY_TYPES:
            em = m["per_type"][et]
            print(f"    {et}: P={em['precision']:.4f}, R={em['recall']:.4f}, F1={em['f1']:.4f}", flush=True)

    # ── Comparison Summary ─────────────────────────────────────────────────
    print(f"\n{'='*65}", flush=True)
    print("  COMPARISON SUMMARY", flush=True)
    print(f"{'='*65}")
    print(f"\n  {'Method':<40} {'P':<10} {'R':<10} {'F1':<10} {'Note'}", flush=True)
    print(f"  {'-'*80}", flush=True)
    for name, m in results.items():
        note = m.get("mode", "")
        if "episodic" in note:
            note = f"{m.get('num_test_episodes','')}eps, ~ep-sampled"
        else:
            note = f"{m.get('num_full_evals','')}evals, ALL={m.get('total_test_entities','')}"
        print(f"  {name:<40} {m['precision']:<10.4f} {m['recall']:<10.4f} {m['f1']:<10.4f} {note}", flush=True)

    print(f"\n  Reference (full-supervised baselines):", flush=True)
    print(f"  {'BERT-CRF full (bert-base-chinese)':<40} {'0.9319':<10} {'0.9368':<10} {'0.9344':<10}", flush=True)
    print(f"  {'Statistical-FewShot (dict)':<40} {'1.0000':<10} {'1.0000':<10} {'1.0000':<10}", flush=True)

    out_path = os.path.join(PROJECT_ROOT, "results", "episodic_sbhtc_full_vs_episodic.json")
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    serializable = {}
    for name, m in results.items():
        serializable[name] = {
            k: float(v) if isinstance(v, (int, float)) else v
            for k, v in m.items() if k not in ("per_type",)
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
