#!/usr/bin/env python3
"""诊断 SBHTC 和 Qwen 的错报/漏报实体"""
import os, sys, json, random, torch, torch.nn.functional as F, re, ssl, time
import urllib.request, urllib.error

sys.path.insert(0, os.path.dirname(__file__))
from data.dataset import load_imcs_v2_data, TAG2ID, ID2TAG
from llm_vs_sbthc_full_eval import (
    build_entity_index, flatten_entity_index, sample_n_way_k_shot,
    EpisodicSBHTC_NER, BertEncoder, QwenFewShotNER
)

ENTITY_TYPES = ['SX', 'DN', 'DC', 'EX', 'OP']
DEVICE = 'cuda' if torch.cuda.is_available() else 'cpu'
QWEN_API_KEY = "sk-e56487e733074e2b84dd5bb66af0daf3"

def flush_print(msg):
    print(msg, flush=True)

# Load data
train = load_imcs_v2_data('data/IMCS-V2_train.json')
test  = load_imcs_v2_data('data/IMCS-V2_test.json')
train_idx = build_entity_index(train)
test_idx  = build_entity_index(test)

random.seed(42)
torch.manual_seed(42)

# ── SBHTC ────────────────────────────────────────────────────────────────────
flush_print("Training SBHTC model...")
BertEncoder.get()
model = EpisodicSBHTC_NER(hidden_size=768).to(DEVICE)
optimizer = torch.optim.AdamW(model.parameters(), lr=5e-4, weight_decay=0.01)

for ep in range(150):
    support, query = [], []
    for et in ENTITY_TYPES:
        pool = train_idx[et]
        sampled = random.sample(pool, min(len(pool), 25))
        for ent in sampled[:5]:
            support.append({**ent, 'text': train[ent['sample_idx']]['text']})
        n_q = min(len(sampled) - 5, 5)
        for ent in sampled[5:5 + n_q]:
            query.append({**ent, 'text': train[ent['sample_idx']]['text']})
    if not support or not query:
        continue
    results = model.episodic_forward(support, query, 5)
    optimizer.zero_grad()
    results['loss'].backward()
    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
    optimizer.step()

flush_print("SBHTC trained.")

# Build prototypes
support = sample_n_way_k_shot(train_idx, train, n_way=5, k_shot=5)
model.train()
s_feats, s_labels, type_to_local = model.encode_support(support)
protos = model.build_prototypes(s_feats, s_labels, len(type_to_local))

all_test = flatten_entity_index(test_idx, test)

# SBHTC error analysis
flush_print("\n" + "="*80)
flush_print("SBHTC 错误实体分析")
flush_print("="*80)

sbthc_errors = []
with torch.inference_mode():
    for q in all_test:
        q_feat = BertEncoder.encode_entity(q['text'], q['span_start'], q['span_end'])
        q_proj = model.span_proj(q_feat.unsqueeze(0)).squeeze(0)
        q_norm = F.normalize(q_proj, dim=-1)
        p_norm = F.normalize(protos, dim=-1)
        dists = torch.norm(p_norm - q_norm, dim=-1)
        pred_local = dists.argmin().item()
        selected_types = list(type_to_local.keys())
        pred_type = selected_types[pred_local] if pred_local >= 0 else 'NONE'
        true_type = q['entity_type']
        if pred_type != true_type:
            span_text = q['text'][q['span_start']:q['span_end']]
            sbthc_errors.append({
                'entity': q['entity_text'],
                'true_type': true_type,
                'pred_type': pred_type,
                'sentence': q['text'],
                'span': [q['span_start'], q['span_end']],
                'span_text': span_text,
            })

flush_print(f"共 {len(sbthc_errors)} 个错误:\n")
for e in sbthc_errors:
    flush_print(f"  [SBHTC] Entity: '{e['entity']}'")
    flush_print(f"          True:   {e['true_type']}")
    flush_print(f"          Pred:   {e['pred_type']}")
    flush_print(f"          Sentence: {repr(e['sentence'])}")
    flush_print(f"          Span: [{e['span'][0]}:{e['span'][1]}] = '{e['span_text']}'")
    flush_print("")

# ── Qwen ─────────────────────────────────────────────────────────────────────
flush_print("\n" + "="*80)
flush_print("Qwen LLM 错误实体分析")
flush_print("="*80)

llm = QwenFewShotNER(api_key=QWEN_API_KEY, model="qwen-plus")

# Use same support as SBHTC (seed=42)
llm_support = support  # same sampled support

# Get predictions for all test sentences
test_sentences_seen = set()
qwen_results = {}  # sentence -> {true_entities, pred_entities}

for q in all_test:
    sentence = q['text']
    if sentence in test_sentences_seen:
        continue
    test_sentences_seen.add(sentence)
    
    true_entities = []
    for eq in all_test:
        if eq['text'] == sentence:
            true_entities.append({'text': eq['entity_text'], 'type': eq['entity_type']})
    
    try:
        pred_entities = llm.predict_entities(sentence, support_entities=llm_support)
    except Exception as ex:
        flush_print(f"API error for sentence: {ex}")
        pred_entities = []
    
    qwen_results[sentence] = {
        'true': true_entities,
        'pred': pred_entities
    }

# Analyze errors
flush_print("\n逐句分析 Qwen 的实体识别结果：\n")

qwen_errors = []
for sentence, res in qwen_results.items():
    true_by_text = {e['text']: e['type'] for e in res['true']}
    pred_by_text = {e['text']: e['type'] for e in res['pred'] if e.get('text')}
    
    all_entity_texts = set(true_by_text.keys()) | set(pred_by_text.keys())
    
    for etxt in all_entity_texts:
        true_t = true_by_text.get(etxt, None)
        pred_t = pred_by_text.get(etxt, None)
        
        if true_t and not pred_t:
            # FN: missed
            qwen_errors.append({
                'entity': etxt,
                'true_type': true_t,
                'pred_type': 'NONE',
                'sentence': sentence,
                'error': 'FN (漏报)'
            })
        elif pred_t and not true_t:
            # FP: wrong prediction
            qwen_errors.append({
                'entity': etxt,
                'true_type': true_t or '?',
                'pred_type': pred_t,
                'sentence': sentence,
                'error': 'FP (误报)'
            })
        elif pred_t and true_t and pred_t != true_t:
            # Type error
            qwen_errors.append({
                'entity': etxt,
                'true_type': true_t,
                'pred_type': pred_t,
                'sentence': sentence,
                'error': 'TYPE_ERR'
            })

flush_print(f"Qwen 共 {len(qwen_errors)} 个错误实体:\n")
for e in qwen_errors:
    flush_print(f"  [Qwen] Entity: '{e['entity']}'  [{e['error']}]")
    flush_print(f"          True:   {e['true_type']}")
    flush_print(f"          Pred:   {e['pred_type']}")
    flush_print(f"          Sentence: {repr(e['sentence'])}")
    flush_print("")

# Summary by type
flush_print("\n" + "="*80)
flush_print("按类型汇总")
flush_print("="*80)

flush_print("\nSBHTC 错误（按真实类型）：")
from collections import Counter
sbthc_counter = Counter(e['true_type'] for e in sbthc_errors)
for t, cnt in sbthc_counter.items():
    flush_print(f"  {t}: {cnt}个")

flush_print("\nQwen 错误（按真实类型）：")
qwen_counter = Counter(e['true_type'] for e in qwen_errors)
for t, cnt in qwen_counter.items():
    flush_print(f"  {t}: {cnt}个")

flush_print("\nDone.")
