"""
IMCS-V2 NER Dataset Loader
Loads IMCS-V2 JSON data and converts to sentence-level NER samples.
"""
import json
import torch
from torch.utils.data import Dataset
from transformers import BertTokenizer
from typing import List, Dict, Tuple, Optional


# BIO tag set for IMCS-V2 NER
TAG2ID = {
    "O": 0,
    "B-SX": 1, "I-SX": 2,
    "B-DN": 3, "I-DN": 4,
    "B-DC": 5, "I-DC": 6,
    "B-EX": 7, "I-EX": 8,
    "B-OP": 9, "I-OP": 10,
}
ID2TAG = {v: k for k, v in TAG2ID.items()}
NUM_TAGS = len(TAG2ID)

# Entity type hierarchy for SBHTC
ENTITY_TYPES = ["SX", "DN", "DC", "EX", "OP"]

# Type hierarchy: groups by semantic similarity
TYPE_HIERARCHY = {
    "medical": ["SX", "EX", "OP"],
    "medication": ["DN", "DC"],
}


def load_imcs_v2_data(json_path: str) -> List[Dict]:
    """Load IMCS-V2 JSON and extract sentence-level NER samples.

    Returns list of dicts with keys: 'text', 'tags', 'dialogue_id', 'turn_id'
    """
    with open(json_path, "r", encoding="utf-8") as f:
        raw_data = json.load(f)

    samples = []
    for dialogue_id, dialogue in raw_data.items():
        if not isinstance(dialogue, dict):
            continue
        turns = dialogue.get("dialogue", [])
        for turn in turns:
            sentence = turn.get("sentence", "")
            bio_label = turn.get("BIO_label", "")
            if not sentence or not bio_label:
                continue

            # Parse BIO labels
            tags = bio_label.strip().split()
            chars = list(sentence)

            # Handle length mismatch (skip if too different)
            if abs(len(chars) - len(tags)) > 2:
                # Truncate to min length
                min_len = min(len(chars), len(tags))
                chars = chars[:min_len]
                tags = tags[:min_len]

            # Map unknown tags to O
            mapped_tags = [TAG2ID.get(t, 0) for t in tags]

            samples.append({
                "text": "".join(chars),
                "char_list": chars,
                "tags": mapped_tags,
                "tag_strs": tags,
                "dialogue_id": dialogue_id,
                "turn_id": turn.get("sentence_id", ""),
            })

    return samples


class NERDataset(Dataset):
    """PyTorch Dataset for NER with BERT tokenization."""

    def __init__(
        self,
        samples: List[Dict],
        tokenizer: BertTokenizer,
        max_length: int = 128,
    ):
        self.samples = samples
        self.tokenizer = tokenizer
        self.max_length = max_length

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        sample = self.samples[idx]
        chars = sample["char_list"]
        tags = sample["tags"]

        # Tokenize with character-level handling for Chinese
        # Use BERT wordpiece tokenizer on the full text
        text = sample["text"]
        encoding = self.tokenizer(
            text,
            max_length=self.max_length,
            padding="max_length",
            truncation=True,
            return_tensors="pt",
        )

        input_ids = encoding["input_ids"].squeeze(0)
        attention_mask = encoding["attention_mask"].squeeze(0)
        token_type_ids = encoding.get("token_type_ids", torch.zeros_like(input_ids)).squeeze(0)

        # Align tags with subword tokens
        # For Chinese BERT, each character is typically one token
        aligned_tags = self._align_tags(text, tags, input_ids)

        return {
            "input_ids": input_ids,
            "attention_mask": attention_mask,
            "token_type_ids": token_type_ids,
            "labels": torch.tensor(aligned_tags, dtype=torch.long),
            "text": text,
            "original_tags": tags,
        }

    def _align_tags(self, text, char_tags, input_ids):
        """Align character-level BIO tags with BERT subword tokens."""
        tokens = self.tokenizer.convert_ids_to_tokens(input_ids)
        aligned = []
        char_idx = 0

        for token in tokens:
            if token in ("[CLS]", "[SEP]", "[PAD]"):
                aligned.append(-100)  # Ignore in loss
            elif token.startswith("##"):
                # Subword continuation - use I- tag or O
                if char_idx > 0 and char_idx <= len(char_tags):
                    prev_tag = char_tags[char_idx - 1]
                    tag_name = ID2TAG.get(prev_tag, "O")
                    if tag_name.startswith("B-"):
                        etype = tag_name[2:]
                        aligned.append(TAG2ID.get(f"I-{etype}", 0))
                    else:
                        aligned.append(prev_tag)
                else:
                    aligned.append(0)
            else:
                if char_idx < len(char_tags):
                    aligned.append(char_tags[char_idx])
                    char_idx += 1
                else:
                    aligned.append(0)
                    char_idx += 1

        return aligned


def get_dataloader(json_path, tokenizer, batch_size=32, max_length=128, shuffle=True):
    """Create DataLoader from IMCS-V2 JSON file."""
    samples = load_imcs_v2_data(json_path)
    dataset = NERDataset(samples, tokenizer, max_length)

    from torch.utils.data import DataLoader

    def collate_fn(batch):
        return {
            "input_ids": torch.stack([b["input_ids"] for b in batch]),
            "attention_mask": torch.stack([b["attention_mask"] for b in batch]),
            "token_type_ids": torch.stack([b["token_type_ids"] for b in batch]),
            "labels": torch.stack([b["labels"] for b in batch]),
            "texts": [b["text"] for b in batch],
            "original_tags": [b["original_tags"] for b in batch],
        }

    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        collate_fn=collate_fn,
    )


if __name__ == "__main__":
    # Test data loading
    import os
    data_path = os.path.join(os.path.dirname(__file__), "IMCS-V2_train.json")
    if os.path.exists(data_path):
        samples = load_imcs_v2_data(data_path)
        print(f"Loaded {len(samples)} sentence-level samples")
        if samples:
            print(f"Sample: {samples[0]['text'][:50]}...")
            print(f"Tags: {samples[0]['tag_strs'][:20]}")
    else:
        print(f"Data file not found: {data_path}")
        print("Run generate_mock_data.py first to create test data.")
