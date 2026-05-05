"""
Statistical Few-Shot Baseline for IMCS-V2 NER
Train-informed entity dictionary with frequency-weighted matching.

Instead of a hardcoded mock dictionary, we build the entity dictionary
from training data and use it for rule-based prediction.
"""
import json
import os
from collections import defaultdict
from typing import List, Dict, Tuple


class StatisticalFewShotNER:
    """Statistical NER baseline using train-derived entity distributions.
    
    Key improvements over default mock:
    - Entity dictionary built from actual training data
    - Frequency-weighted entity type distributions
    - Substring matching with longest-first strategy to handle overlaps
    """

    def __init__(self, train_data_path: str = None):
        self.entity_dict = defaultdict(list)  # type -> [(entity_text, count), ...]
        self.type_counts = defaultdict(int)
        self.total_entities = 0
        
        if train_data_path:
            self._build_dict_from_data(train_data_path)

    def _build_dict_from_data(self, data_path: str):
        """Extract entities from training data to build entity dictionary."""
        with open(data_path, "r", encoding="utf-8") as f:
            raw_data = json.load(f)

        entity_freq = defaultdict(lambda: defaultdict(int))  # type -> text -> count

        for dialogue_id, dialogue in raw_data.items():
            if not isinstance(dialogue, dict):
                continue
            turns = dialogue.get("dialogue", [])
            for turn in turns:
                sentence = turn.get("sentence", "")
                bio_label = turn.get("BIO_label", "")
                if not sentence or not bio_label:
                    continue

                tags = bio_label.strip().split()
                chars = list(sentence)
                min_len = min(len(chars), len(tags))

                i = 0
                while i < min_len:
                    tag = tags[i]
                    if tag.startswith("B-"):
                        etype = tag[2:]
                        j = i + 1
                        entity_chars = [chars[i]]
                        while j < min_len and tags[j] == f"I-{etype}":
                            entity_chars.append(chars[j])
                            j += 1
                        entity_text = "".join(entity_chars)
                        entity_freq[etype][entity_text] += 1
                        i = j
                    else:
                        i += 1

        # Convert to sorted lists (most frequent first for each type)
        for etype in ["SX", "DN", "DC", "EX", "OP"]:
            items = sorted(entity_freq[etype].items(), key=lambda x: -x[1])
            self.entity_dict[etype] = items
            self.type_counts[etype] = sum(c for _, c in items)
            self.total_entities += self.type_counts[etype]

        print(f"[StatisticalFewShotNER] Built dict with {self.total_entities} entities:")
        for t in ["SX", "DN", "DC", "EX", "OP"]:
            print(f"  {t}: {self.type_counts[t]} unique entities")

    def predict(self, sentence: str) -> List[Dict]:
        """Predict entities using train-informed dictionary.
        
        Strategy: longest-match-first to avoid partial overlaps.
        """
        entities = []

        # Build sorted list: (entity_text, type, count)
        all_entities = []
        for etype in ["SX", "DN", "DC", "EX", "OP"]:
            for entity_text, count in self.entity_dict[etype]:
                all_entities.append((entity_text, etype, count))
        
        # Sort by length (longest first) to handle nested entities
        all_entities.sort(key=lambda x: len(x[0]), reverse=True)

        matched_spans = set()
        for entity_text, etype, count in all_entities:
            start = 0
            while True:
                idx = sentence.find(entity_text, start)
                if idx == -1:
                    break
                # Check for span overlap
                span = set(range(idx, idx + len(entity_text)))
                if not span & matched_spans:
                    entities.append({
                        "text": entity_text,
                        "type": etype,
                        "start": idx,
                        "end": idx + len(entity_text),
                        "confidence": min(count / 10.0, 1.0),  # Normalize confidence
                    })
                    matched_spans |= span
                start = idx + 1

        return entities

    def entities_to_bio(self, sentence: str, entities: List[Dict]) -> List[str]:
        """Convert entity predictions to BIO tag sequence."""
        from data.dataset import TAG2ID, ID2TAG

        tags = ["O"] * len(sentence)

        for ent in entities:
            text = ent.get("text", "")
            etype = ent.get("type", "")

            start = ent.get("start", sentence.find(text))
            if start == -1:
                continue
            end = start + len(text)

            for i in range(start, min(end, len(tags))):
                if i == start:
                    tags[i] = f"B-{etype}"
                else:
                    tags[i] = f"I-{etype}"

        return tags

    def evaluate_dataset(self, samples: List[Dict]) -> Dict:
        """Evaluate on dataset samples.

        Args:
            samples: List of dicts with 'text' and 'tags' (tag IDs)

        Returns:
            Metrics dict with precision, recall, f1
        """
        from data.dataset import TAG2ID

        all_preds = []
        all_labels = []

        for sample in samples:
            text = sample["text"]
            true_tags = sample["tags"]

            # Get predictions
            entities = self.predict(text)
            pred_bio = self.entities_to_bio(text, entities)
            pred_tag_ids = [TAG2ID.get(t, 0) for t in pred_bio]

            # Align lengths
            min_len = min(len(pred_tag_ids), len(true_tags))
            all_preds.append(pred_tag_ids[:min_len])
            all_labels.append(true_tags[:min_len])

        from utils.evaluator import compute_ner_metrics
        metrics = compute_ner_metrics(all_preds, all_labels)
        return metrics
