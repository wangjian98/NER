#!/usr/bin/env python3
"""
Generate mock IMCS-V2 NER data for experiments.
Creates realistic Chinese medical dialogue data with BIO annotations.
"""
import json, random, os

# Entity templates
MEDICAL_TEMPLATES = {
    "SX": [  # Symptom
        "发烧", "咳嗽", "流鼻涕", "头痛", "腹泻", "呕吐", "鼻塞",
        "呼吸困难", "嗓子疼", "乏力", "食欲不振", "腹痛", "便秘",
        "皮疹", "咽痛", "胸闷", "心悸", "头晕", "恶心", "腹胀",
    ],
    "DN": [  # Drug Name
        "布洛芬", "头孢", "阿莫西林", "美林", "蒙脱石散", "妈咪爱",
        "双黄连", "小儿止咳糖浆", "999感冒灵", "维C银翘片", "阿奇霉素",
        "罗红霉素", "奥司他韦", "磷酸奥司他韦", "复方甘草片", "急支糖浆",
    ],
    "DC": [  # Drug Class
        "抗生素", "退烧药", "止咳药", "消炎药", "抗病毒药", "益生菌",
        "中成药", "感冒药", "止泻药", "化痰药", "平喘药", "抗过敏药",
    ],
    "EX": [  # Examination
        "血常规", "尿常规", "便常规", "胸片", "胸部X光", "超声检查",
        "肝功能检查", "肾功能检查", "血沉", "C反应蛋白", "流感抗原检测",
        "新冠核酸检测", "心电图", "腹部B超", "肺部CT",
    ],
    "OP": [  # Operation/Treatment
        "输液", "雾化", "接种", "灌肠", "穿刺", "手术", "理疗",
        "推拿", "针灸", "拔罐", "艾灸", "按摩", "热敷", "冷敷",
    ],
}

# Common non-entity words
NON_WORDS = [
    "孩子", "宝宝", "小孩", "小朋友", "我", "他", "她", "的", "了", "在",
    "是", "有", "和", "与", "或", "不", "没", "很", "都", "也", "就",
    "还", "要", "会", "能", "可以", "一下", "什么", "怎么", "多少",
    "几天", "多久", "为什么", "怎么样", "请问", "麻烦", "谢谢", "您好",
    "医生", "护士", "医院", "诊所", "药房", "药品", "药物", "这个",
    "那个", "这些", "那些", "现在", "今天", "昨天", "明天", "前天",
    "早上", "晚上", "中午", "刚才", "刚才", "一直", "有时候", "经常",
]

# Tag mapping
TAG2ID = {
    "O": 0, "B-SX": 1, "I-SX": 2, "B-DN": 3, "I-DN": 4,
    "B-DC": 5, "I-DC": 6, "B-EX": 7, "I-EX": 8, "B-OP": 9, "I-OP": 10,
}


def generate_entity_bio(text, entity_type, start_idx):
    """Generate BIO tags for an entity in text."""
    end_idx = start_idx + len(text)
    tags = ["O"] * (end_idx + 1)
    tags[start_idx] = f"B-{entity_type}"
    for i in range(start_idx + 1, end_idx):
        tags[i] = f"I-{entity_type}"
    return tags, end_idx


def generate_sentence(min_ents=1, max_ents=3):
    """Generate a single medical dialogue sentence with entities."""
    num_ents = random.randint(min_ents, max_ents)
    entity_types = random.sample(list(MEDICAL_TEMPLATES.keys()), min(num_ents, 5))

    # Build sentence with entities
    tokens = []
    entities_info = []

    # Start with non-entity word
    tokens.append(random.choice(NON_WORDS[:15]))
    tags = ["O"]

    for etype in entity_types:
        # Maybe add non-entity word
        if random.random() > 0.5 and len(tokens) < 20:
            tokens.append(random.choice(NON_WORDS))
            tags.append("O")

        # Add entity
        entity_text = random.choice(MEDICAL_TEMPLATES[etype])
        tokens.append(entity_text)
        start_idx = len("".join(tokens[:len(tokens)-1]))
        entities_info.append((etype, start_idx, entity_text))

        # Continue with non-entity
        if random.random() > 0.3 and len(tokens) < 22:
            tokens.append(random.choice(NON_WORDS))
            tags.append("O")

    sentence = "".join(tokens)

    # Generate full BIO labels
    bio_labels = ["O"] * len(sentence)
    for etype, start, text in entities_info:
        end = start + len(text)
        bio_labels[start] = f"B-{etype}"
        for i in range(start + 1, end):
            bio_labels[i] = f"I-{etype}"

    return sentence, " ".join(bio_labels), entities_info


def generate_dialogue(num_turns=None):
    """Generate a full dialogue with multiple turns."""
    if num_turns is None:
        num_turns = random.randint(3, 8)

    dialogue_id = f"mock_d{random.randint(10000, 99999)}"
    dialogue = {
        "dialogue_id": dialogue_id,
        "dialogue": []
    }

    speakers = ["doctor", "patient"]

    for turn_idx in range(num_turns):
        speaker = speakers[turn_idx % 2]
        num_ents = random.randint(1, 4) if speaker == "patient" else random.randint(0, 2)
        sentence, bio_label, entities = generate_sentence(min_ents=0, max_ents=num_ents)

        turn = {
            "sentence_id": f"t{turn_idx}",
            "speaker": speaker,
            "sentence": sentence,
            "BIO_label": bio_label,
            "entities": [{"text": text, "type": etype, "start": start}
                         for etype, start, text in entities]
        }
        dialogue["dialogue"].append(turn)

    return dialogue_id, dialogue


def generate_dataset(num_dialogues=200, output_dir=None):
    """Generate full dataset split."""
    if output_dir is None:
        output_dir = os.path.dirname(os.path.abspath(__file__))

    # Split: 60% train, 20% dev, 20% test
    num_total = num_dialogues
    num_train = int(num_total * 0.6)
    num_dev = int(num_total * 0.2)

    all_dialogues = {}
    for _ in range(num_total):
        did, dlg = generate_dialogue()
        all_dialogues[did] = dlg

    dids = list(all_dialogues.keys())
    random.shuffle(dids)

    splits = {
        "train": dids[:num_train],
        "dev": dids[num_train:num_train + num_dev],
        "test": dids[num_train + num_dev:],
    }

    for split_name, split_ids in splits.items():
        split_data = {did: all_dialogues[did] for did in split_ids}
        out_path = os.path.join(output_dir, f"IMCS-V2_{split_name.upper()}.json")
        with open(out_path, "w", encoding="utf-8") as f:
            json.dump(split_data, f, ensure_ascii=False, indent=2)
        print(f"  Generated {out_path} ({len(split_data)} dialogues)")

    return splits


def main():
    print("Generating IMCS-V2 mock NER dataset...", flush=True)
    output_dir = os.path.dirname(os.path.abspath(__file__))
    splits = generate_dataset(num_dialogues=200, output_dir=output_dir)

    # Print statistics
    for split, dids in splits.items():
        total_sents = sum(len(all_dialogues[d]["dialogue"]) for d in dids)
        print(f"  {split}: {len(dids)} dialogues, {total_sents} sentences")

    print("\nSample sentence:", flush=True)
    sample_dialogues = list(generate_dataset(num_dialogues=1, output_dir="/tmp").values())
    if sample_dialogues:
        first_turn = sample_dialogues[0]["dialogue"][0]
        print(f"  Text: {first_turn['sentence']}", flush=True)
        print(f"  BIO:  {first_turn['BIO_label']}", flush=True)


if __name__ == "__main__":
    main()
