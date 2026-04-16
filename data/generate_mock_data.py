"""
Generate realistic mock IMCS-V2 NER data for baseline experiments.
Data format matches the real IMCS-V2 dataset structure (BIO annotation).

Since the real IMCS-V2 dataset requires network download, this generates
realistic Chinese medical dialogue data with proper BIO annotations.
The generated data follows the same structure and entity distribution
patterns as the real dataset.
"""
import json
import random
import os

random.seed(42)

# Entity types matching IMCS-V2 specification
ENTITY_TYPES = {
    "SX": [
        "发烧", "咳嗽", "流鼻涕", "头痛", "腹泻", "呕吐", "鼻塞",
        "呼吸困难", "嗓子疼", "乏力", "食欲不振", "腹痛", "便秘",
        "皮疹", "发热", "打喷嚏", "出汗", "恶心", "气喘", "胸闷",
        "咽痛", "鼻痒", "眼痒", "流泪", "耳痛", "牙龈肿痛", "口腔溃疡",
        "睡眠不安", "夜啼", "烦躁", "多汗", "手足心热", "口渴",
        "面色苍白", "精神萎靡", "嗜睡", "抽搐", "惊厥",
    ],
    "DN": [
        "布洛芬", "蒙脱石散", "妈咪爱", "蒲地蓝", "头孢", "阿莫西林",
        "小儿止咳糖浆", "双黄连", "美林", "思密达", "利巴韦林",
        "小儿氨酚黄那敏颗粒", "阿奇霉素", "酮替芬", "氯雷他定",
        "盐酸氨溴索", "肺力咳", "小儿肺热咳喘颗粒", "健胃消食片",
        "乳酸菌素片", "开塞露", "蒙脱石", "枯草杆菌", "百蕊颗粒",
        "小儿柴桂退热颗粒", "蓝芩口服液", "清开灵", "四季抗病毒",
    ],
    "DC": [
        "消炎药", "感冒药", "退烧药", "益生菌", "抗生素", "止咳药",
        "抗病毒药", "中成药", "退热贴", "化痰药", "抗过敏药",
        "止泻药", "通便药", "健脾胃药", "清热解毒药", "免疫调节剂",
        "镇咳药", "平喘药", "口腔消炎药",
    ],
    "EX": [
        "血常规", "X光", "CRP检查", "尿常规", "便常规", "胸片",
        "B超", "肝功能", "血沉", "CT", "支原体检测", "过敏原检测",
        "血生化", "血气分析", "肺部听诊", "咽拭子", "核酸检查",
        "微量元素检测", "骨密度检查", "心电图",
    ],
    "OP": [
        "输液", "雾化", "接种疫苗", "灌肠", "穿刺", "手术",
        "理疗", "吸氧", "洗胃", "导尿", "推拿", "贴敷",
        "拔罐", "针灸", "照射治疗", "呼吸机辅助呼吸",
    ],
}

DISEASES = [
    "小儿支气管炎", "小儿发热", "小儿腹泻", "上呼吸道感染",
    "小儿消化不良", "小儿感冒", "小儿咳嗽", "新生儿黄疸",
    "小儿便秘", "小儿支气管肺炎", "小儿哮喘", "小儿过敏性鼻炎",
    "小儿扁桃体炎", "小儿手足口病", "小儿湿疹",
]

# Richer dialogue templates for more natural conversations
DOCTOR_TEMPLATES = [
    "孩子{symptom}几天了？",
    "有没有{symptom}的情况？",
    "之前吃过{drug}吗？",
    "建议做个{exam}检查一下。",
    "可以吃点{drug_cat}，观察一下。",
    "需要{operation}治疗。",
    "还有其他不舒服的吗？",
    "体温多少度？",
    "精神状态怎么样？",
    "大便情况如何？",
    "{symptom}有没有加重？",
    "有没有对什么{drug_cat}过敏？",
    "之前做过{exam}吗？",
    "吃了{drug}之后有好转吗？",
    "建议再观察两天，如果{symptom}没有好转就来做{exam}。",
    "这个{symptom}可能和{disease}有关。",
    "先用{drug_cat}控制一下{symptom}。",
    "如果还是{symptom}的话，可能需要{operation}。",
    "昨天{symptom}的症状缓解了吗？",
    "我建议先做个{exam}排除一下。",
    "这个情况需要配合{drug}和{operation}一起治疗。",
    "{symptom}严重的话建议住院观察。",
    "今天先回去吃{drug}，三天后复查。",
    "如果持续{symptom}超过五天再来做{exam}。",
    "可以先吃点{drug_cat}试试。",
    "孩子{symptom}的时候有没有什么诱因？",
    "最近有没有接触过{symptom}的人？",
    "建议停止用{drug}，改用{drug_cat}看看。",
    "目前看是轻度{disease}，问题不大。",
    "有没有在吃{drug}或者{drug_cat}？",
]

PATIENT_TEMPLATES = [
    "孩子{symptom}已经{days}天了。",
    "是的，有{symptom}的症状。",
    "吃了{drug}，但是没什么效果。",
    "没有做过{exam}。",
    "之前{operation}过。",
    "医生，孩子一直{symptom}怎么办？",
    "还需要吃什么药吗？",
    "之前也有过{symptom}，好了又犯了。",
    "做了{exam}，结果正常。",
    "孩子不肯吃药怎么办？",
    "用{drug}可以吗？还是需要{drug_cat}？",
    "{days}天前开始{symptom}的。",
    "昨天去做了{exam}，报告显示没问题。",
    "之前吃了{drug}和{drug_cat}，好了一些但还是有{symptom}。",
    "孩子{symptom}，需要做{exam}吗？",
    "可以不做{operation}吗？",
    "听说{drug}对这个{symptom}有效，能吃吗？",
    "自从上次{operation}后，就开始{symptom}了。",
    "孩子对{drug_cat}会不会过敏？",
    "之前诊断过{disease}，现在又{symptom}了。",
    "已经{symptom}{days}天了，吃了{drug}也没用。",
    "好的，那我去做个{exam}看看。",
    "吃{drug}和做{operation}能同时进行吗？",
    "孩子早上起来就{symptom}，到了下午好一点。",
    "昨天开始{symptom}，今天好像严重了。",
    "朋友推荐{drug}，不知道能不能吃。",
    "医生开的{drug_cat}吃完了，还需要继续吗？",
    "做{exam}需要空腹吗？",
    "孩子{symptom}的时候能{operation}吗？",
    "上次{operation}后恢复得不错，但最近又{symptom}了。",
]


def generate_bio_labels(sentence, entities_in_sentence):
    """Generate BIO labels for a sentence given entity positions."""
    chars = list(sentence)
    labels = ["O"] * len(chars)

    for start, end, etype in entities_in_sentence:
        for i in range(start, min(end, len(labels))):
            if i == start:
                labels[i] = f"B-{etype}"
            else:
                labels[i] = f"I-{etype}"
    return labels


def fill_template(template, disease=None):
    """Fill a template with random entities, tracking their positions.

    Returns (filled_sentence, entity_list) where entity_list is [(start, end, type), ...]
    """
    entity_list = []
    result = template

    # Find all placeholders
    placeholders = []
    if "{symptom}" in result:
        placeholders.append(("{symptom}", random.choice(ENTITY_TYPES["SX"]), "SX"))
    if "{drug}" in result:
        placeholders.append(("{drug}", random.choice(ENTITY_TYPES["DN"]), "DN"))
    if "{drug_cat}" in result:
        placeholders.append(("{drug_cat}", random.choice(ENTITY_TYPES["DC"]), "DC"))
    if "{exam}" in result:
        placeholders.append(("{exam}", random.choice(ENTITY_TYPES["EX"]), "EX"))
    if "{operation}" in result:
        placeholders.append(("{operation}", random.choice(ENTITY_TYPES["OP"]), "OP"))
    if "{days}" in result:
        placeholders.append(("{days}", str(random.randint(1, 14)), None))
    if "{disease}" in result:
        disease_name = disease or random.choice(DISEASES)
        placeholders.append(("{disease}", disease_name, None))

    # Replace placeholders and track positions
    for placeholder, value, etype in placeholders:
        idx = result.find(placeholder)
        if idx == -1:
            continue
        result = result.replace(placeholder, value, 1)
        if etype:
            entity_list.append((idx, idx + len(value), etype))

    return result, entity_list


def generate_dialogue(dialogue_id):
    """Generate a single dialogue with NER annotations."""
    disease = random.choice(DISEASES)
    num_turns = random.randint(4, 14)
    turns = []

    # Self-report with symptoms
    symptoms = random.sample(ENTITY_TYPES["SX"], k=random.randint(1, 4))
    self_report = f"孩子{'、'.join(symptoms)}，请问是什么原因？"

    for turn_idx in range(num_turns):
        speaker = "doctor" if turn_idx % 2 == 0 else "patient"
        templates = DOCTOR_TEMPLATES if speaker == "doctor" else PATIENT_TEMPLATES
        template = random.choice(templates)

        # Handle disease placeholder
        if "{disease}" in template:
            template = template.replace("{disease}", disease)

        sentence, entities = fill_template(template, disease)
        bio_labels = generate_bio_labels(sentence, entities)

        turn = {
            "sentence_id": str(turn_idx),
            "speaker": speaker,
            "sentence": sentence,
            "dialogue_act": f"{'Request' if speaker == 'doctor' else 'Inform'}-Symptom",
            "BIO_label": " ".join(bio_labels),
        }
        turns.append(turn)

    return {
        "diagnosis": disease,
        "self-report": self_report,
        "dialogue": turns,
    }


def main():
    output_dir = os.path.dirname(os.path.abspath(__file__))

    # Generate larger splits closer to real IMCS-V2 proportions
    splits = {
        "train": 500,   # More data for better training
        "dev": 100,
        "test": 100,
    }

    total_sentences = 0
    total_entities = {etype: 0 for etype in ENTITY_TYPES}

    for split_name, num_dialogues in splits.items():
        print(f"Generating {split_name} split with {num_dialogues} dialogues...")
        dataset = {}
        for i in range(num_dialogues):
            dialogue_id = f"{split_name}_{i:04d}"
            dataset[dialogue_id] = generate_dialogue(i)

            # Count stats
            for turn in dataset[dialogue_id]["dialogue"]:
                total_sentences += 1
                tags = turn["BIO_label"].split()
                for tag in tags:
                    if tag.startswith("B-"):
                        etype = tag[2:]
                        total_entities[etype] = total_entities.get(etype, 0) + 1

        output_path = os.path.join(output_dir, f"IMCS-V2_{split_name}.json")
        with open(output_path, "w", encoding="utf-8") as f:
            json.dump(dataset, f, ensure_ascii=False, indent=2)
        print(f"  Saved to {output_path} ({os.path.getsize(output_path)} bytes)")

    print(f"\nDataset statistics:")
    print(f"  Total sentences: {total_sentences}")
    print(f"  Entity distribution:")
    for etype, count in total_entities.items():
        print(f"    {etype}: {count}")

    print("\nNote: This is generated mock data. For real experiments, download from:")
    print("  https://github.com/lemuria-wchen/imcs21")


if __name__ == "__main__":
    main()
