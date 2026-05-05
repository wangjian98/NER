"""
LLM Few-Shot Baseline for IMCS-V2 NER
Uses prompt engineering with few-shot examples to extract entities.
Supports ERNIE / GPT / LLaMA API calls.
"""
import json
import os
import re
from typing import List, Dict, Optional


# Few-shot prompt template for NER
NER_PROMPT_TEMPLATE = """你是一个医疗命名实体识别专家。请从以下中文医疗对话句子中识别出所有医疗实体。

实体类型定义：
- SX (症状): 疾病导致的异常状态，如：发烧、咳嗽、腹泻
- DN (药品名称): 具体的药品名，如：布洛芬、蒙脱石散
- DC (药品类别): 按功能分类的药品类，如：消炎药、退烧药
- EX (医学检查): 医学检验或检查，如：血常规、X光
- OP (医疗操作): 医疗操作或手术，如：输液、雾化

输出格式为JSON列表，每个实体包含 "text"（实体文本）和 "type"（实体类型）。

示例：
输入：孩子发烧三天了，有点咳嗽和流鼻涕
输出：[{{"text": "发烧", "type": "SX"}}, {{"text": "咳嗽", "type": "SX"}}, {{"text": "流鼻涕", "type": "SX"}}]

输入：建议做个血常规和CRP检查，可以吃点退烧药比如美林
输出：[{{"text": "血常规", "type": "EX"}}, {{"text": "CRP检查", "type": "EX"}}, {{"text": "退烧药", "type": "DC"}}, {{"text": "美林", "type": "DN"}}]

输入：之前输液过，也吃了头孢和小儿止咳糖浆
输出：[{{"text": "输液", "type": "OP"}}, {{"text": "头孢", "type": "DN"}}, {{"text": "小儿止咳糖浆", "type": "DN"}}]

输入：{sentence}
输出："""


class LLMFewShotNER:
    """LLM Few-Shot NER baseline.

    Supports:
    - OpenAI-compatible API (GPT, local models)
    - Custom API endpoints
    - Offline mock mode for testing
    """

    def __init__(
        self,
        api_type: str = "mock",  # "openai", "ernie", "mock"
        api_key: Optional[str] = None,
        api_url: Optional[str] = None,
        model_name: str = "gpt-3.5-turbo",
        temperature: float = 0.1,
        max_tokens: int = 512,
    ):
        self.api_type = api_type
        self.api_key = api_key or os.environ.get("OPENAI_API_KEY", "")
        self.api_url = api_url
        self.model_name = model_name
        self.temperature = temperature
        self.max_tokens = max_tokens

    def _call_openai_api(self, prompt: str) -> str:
        """Call OpenAI-compatible API."""
        import urllib.request
        import ssl

        url = self.api_url or "https://api.openai.com/v1/chat/completions"
        headers = {
            "Content-Type": "application/json",
            "Authorization": f"Bearer {self.api_key}",
        }
        data = json.dumps({
            "model": self.model_name,
            "messages": [{"role": "user", "content": prompt}],
            "temperature": self.temperature,
            "max_tokens": self.max_tokens,
        }).encode("utf-8")

        ctx = ssl.create_default_context()
        req = urllib.request.Request(url, data=data, headers=headers)
        with urllib.request.urlopen(req, context=ctx) as resp:
            result = json.loads(resp.read().decode("utf-8"))
            return result["choices"][0]["message"]["content"]

    def _call_ernie_api(self, prompt: str) -> str:
        """Call ERNIE (Baidu Wenxin) API."""
        import urllib.request

        # Get access token
        token_url = f"https://aip.baidubce.com/oauth/2.0/token?grant_type=client_credentials&client_id={self.api_key}&client_secret={os.environ.get('ERNIE_SECRET', '')}"
        req = urllib.request.Request(token_url)
        with urllib.request.urlopen(req) as resp:
            token_data = json.loads(resp.read().decode("utf-8"))
            access_token = token_data["access_token"]

        url = f"https://aip.baidubce.com/rpc/2.0/ai_custom/v1/wenxinworkshop/chat/completions?access_token={access_token}"
        data = json.dumps({
            "messages": [{"role": "user", "content": prompt}],
            "temperature": self.temperature,
        }).encode("utf-8")

        headers = {"Content-Type": "application/json"}
        req = urllib.request.Request(url, data=data, headers=headers)
        with urllib.request.urlopen(req) as resp:
            result = json.loads(resp.read().decode("utf-8"))
            return result["result"]

    def _mock_predict(self, sentence: str) -> List[Dict]:
        """Mock prediction using rule-based matching (for testing without API)."""
        from data.dataset import TAG2ID, ID2TAG

        # Known entity dictionaries for mock prediction
        entity_dict = {
            "SX": ["发烧", "咳嗽", "流鼻涕", "头痛", "腹泻", "呕吐", "鼻塞",
                    "呼吸困难", "嗓子疼", "乏力", "食欲不振", "腹痛", "便秘",
                    "皮疹", "发热", "打喷嚏", "出汗", "恶心"],
            "DN": ["布洛芬", "蒙脱石散", "妈咪爱", "蒲地蓝", "头孢", "阿莫西林",
                    "小儿止咳糖浆", "双黄连", "美林", "思密达", "利巴韦林"],
            "DC": ["消炎药", "感冒药", "退烧药", "益生菌", "抗生素", "止咳药",
                    "抗病毒药", "中成药", "退热贴"],
            "EX": ["血常规", "X光", "CRP检查", "尿常规", "便常规", "胸片",
                    "B超", "肝功能", "血沉", "CT"],
            "OP": ["输液", "雾化", "接种疫苗", "灌肠", "穿刺", "手术"],
        }

        entities = []
        # Sort by length (longest first) to handle overlapping entities
        all_entities = []
        for etype, words in entity_dict.items():
            for word in words:
                all_entities.append((word, etype))
        all_entities.sort(key=lambda x: len(x[0]), reverse=True)

        matched_spans = set()
        for word, etype in all_entities:
            start = 0
            while True:
                idx = sentence.find(word, start)
                if idx == -1:
                    break
                # Check overlap
                span = set(range(idx, idx + len(word)))
                if not span & matched_spans:
                    entities.append({"text": word, "type": etype, "start": idx, "end": idx + len(word)})
                    matched_spans |= span
                start = idx + 1

        return entities

    def predict(self, sentence: str) -> List[Dict]:
        """Predict entities for a single sentence.

        Returns list of {"text": str, "type": str}
        """
        prompt = NER_PROMPT_TEMPLATE.format(sentence=sentence)

        if self.api_type == "mock":
            return self._mock_predict(sentence)
        elif self.api_type == "openai":
            response = self._call_openai_api(prompt)
        elif self.api_type == "ernie":
            response = self._call_ernie_api(prompt)
        else:
            raise ValueError(f"Unknown API type: {self.api_type}")

        # Parse response
        try:
            # Try to extract JSON from response
            json_match = re.search(r'\[.*\]', response, re.DOTALL)
            if json_match:
                entities = json.loads(json_match.group())
                return entities
            else:
                return []
        except json.JSONDecodeError:
            return []

    def predict_batch(self, sentences: List[str]) -> List[List[Dict]]:
        """Predict entities for multiple sentences."""
        results = []
        for sent in sentences:
            entities = self.predict(sent)
            results.append(entities)
        return results

    def entities_to_bio(self, sentence: str, entities: List[Dict]) -> List[str]:
        """Convert entity predictions to BIO tag sequence.

        Args:
            sentence: Input text
            entities: List of {"text": str, "type": str, "start": int, "end": int}

        Returns:
            List of BIO tag strings
        """
        from data.dataset import TAG2ID, ID2TAG

        tags = ["O"] * len(sentence)

        for ent in entities:
            text = ent.get("text", "")
            etype = ent.get("type", "")

            # Find position if not provided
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
        from data.dataset import TAG2ID, ID2TAG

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
