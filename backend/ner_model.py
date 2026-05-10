"""
Named Entity Recognition Module
Using BioBERT/MedicalBERT for medical entity extraction
"""

from typing import List, Dict, Tuple

try:
    import torch
    from transformers import AutoTokenizer, AutoModelForTokenClassification
    TORCH_AVAILABLE = True
except ImportError:
    TORCH_AVAILABLE = False


class MedicalNER:
    """Medical Named Entity Recognition"""
    
    ENTITY_TYPES = {
        "DISEASE": ["疾病", "病", "症"],
        "SYMPTOM": ["症状", "表现", "体征"],
        "DRUG": ["药物", "药", "药品"],
        "TREATMENT": ["治疗", "疗法", "手术"],
        "EXAM": ["检查", "检验", "体检"],
        "BODY": ["器官", "部位", "身体"],
    }
    
    def __init__(
        self,
        model_name: str = "dmis-lab/biobert-base-cased-v1.1",
        device: str = None
    ):
        """
        Initialize NER model
        
        Args:
            model_name: Model name or path
            device: Device to use ('cuda' or 'cpu')
        """
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.model_name = model_name
        self.tokenizer = None
        self.model = None
        self.id2label = None
    
    def load_model(self):
        """Load model and tokenizer from local directory"""
        try:
            from transformers import AutoTokenizer, AutoModelForTokenClassification, BertTokenizer

            # 首先尝试加载本地模型
            local_model_path = self._get_local_model_path()

            if local_model_path:
                print(f"Loading model from local path: {local_model_path}")

                # 对于旧版本 BioBERT，直接使用 BertTokenizer 加载
                self.tokenizer = BertTokenizer.from_pretrained(
                    local_model_path,
                    use_fast=False,
                    local_files_only=True
                )
                self.model = AutoModelForTokenClassification.from_pretrained(
                    local_model_path,
                    local_files_only=True
                )
            else:
                print(f"Local model not found, trying to download from Hugging Face Hub")
                # 远程加载时也使用 BertTokenizer 以提高兼容性
                self.tokenizer = BertTokenizer.from_pretrained(
                    self.model_name,
                    use_fast=False,
                    local_files_only=False
                )
                self.model = AutoModelForTokenClassification.from_pretrained(
                    self.model_name,
                    local_files_only=False
                )

            self.model.to(self.device)
            self.model.eval()

            self.id2label = self.model.config.id2label
            return True
        except Exception as e:
            print(f"Error loading model: {e}")
            print(f"Model name: {self.model_name}")
            print(f"Device: {self.device}")

            import traceback
            print(f"Stack trace: {traceback.format_exc()}")
            return False

    def _get_local_model_path(self):
        """Get local model path if exists"""
        import os

        # 项目根目录
        project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

        # 模型存储路径
        model_dirs = [
            os.path.join(project_root, "models", "biobert"),
            os.path.join("backend", "models", "biobert"),
            os.path.join("models", "biobert"),
        ]

        for model_dir in model_dirs:
            if os.path.exists(model_dir) and os.path.isdir(model_dir):
                config_file = os.path.join(model_dir, "config.json")
                vocab_file = os.path.join(model_dir, "vocab.txt")
                if os.path.exists(config_file) and os.path.exists(vocab_file):
                    return model_dir

        return None
    
    def extract(self, text: str) -> List[str]:
        """
        Extract medical entities from text
        
        Args:
            text: Input text
            
        Returns:
            List of extracted entity names
        """
        if not self.model:
            return self._rule_based_extract(text)
        
        entities = []
        
        inputs = self.tokenizer(
            text,
            return_tensors="pt",
            truncation=True,
            max_length=512
        )
        inputs = {k: v.to(self.device) for k, v in inputs.items()}
        
        with torch.no_grad():
            outputs = self.model(**inputs)
        
        predictions = torch.argmax(outputs.logits, dim=2)
        tokens = self.tokenizer.convert_ids_to_tokens(inputs["input_ids"][0])
        
        current_entity = ""
        
        for token, pred in zip(tokens, predictions[0]):
            label = self.id2label[pred.item()]
            
            if token in ["[CLS]", "[SEP]", "[PAD]"]:
                continue
            
            if label.startswith("B-"):
                if current_entity:
                    entities.append(current_entity)
                current_entity = token.replace("##", "")
            elif label.startswith("I-") and current_entity:
                if token.startswith("##"):
                    current_entity += token[2:]
                else:
                    current_entity += " " + token
            else:
                if current_entity:
                    entities.append(current_entity)
                    current_entity = ""
        
        if current_entity:
            entities.append(current_entity)
        
        return entities if entities else self._rule_based_extract(text)
    
    def _rule_based_extract(self, text: str) -> List[str]:
        """
        Fallback rule-based entity extraction
        
        Args:
            text: Input text
            
        Returns:
            List of extracted entities
        """
        import re
        
        entities = []
        
        medical_keywords = [
            "感冒", "肺炎", "高血压", "糖尿病", "心脏病", "脑卒中",
            "发热", "咳嗽", "头痛", "胸闷", "心悸", "头晕",
            "药物", "检查", "治疗", "预防", "病因", "诊断",
            "并发症", "症状", "阿司匹林", "布洛芬", "感冒灵",
            "降压药", "胰岛素", "抗生素", "心电图", "X光"
        ]
        
        for keyword in medical_keywords:
            if keyword in text:
                entities.append(keyword)
        
        return list(set(entities))
    
    def extract_with_labels(self, text: str) -> List[Tuple[str, str]]:
        """
        Extract entities with their labels
        
        Args:
            text: Input text
            
        Returns:
            List of (entity, label) tuples
        """
        entities = self.extract(text)
        
        results = []
        for entity in entities:
            label = self._classify_entity(entity)
            results.append((entity, label))
        
        return results
    
    def _classify_entity(self, entity: str) -> str:
        """Classify entity type"""
        for label, keywords in self.ENTITY_TYPES.items():
            if any(kw in entity for kw in keywords):
                return label
        return "UNKNOWN"


class SimpleNER:
    """Simple keyword-based NER for testing"""
    
    MEDICAL_KEYWORDS = {
        "disease": ["感冒", "肺炎", "高血压", "糖尿病", "心脏病", "脑卒中", "癌症", "肝炎", "胃炎", "支气管炎"],
        "symptom": ["发热", "咳嗽", "头痛", "胸闷", "心悸", "头晕", "呕吐", "腹泻", "腹痛", "乏力"],
        "drug": ["阿司匹林", "布洛芬", "感冒灵", "降压药", "胰岛素", "抗生素", "维生素", "钙片"],
        "treatment": ["手术", "化疗", "放疗", "输液", "按摩", "针灸", "理疗"],
        "exam": ["X光", "CT", "核磁共振", "心电图", "血常规", "尿常规", "B超"],
    }
    
    def extract(self, text: str) -> List[str]:
        """Extract medical entities using keyword matching"""
        entities = []
        
        for category, keywords in self.MEDICAL_KEYWORDS.items():
            for keyword in keywords:
                if keyword in text:
                    entities.append(keyword)
        
        return list(set(entities))
    
    def extract_with_labels(self, text: str) -> List[Tuple[str, str]]:
        """Extract entities with labels"""
        entities = self.extract(text)
        
        results = []
        for entity in entities:
            for category, keywords in self.MEDICAL_KEYWORDS.items():
                if entity in keywords:
                    results.append((entity, category.upper()))
                    break
        
        return results


def create_ner_model(use_pretrained: bool = False, model_name: str = None):
    """
    Factory function to create NER model
    
    Args:
        use_pretrained: Whether to use pretrained BioBERT model
        model_name: Pretrained model name
        
    Returns:
        NER model instance
    """
    if use_pretrained:
        model_name = model_name or "dmis-lab/biobert-base-cased-v1.1"
        ner = MedicalNER(model_name=model_name)
        if ner.load_model():
            return ner
        return SimpleNER()
    return SimpleNER()
