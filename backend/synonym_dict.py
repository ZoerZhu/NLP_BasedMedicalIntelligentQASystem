"""
Synonym Mapping Module
Build synonym dictionary for query standardization
"""

from typing import Dict, List, Set


class SynonymDictionary:
    """Medical Synonym Dictionary"""
    
    DEFAULT_SYNONYMS = {
        "感冒": ["普通感冒", "上呼吸道感染", "着凉", "伤风"],
        "肺炎": ["肺部感染", "肺炎感染"],
        "高血压": ["高血压病", "血压高", " elevated blood pressure"],
        "糖尿病": ["糖尿病", "高血糖", "血糖高"],
        "心脏病": ["心血管疾病", "心脏疾病", "心血管病"],
        "脑卒中": ["中风", "脑血管意外", "卒中"],
        "发热": ["发烧", "体温升高", "高烧"],
        "咳嗽": ["咳嗽", "咳嗽不止"],
        "头痛": ["头疼", "头部疼痛"],
        "胸闷": ["胸口闷", "胸闷不适"],
        "心悸": ["心跳快", "心跳加速"],
        "药物": ["药", "药品", "用药"],
        "治疗": ["诊治", "医治", "疗法"],
        "检查": ["检验", "体检", "筛查"],
        "预防": ["防范", "防止", "避免"],
        "病因": ["原因", "起因", "导致原因"],
        "诊断": ["确诊", "判定", "诊断"],
        "并发症": ["合并症", "并发疾病"],
        "症状": ["临床表现", "体征", "表征"],
    }
    
    def __init__(self, custom_synonyms: Dict[str, List[str]] = None):
        """
        Initialize synonym dictionary
        
        Args:
            custom_synonyms: Custom synonym mappings
        """
        self.synonym_to_standard = {}
        self.standard_terms = set()
        
        synonyms = custom_synonyms or self.DEFAULT_SYNONYMS
        self._build_dictionary(synonyms)
    
    def _build_dictionary(self, synonyms: Dict[str, List[str]]):
        """Build bidirectional synonym mapping"""
        for standard, terms in synonyms.items():
            self.standard_terms.add(standard)
            
            for term in terms:
                self.synonym_to_standard[term] = standard
                self.synonym_to_standard[standard] = standard
    
    def add_synonym(self, term: str, standard: str):
        """
        Add new synonym mapping
        
        Args:
            term: Non-standard term
            standard: Standard term
        """
        self.synonym_to_standard[term] = standard
        self.standard_terms.add(standard)
    
    def get_standard(self, term: str) -> str:
        """
        Get standard term for input
        
        Args:
            term: Input term
            
        Returns:
            Standard term or original if not found
        """
        return self.synonym_to_standard.get(term, term)
    
    def standardize(self, terms: List[str]) -> List[str]:
        """
        Standardize a list of terms
        
        Args:
            terms: List of terms
            
        Returns:
            List of standard terms
        """
        return [self.get_standard(term) for term in terms]
    
    def get_all_standard_terms(self) -> List[str]:
        """Get all standard terms"""
        return list(self.standard_terms)
    
    def contains_term(self, term: str) -> bool:
        """Check if term exists in dictionary"""
        return term in self.synonym_to_standard
    
    def get_related_terms(self, standard_term: str) -> List[str]:
        """
        Get all related terms for a standard term
        
        Args:
            standard_term: Standard term
            
        Returns:
            List of related terms including standard term
        """
        related = [standard_term]
        
        for term, standard in self.synonym_to_standard.items():
            if standard == standard_term and term != standard_term:
                related.append(term)
        
        return related
    
    def load_from_file(self, file_path: str):
        """
        Load synonym mappings from file
        
        File format: JSON
        
        Args:
            file_path: Path to synonym file
        """
        import json
        
        with open(file_path, 'r', encoding='utf-8') as f:
            data = json.load(f)
        
        self._build_dictionary(data)
    
    def save_to_file(self, file_path: str):
        """
        Save synonym mappings to file
        
        Args:
            file_path: Path to save file
        """
        import json
        
        synonyms = {}
        for standard in self.standard_terms:
            related = self.get_related_terms(standard)
            if len(related) > 1:
                synonyms[standard] = related[1:]
        
        with open(file_path, 'w', encoding='utf-8') as f:
            json.dump(synonyms, f, ensure_ascii=False, indent=2)


def create_synonym_dict(config: Dict = None) -> SynonymDictionary:
    """
    Factory function to create synonym dictionary
    
    Args:
        config: Configuration dictionary
        
    Returns:
        SynonymDictionary instance
    """
    custom_synonyms = None
    if config and config.get("synonym_file"):
        import json
        try:
            with open(config["synonym_file"], 'r', encoding='utf-8') as f:
                custom_synonyms = json.load(f)
        except FileNotFoundError:
            pass
    
    return SynonymDictionary(custom_synonyms)
