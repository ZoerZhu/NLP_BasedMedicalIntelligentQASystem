"""
Knowledge Textualizer Module
Convert retrieved triples to natural language context
"""

def triples_to_text(triples):
    """
    Convert triples list to natural language text
    
    Args:
        triples: List of tuples (head, relation, tail)
        
    Returns:
        str: Natural language text
    """
    if not triples:
        return ""
    
    text_parts = []
    for head, relation, tail in triples:
        relation_text = _normalize_relation(relation)
        sentence = f"{head}的{relation_text}是{tail}。"
        text_parts.append(sentence)
    
    return " ".join(text_parts)


def _normalize_relation(relation):
    """
    Normalize relation to natural Chinese expression
    
    Args:
        relation: Original relation name
        
    Returns:
        str: Normalized relation description
    """
    relation_map = {
        "has_symptom": "症状",
        "has_complication": "并发症",
        "has_treatment": "治疗方法",
        "has_drug": "使用药物",
        "has_prevention": "预防措施",
        "has_diagnosis": "诊断方法",
        "has_cause": "病因",
        "has_examine": "检查项目",
        "belongs_to": "属于",
        "related_to": "相关",
        "is_a": "类型",
        "contraindicated_with": "禁忌与",
    }
    
    return relation_map.get(relation, relation)


def format_medical_context(triples, max_length=500):
    """
    Format medical knowledge context with max length limit
    
    Args:
        triples: Triples list
        max_length: Max character length
        
    Returns:
        str: Formatted context text
    """
    text = triples_to_text(triples)
    
    if len(text) <= max_length:
        return text
    
    return text[:max_length] + "..."


def extract_entity_info(triples):
    """
    Extract entity info summary from triples
    
    Args:
        triples: Triples list
        
    Returns:
        dict: Dictionary containing entities and relations
    """
    entities = set()
    relations = set()
    
    for head, relation, tail in triples:
        entities.add(head)
        entities.add(tail)
        relations.add(relation)
    
    return {
        "entities": list(entities),
        "relations": list(relations),
        "count": len(triples)
    }
