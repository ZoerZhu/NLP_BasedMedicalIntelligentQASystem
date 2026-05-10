"""
Configuration File
"""

import os
from dotenv import load_dotenv

load_dotenv()


class Config:
    """System Configuration"""
    
    NEO4J_URI = os.getenv("NEO4J_URI", "bolt://localhost:7687")
    NEO4J_USER = os.getenv("NEO4J_USER", "neo4j")
    # Default matches common Neo4j Desktop/Docker quickstart; override via `.env`
    NEO4J_PASSWORD = os.getenv("NEO4J_PASSWORD", "neo4j")
    
    CHATGLM_API_KEY = os.getenv("CHATGLM_API_KEY", "")
    CHATGLM_BASE_URL = os.getenv("CHATGLM_BASE_URL", "https://open.bigmodel.cn/api/paas/v4")
    CHATGLM_MODEL = os.getenv("CHATGLM_MODEL", "glm-4-flash-250414")
    
    CHATGLM_MODEL_OPTIONS = [
        "glm-5",
        "glm-4.7",
        "glm-4.7-flash",
        "glm-4.7-flashx",
        "glm-4.6",
        "glm-4.5-air",
        "glm-4.5-airx",
        "glm-4.5-flash",
        "glm-4-flash-250414",
        "glm-4-flashx-250414"
    ]
    
    NER_MODEL_NAME = os.getenv("NER_MODEL_NAME", "dmis-lab/biobert-base-cased-v1.1")
    
    USE_MOCK_LLM = os.getenv("USE_MOCK_LLM", "true").lower() == "true"
    
    MAX_CONTEXT_LENGTH = 500
    MAX_HISTORY = 10
    
    SYNONYM_FILE = "data/synonyms.json"
    SAMPLE_DATA_FILE = "data/sample_medical_knowledge.csv"
    
    TEMPERATURE = 0.7
    MAX_TOKENS = 1024
    TOP_P = 0.9


def get_neo4j_config():
    """Get Neo4j configuration"""
    return {
        "uri": Config.NEO4J_URI,
        "user": Config.NEO4J_USER,
        "password": Config.NEO4J_PASSWORD
    }


def get_llm_config(model: str = None):
    """Get LLM configuration"""
    return {
        "api_key": Config.CHATGLM_API_KEY,
        "base_url": Config.CHATGLM_BASE_URL,
        "model": model or Config.CHATGLM_MODEL
    }


def get_model_options():
    """Get available model options"""
    return Config.CHATGLM_MODEL_OPTIONS


def get_ner_config(use_pretrained: bool = False, model_name: str = None):
    """Get NER configuration"""
    return {
        "model_name": model_name or Config.NER_MODEL_NAME,
        "use_pretrained": use_pretrained
    }


NER_MODEL_OPTIONS = [
    "dmis-lab/biobert-base-cased-v1.1",
    "microsoft/BiomedNLP-PubMedBERT-base-uncased-abstract",
    "dmis-lab/biobert-v1.1",
]


def get_ner_model_options():
    """Get available NER model options"""
    return NER_MODEL_OPTIONS


def get_system_config(model: str = None, use_biobert: bool = False):
    """Get complete system configuration"""
    return {
        "neo4j": get_neo4j_config(),
        "llm": get_llm_config(model),
        "ner": get_ner_config(use_pretrained=use_biobert),
        "use_mock_llm": Config.USE_MOCK_LLM,
        "load_sample_knowledge": False
    }
