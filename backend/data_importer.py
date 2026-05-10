"""
Data Importer Module
Import structured triple data into Neo4j
"""

import csv
import json
from typing import List, Dict, Tuple
from .neo4j_manager import Neo4jManager


class MedicalDataImporter:
    """Medical Knowledge Data Importer"""
    
    RELATION_TYPES = {
        "symptom": "has_symptom",
        "complication": "has_complication", 
        "treatment": "has_treatment",
        "drug": "has_drug",
        "prevention": "has_prevention",
        "diagnosis": "has_diagnosis",
        "cause": "has_cause",
        "examine": "has_examine",
        "belongs_to": "belongs_to",
        "related_to": "related_to",
        "is_a": "is_a",
        "contraindicated_with": "contraindicated_with"
    }
    
    def __init__(self, neo4j_manager: Neo4jManager):
        """
        Initialize importer
        
        Args:
            neo4j_manager: Neo4j manager instance
        """
        self.neo4j = neo4j_manager
    
    def import_from_csv(self, file_path: str, batch_size: int = 100) -> Dict:
        """
        Import data from CSV file
        
        CSV format: head, relation, tail
        
        Args:
            file_path: Path to CSV file
            batch_size: Batch size for import
            
        Returns:
            Import statistics
        """
        triples = []
        
        with open(file_path, 'r', encoding='utf-8') as f:
            reader = csv.DictReader(f)
            for row in reader:
                head = row.get('head', '').strip()
                relation = row.get('relation', '').strip()
                tail = row.get('tail', '').strip()
                
                if head and relation and tail:
                    triples.append((head, relation, tail))
        
        return self.import_triples(triples, batch_size)
    
    def import_from_json(self, file_path: str, batch_size: int = 100) -> Dict:
        """
        Import data from JSON file
        
        Args:
            file_path: Path to JSON file
            batch_size: Batch size for import
            
        Returns:
            Import statistics
        """
        with open(file_path, 'r', encoding='utf-8') as f:
            data = json.load(f)
        
        triples = []
        for item in data:
            head = item.get('head', '').strip()
            relation = item.get('relation', '').strip()
            tail = item.get('tail', '').strip()
            
            if head and relation and tail:
                triples.append((head, relation, tail))
        
        return self.import_triples(triples, batch_size)
    
    def import_triples(self, triples: List[Tuple], batch_size: int = 100) -> Dict:
        """
        Import triples in batch
        
        Args:
            triples: List of (head, relation, tail) tuples
            batch_size: Batch size
            
        Returns:
            Import statistics
        """
        stats = {
            "total": len(triples),
            "success": 0,
            "failed": 0,
            "entities_created": set(),
            "relationships_created": 0
        }
        
        for i in range(0, len(triples), batch_size):
            batch = triples[i:i + batch_size]
            
            with self.neo4j.driver.session() as session:
                for head, relation, tail in batch:
                    try:
                        normalized_rel = self._normalize_relation(relation)
                        
                        query = """
                        MERGE (a:Entity {name: $head})
                        MERGE (b:Entity {name: $tail})
                        MERGE (a)-[r:RELATION_TYPE]->(b)
                        SET r.type = $relation
                        """
                        query = query.replace("RELATION_TYPE", normalized_rel)
                        
                        session.run(query, {
                            "head": head,
                            "tail": tail,
                            "relation": relation
                        })
                        
                        stats["entities_created"].add(head)
                        stats["entities_created"].add(tail)
                        stats["relationships_created"] += 1
                        stats["success"] += 1
                        
                    except Exception as e:
                        stats["failed"] += 1
                        print(f"Error importing ({head}, {relation}, {tail}): {e}")
        
        stats["entities_created"] = len(stats["entities_created"])
        return stats
    
    def _normalize_relation(self, relation: str) -> str:
        """Normalize relation type"""
        return self.RELATION_TYPES.get(relation.lower(), "related_to")
    
    def create_index(self):
        """Create indexes for better query performance"""
        queries = [
            "CREATE INDEX IF NOT EXISTS FOR (n:Entity) ON (n.name)",
            "CREATE INDEX IF NOT EXISTS FOR (n:Entity) ON (n.type)"
        ]
        
        for query in queries:
            self.neo4j.execute_query(query)
    
    def verify_data(self, sample_queries: List[str] = None) -> Dict:
        """
        Verify imported data
        
        Args:
            sample_queries: List of entity names to verify
            
        Returns:
            Verification results
        """
        stats = self.neo4j.get_stats()
        
        sample_entities = sample_queries or ["感冒", "肺炎", "高血压"]
        verification = []
        
        for entity in sample_entities:
            neighbors = self.neo4j.get_neighbors(entity)
            verification.append({
                "entity": entity,
                "neighbors_count": len(neighbors),
                "neighbors": neighbors[:5]
            })
        
        return {
            "stats": stats,
            "sample_verification": verification
        }


def load_sample_data() -> List[Tuple]:
    """Load sample medical knowledge triples"""
    return [
        ("感冒", "has_symptom", "发热"),
        ("感冒", "has_symptom", "咳嗽"),
        ("感冒", "has_symptom", "鼻塞"),
        ("感冒", "has_complication", "肺炎"),
        ("感冒", "has_treatment", "多休息"),
        ("感冒", "has_drug", "感冒灵"),
        ("感冒", "has_prevention", "勤洗手"),
        ("肺炎", "has_symptom", "发热"),
        ("肺炎", "has_symptom", "咳嗽"),
        ("肺炎", "has_symptom", "胸痛"),
        ("肺炎", "has_complication", "呼吸衰竭"),
        ("肺炎", "has_treatment", "抗生素"),
        ("肺炎", "has_diagnosis", "胸部X光"),
        ("高血压", "has_symptom", "头晕"),
        ("高血压", "has_symptom", "头痛"),
        ("高血压", "has_complication", "心脏病"),
        ("高血压", "has_complication", "中风"),
        ("高血压", "has_treatment", "降压药"),
        ("高血压", "has_prevention", "低盐饮食"),
        ("糖尿病", "has_symptom", "多饮"),
        ("糖尿病", "has_symptom", "多尿"),
        ("糖尿病", "has_symptom", "体重下降"),
        ("糖尿病", "has_complication", "糖尿病足"),
        ("糖尿病", "has_complication", "视网膜病变"),
        ("糖尿病", "has_treatment", "胰岛素"),
        ("心脏病", "has_symptom", "胸闷"),
        ("心脏病", "has_symptom", "心悸"),
        ("心脏病", "has_treatment", "心脏支架"),
        ("心脏病", "has_examine", "心电图"),
        ("脑卒中", "has_symptom", "偏瘫"),
        ("脑卒中", "has_symptom", "言语不清"),
        ("脑卒中", "has_treatment", "溶栓治疗"),
    ]
