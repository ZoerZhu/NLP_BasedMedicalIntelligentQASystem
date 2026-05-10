"""
Query Builder Module
Dynamic Cypher query generation
"""

from typing import List, Dict, Tuple, Optional


class CypherQueryBuilder:
    """Dynamic Cypher Query Builder"""
    
    def __init__(self, entity_label: str = "Entity"):
        """
        Initialize query builder
        
        Args:
            entity_label: Label for entity nodes
        """
        self.entity_label = entity_label
    
    def build_entity_query(self, entity: str, direction: str = "both") -> str:
        """
        Build query to find entity and its neighbors
        
        Args:
            entity: Entity name
            direction: 'in', 'out', or 'both'
            
        Returns:
            Cypher query string
        """
        if direction == "out":
            pattern = f"(n:{self.entity_label} {{name: $entity}})-[r]->(m:{self.entity_label})"
        elif direction == "in":
            pattern = f"(n:{self.entity_label} {{name: $entity}})<-[r]-(m:{self.entity_label})"
        else:
            pattern = f"(n:{self.entity_label} {{name: $entity}})-[r]-(m:{self.entity_label})"
        
        return f"""
        MATCH {pattern}
        RETURN n.name as source, type(r) as relation, m.name as target
        """
    
    def build_relation_query(
        self,
        entity: str,
        relation_type: str = None,
        limit: int = 50
    ) -> str:
        """
        Build query for specific relation type
        
        Args:
            entity: Entity name
            relation_type: Relation type filter
            limit: Result limit
            
        Returns:
            Cypher query string
        """
        if relation_type:
            pattern = f"(n:{self.entity_label} {{name: $entity}})-[r:{relation_type}]->(m:{self.entity_label})"
        else:
            pattern = f"(n:{self.entity_label} {{name: $entity}})-[r]->(m:{self.entity_label})"
        
        return f"""
        MATCH {pattern}
        RETURN n.name as source, type(r) as relation, m.name as target
        LIMIT {limit}
        """
    
    def build_multi_entity_query(self, entities: List[str]) -> str:
        """
        Build query for multiple entities
        
        Args:
            entities: List of entity names
            
        Returns:
            Cypher query string
        """
        entity_list = ", ".join([f"{{name: '{e}'}}" for e in entities])
        
        return f"""
        MATCH (n:{self.entity_label})-[r]->(m:{self.entity_label})
        WHERE n.name IN [{entity_list}]
        RETURN n.name as source, type(r) as relation, m.name as target
        """
    
    def build_path_query(
        self,
        start_entity: str,
        end_entity: str,
        max_depth: int = 3
    ) -> str:
        """
        Build path query between two entities
        
        Args:
            start_entity: Start entity name
            end_entity: End entity name
            max_depth: Maximum path depth
            
        Returns:
            Cypher query string
        """
        return f"""
        MATCH path = (a:{self.entity_label} {{name: $start}})-[*1..{max_depth}]-(b:{self.entity_label} {{name: $end}})
        RETURN path
        LIMIT 1
        """
    
    def build_community_query(self, entity: str) -> str:
        """
        Build query to find related entities (community)
        
        Args:
            entity: Entity name
            
        Returns:
            Cypher query string
        """
        return f"""
        MATCH (n:{self.entity_label} {{name: $entity}})-[r1]-(m1:{self.entity_label})
        MATCH (m1)-[r2]-(m2:{self.entity_label})
        WHERE m2 <> n
        RETURN DISTINCT m2.name as entity, type(r2) as relation
        LIMIT 20
        """
    
    def build_stat_query(self) -> str:
        """Build query for database statistics"""
        return """
        MATCH (n)
        OPTIONAL MATCH (n)-[r]->()
        RETURN labels(n)[0] as label, count(DISTINCT n) as count
        """
    
    def build_centrality_query(self, limit: int = 10) -> str:
        """
        Build query for most connected entities
        
        Args:
            limit: Number of results
            
        Returns:
            Cypher query string
        """
        return f"""
        MATCH (n:{self.entity_label})-[r]->(m:{self.entity_label})
        RETURN n.name as entity, count(r) as degree
        ORDER BY degree DESC
        LIMIT {limit}
        """


class KnowledgeRetriever:
    """Knowledge Base Retriever"""
    
    def __init__(self, neo4j_manager, query_builder: CypherQueryBuilder = None):
        """
        Initialize retriever
        
        Args:
            neo4j_manager: Neo4j manager instance
            query_builder: Query builder instance
        """
        self.neo4j = neo4j_manager
        self.query_builder = query_builder or CypherQueryBuilder()
    
    def retrieve(
        self,
        entities: List[str],
        relation_filter: str = None,
        max_results: int = 50
    ) -> List[Tuple[str, str, str]]:
        """
        Retrieve knowledge triples
        
        Args:
            entities: List of entities to search
            relation_filter: Filter by relation type
            max_results: Maximum results
            
        Returns:
            List of (head, relation, tail) triples
        """
        if not entities:
            return []
        
        triples = []
        
        for entity in entities:
            if relation_filter:
                query = self.query_builder.build_relation_query(
                    entity, relation_filter, max_results
                )
            else:
                query = self.query_builder.build_entity_query(entity, "both")
            
            results = self.neo4j.execute_query(query, {"entity": entity})
            
            for record in results:
                triples.append((
                    record.get("source", record.get("head", "")),
                    record.get("relation", ""),
                    record.get("target", record.get("tail", ""))
                ))
        
        return triples
    
    def retrieve_with_context(
        self,
        entity: str,
        depth: int = 2
    ) -> Dict:
        """
        Retrieve entity with contextual information
        
        Args:
            entity: Entity name
            depth: Retrieval depth
            
        Returns:
            Dictionary with entity info and related entities
        """
        direct_query = self.query_builder.build_entity_query(entity, "both")
        direct_results = self.neo4j.execute_query(direct_query, {"entity": entity})
        
        direct_triples = [
            (r["source"], r["relation"], r["target"])
            for r in direct_results
        ]
        
        community_query = self.query_builder.build_community_query(entity)
        community_results = self.neo4j.execute_query(community_query, {"entity": entity})
        
        return {
            "entity": entity,
            "direct_triples": direct_triples,
            "related_entities": [
                {"entity": r["entity"], "relation": r["relation"]}
                for r in community_results
            ],
            "total_relations": len(direct_triples)
        }
    
    def search_by_keyword(self, keyword: str, limit: int = 20) -> List[str]:
        """
        Search entities by keyword
        
        Args:
            keyword: Search keyword
            limit: Result limit
            
        Returns:
            List of matching entity names
        """
        query = f"""
        MATCH (n:{self.query_builder.entity_label})
        WHERE n.name CONTAINS $keyword
        RETURN n.name as name
        LIMIT {limit}
        """
        
        results = self.neo4j.execute_query(query, {"keyword": keyword})
        return [r["name"] for r in results]


def create_retriever(neo4j_config: Dict = None) -> KnowledgeRetriever:
    """
    Factory function to create retriever
    
    Args:
        neo4j_config: Neo4j configuration
        
    Returns:
        KnowledgeRetriever instance
    """
    from .neo4j_manager import create_neo4j_manager
    
    neo4j = create_neo4j_manager(neo4j_config)
    neo4j.connect()
    
    return KnowledgeRetriever(neo4j)
