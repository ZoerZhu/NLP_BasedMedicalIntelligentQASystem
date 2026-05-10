"""
Neo4j Connection Module
Manage Neo4j database connection
"""

from typing import Dict, Any, List, Optional
from neo4j import GraphDatabase


class Neo4jManager:
    """Neo4j Database Manager"""
    
    def __init__(
        self,
        uri: str = "bolt://localhost:7687",
        user: str = "neo4j",
        password: str = "neo4j"
    ):
        """
        Initialize Neo4j connection
        
        Args:
            uri: Neo4j URI
            user: Username
            password: Password
        """
        self.uri = uri
        self.user = user
        self.password = password
        self.driver = None
        self.last_error: Optional[str] = None
    
    def connect(self):
        """Establish connection"""
        try:
            self.driver = GraphDatabase.driver(
                self.uri,
                auth=(self.user, self.password)
            )
            # `verify_connectivity()` returns None on success and raises on failure.
            self.driver.verify_connectivity()
            self.last_error = None
            return True
        except Exception as e:
            self.last_error = str(e)
            print(f"Connection error: {e}")
            # Close driver if connection failed
            if self.driver:
                try:
                    self.driver.close()
                except:
                    pass
            self.driver = None
            return False
    
    def close(self):
        """Close connection"""
        if self.driver:
            self.driver.close()
    
    def execute_query(self, query: str, parameters: Dict = None) -> List[Dict]:
        """
        Execute Cypher query
        
        Args:
            query: Cypher query
            parameters: Query parameters
            
        Returns:
            List of records
        """
        if not self.driver:
            return []
        
        try:
            with self.driver.session() as session:
                result = session.run(query, parameters or {})
                return [dict(record) for record in result]
        except Exception as e:
            self.last_error = str(e)
            print(f"Query execution error: {e}")
            return []
    
    def create_entity(self, label: str, properties: Dict) -> bool:
        """
        Create entity node
        
        Args:
            label: Node label
            properties: Node properties
            
        Returns:
            bool: Success status
        """
        query = f"CREATE (n:{label} $props) RETURN n"
        result = self.execute_query(query, {"props": properties})
        return len(result) > 0
    
    def create_relationship(
        self,
        from_entity: str,
        to_entity: str,
        rel_type: str,
        from_label: str = "Entity",
        to_label: str = "Entity"
    ) -> bool:
        """
        Create relationship between entities
        
        Args:
            from_entity: From entity name
            to_entity: To entity name
            rel_type: Relationship type
            from_label: From entity label
            to_label: To entity label
            
        Returns:
            bool: Success status
        """
        query = f"""
        MATCH (a:{from_label} {{name: $from_name}})
        MATCH (b:{to_label} {{name: $to_name}})
        CREATE (a)-[r:{rel_type}]->(b)
        RETURN r
        """
        result = self.execute_query(query, {
            "from_name": from_entity,
            "to_name": to_entity
        })
        return len(result) > 0
    
    def get_entity(self, name: str, label: str = "Entity") -> Optional[Dict]:
        """
        Get entity by name
        
        Args:
            name: Entity name
            label: Entity label
            
        Returns:
            Entity properties or None
        """
        query = f"MATCH (n:{label} {{name: $name}}) RETURN n"
        result = self.execute_query(query, {"name": name})
        return result[0].get("n") if result else None
    
    def get_neighbors(
        self,
        entity: str,
        relation_type: str = None,
        direction: str = "both"
    ) -> List[Dict]:
        """
        Get neighbor entities
        
        Args:
            entity: Entity name
            relation_type: Filter by relation type
            direction: 'in', 'out', or 'both'
            
        Returns:
            List of neighbor entities
        """
        if direction == "out":
            pattern = f"(n {{name: $entity}})-[r]->(m)"
        elif direction == "in":
            pattern = f"(n {{name: $entity}})<-[r]-(m)"
        else:
            pattern = f"(n {{name: $entity}})-[r]-(m)"
        
        if relation_type:
            pattern = pattern.replace("[r]", f"[r:{relation_type}]")
        
        query = f"""
        MATCH {pattern}
        RETURN m.name as name, type(r) as relation
        """
        return self.execute_query(query, {"entity": entity})
    
    def delete_all(self) -> bool:
        """Delete all nodes and relationships"""
        query = "MATCH (n) DETACH DELETE n"
        self.execute_query(query)
        return True
    
    def get_stats(self) -> Dict[str, int]:
        """Get database statistics"""
        try:
            node_query = "MATCH (n) RETURN count(n) as count"
            rel_query = "MATCH ()-[r]->() RETURN count(r) as count"
            
            nodes = self.execute_query(node_query)
            rels = self.execute_query(rel_query)
            
            return {
                "nodes": nodes[0]["count"] if nodes else 0,
                "relationships": rels[0]["count"] if rels else 0
            }
        except Exception as e:
            self.last_error = str(e)
            print(f"Error getting stats: {e}")
            return {
                "nodes": 0,
                "relationships": 0
            }


def create_neo4j_manager(config: Dict = None) -> Neo4jManager:
    """
    Factory function to create Neo4j manager
    
    Args:
        config: Configuration dictionary
        
    Returns:
        Neo4jManager instance
    """
    config = config or {}
    manager = Neo4jManager(
        uri=config.get("uri", "bolt://localhost:7687"),
        user=config.get("user", "neo4j"),
        password=config.get("password", "neo4j")
    )
    return manager
