"""
Knowledge Graph Visualization Module
Using PyVis for interactive graph rendering
"""

from typing import List, Dict, Tuple, Optional
import json


class KnowledgeGraphVisualizer:
    """Knowledge Graph Visualizer using PyVis"""
    
    def __init__(self):
        self.nodes = []
        self.edges = []
        self.node_colors = {
            "DISEASE": "#FF6B6B",
            "SYMPTOM": "#4ECDC4",
            "DRUG": "#45B7D1",
            "TREATMENT": "#96CEB4",
            "EXAM": "#FFEAA7",
            "default": "#DFE6E9"
        }
    
    def add_node(
        self,
        node_id: str,
        label: str = None,
        node_type: str = "default",
        title: str = None
    ):
        """
        Add a node to the graph
        
        Args:
            node_id: Unique node identifier
            label: Display label
            node_type: Node type for color coding
            title: Tooltip text
        """
        self.nodes.append({
            "id": node_id,
            "label": label or node_id,
            "color": self.node_colors.get(node_type, self.node_colors["default"]),
            "title": title or node_id,
            "type": node_type
        })
    
    def add_edge(
        self,
        from_node: str,
        to_node: str,
        relation: str = None,
        title: str = None
    ):
        """
        Add an edge to the graph
        
        Args:
            from_node: Source node
            to_node: Target node
            relation: Relation type
            title: Tooltip text
        """
        self.edges.append({
            "from": from_node,
            "to": to_node,
            "label": relation or "",
            "title": title or relation or "",
            "relation": relation
        })
    
    def add_triples(self, triples: List[Tuple[str, str, str]]):
        """
        Add triples to the graph
        
        Args:
            triples: List of (head, relation, tail) tuples
        """
        for head, relation, tail in triples:
            self.add_node(head)
            self.add_node(tail)
            
            rel_label = relation.replace("_", " ")
            self.add_edge(head, tail, rel_label)
    
    def add_context(self, context: Dict):
        """
        Add context data to graph
        
        Args:
            context: Context dictionary from retriever
        """
        entity = context.get("entity", "")
        self.add_node(entity, node_type="DISEASE")
        
        for triple in context.get("direct_triples", []):
            head, relation, tail = triple
            self.add_node(tail)
            rel_label = relation.replace("_", " ")
            self.add_edge(head, tail, rel_label)
    
    def get_html(self, height: str = "500px") -> str:
        """
        Generate PyVis HTML
        
        Args:
            height: Graph height
            
        Returns:
            HTML string
        """
        try:
            from pyvis.network import Network
            
            net = Network(height=height, width="100%", bgcolor="#ffffff")
            
            for node in self.nodes:
                net.add_node(
                    node["id"],
                    label=node["label"],
                    color=node["color"],
                    title=node["title"]
                )
            
            for edge in self.edges:
                net.add_edge(
                    edge["from"],
                    edge["to"],
                    label=edge["label"],
                    title=edge["title"]
                )
            
            options = {
                "nodes": {
                    "shape": "dot",
                    "size": 20,
                    "font": {"size": 14}
                },
                "edges": {
                    "color": {"inherit": True},
                    "smooth": {"type": "continuous"}
                },
                "physics": {
                    "forceAtlas2Based": {
                        "gravitationalConstant": -50,
                        "centralGravity": 0.01,
                        "springLength": 100,
                        "springConstant": 0.08
                    },
                    "maxVelocity": 50,
                    "solver": "forceAtlas2Based",
                    "timestep": 0.35,
                    "stabilization": {"iterations": 150}
                }
            }
            
            net.set_options(json.dumps(options))
            return net.generate_html()
            
        except ImportError:
            return "<p>PyVis not installed. Run: pip install pyvis</p>"
    
    def get_cytoscape_data(self) -> Dict:
        """
        Get data in Cytoscape format for alternative visualization
        
        Returns:
            Dictionary with nodes and edges
        """
        nodes = [
            {"data": {"id": n["id"], "label": n["label"], "color": n["color"]}}
            for n in self.nodes
        ]
        
        edges = [
            {"data": {"source": e["from"], "target": e["to"], "label": e["label"]}}
            for e in self.edges
        ]
        
        return {"nodes": nodes, "edges": edges}
    
    def clear(self):
        """Clear all nodes and edges"""
        self.nodes = []
        self.edges = []


class PlotlyChartHelper:
    """Plotly chart helper for statistics visualization"""
    
    @staticmethod
    def create_response_time_chart(times: List[float]) -> Dict:
        """
        Create response time bar chart
        
        Args:
            times: List of response times
            
        Returns:
            Plotly figure dict
        """
        import plotly.graph_objects as go
        
        fig = go.Figure(data=[
            go.Bar(
                x=list(range(1, len(times) + 1)),
                y=times,
                marker_color='#45B7D1'
            )
        ])
        
        fig.update_layout(
            title="Response Time per Query",
            xaxis_title="Query Number",
            yaxis_title="Time (seconds)",
            template="plotly_white"
        )
        
        return fig
    
    @staticmethod
    def create_retrieval_chart(retrieval_counts: List[int]) -> Dict:
        """
        Create retrieval count pie chart
        
        Args:
            retrieval_counts: List of retrieval counts
            
        Returns:
            Plotly figure dict
        """
        import plotly.graph_objects as go
        
        categories = ["0", "1-5", "6-10", "10+"]
        counts = [
            sum(1 for c in retrieval_counts if c == 0),
            sum(1 for c in retrieval_counts if 1 <= c <= 5),
            sum(1 for c in retrieval_counts if 6 <= c <= 10),
            sum(1 for c in retrieval_counts if c > 10)
        ]
        
        fig = go.Figure(data=[
            go.Pie(
                labels=categories,
                values=counts,
                marker=dict(colors=['#FF6B6B', '#4ECDC4', '#45B7D1', '#96CEB4'])
            )
        ])
        
        fig.update_layout(
            title="Retrieval Results Distribution",
            template="plotly_white"
        )
        
        return fig
    
    @staticmethod
    def create_entity_distribution(entities: List[str]) -> Dict:
        """
        Create entity type distribution chart
        
        Args:
            entities: List of entity types
            
        Returns:
            Plotly figure dict
        """
        import plotly.graph_objects as go
        from collections import Counter
        
        counts = Counter(entities)
        
        fig = go.Figure(data=[
            go.Bar(
                x=list(counts.keys()),
                y=list(counts.values()),
                marker_color='#96CEB4'
            )
        ])
        
        fig.update_layout(
            title="Entity Type Distribution",
            xaxis_title="Entity Type",
            yaxis_title="Count",
            template="plotly_white"
        )
        
        return fig


def create_visualizer() -> KnowledgeGraphVisualizer:
    """Factory function to create visualizer"""
    return KnowledgeGraphVisualizer()
