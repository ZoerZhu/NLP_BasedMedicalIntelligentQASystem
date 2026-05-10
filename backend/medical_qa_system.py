"""
Complete QA System
Integrates all modules for end-to-end medical Q&A
"""

import time
from typing import Dict, List, Any, Optional

from .pipeline_controller import PipelineController, create_pipeline as create_basic_pipeline
from .neo4j_manager import Neo4jManager, create_neo4j_manager
from .data_importer import MedicalDataImporter, load_sample_data
from .synonym_dict import SynonymDictionary, create_synonym_dict
from .ner_model import create_ner_model, SimpleNER
from .query_builder import KnowledgeRetriever, CypherQueryBuilder
from .llm_client import get_client


class MedicalQASystem:
    """
    Complete Medical Question Answering System
    
    Integrates: NER + Synonym + Retrieval + LLM Generation
    """
    
    def __init__(
        self,
        neo4j_config: Dict = None,
        llm_config: Dict = None,
        ner_config: Dict = None,
        use_mock_llm: bool = True,
        load_sample_knowledge: bool = False
    ):
        """
        Initialize the complete QA system
        
        Args:
            neo4j_config: Neo4j configuration
            llm_config: LLM configuration
            ner_config: NER model configuration
            use_mock_llm: Whether to use mock LLM for testing
            load_sample_knowledge: Whether to load sample medical knowledge
        """
        self.neo4j_config = neo4j_config or {}
        self.llm_config = llm_config or {}
        self.ner_config = ner_config or {}
        self.use_mock_llm = use_mock_llm
        
        self.neo4j_manager = None
        self.ner_model = None
        self.synonym_dict = None
        self.retriever = None
        self.pipeline = None
        
        self._initialize_components()
        
        if load_sample_knowledge:
            self._load_sample_knowledge()
    
    def _initialize_components(self):
        """Initialize all components"""
        self.neo4j_manager = create_neo4j_manager(self.neo4j_config)
        
        if self.neo4j_manager.connect():
            print("Neo4j connected successfully")
        else:
            print("Warning: Neo4j connection failed")
        
        self.ner_model = create_ner_model(
            use_pretrained=self.ner_config.get("use_pretrained", False)
        )
        
        self.synonym_dict = create_synonym_dict()
        
        if self.neo4j_manager.driver:
            query_builder = CypherQueryBuilder()
            self.retriever = KnowledgeRetriever(self.neo4j_manager, query_builder)
        
        self.pipeline = create_basic_pipeline(
            api_key=self.llm_config.get("api_key"),
            use_mock=self.use_mock_llm,
            neo4j_config=self.neo4j_config if self.neo4j_config else None
        )
        
        if hasattr(self.pipeline, 'ner_model'):
            self.pipeline.ner_model = self.ner_model
        
        if hasattr(self.pipeline, 'synonym_dict'):
            self.pipeline.synonym_dict = self.synonym_dict.to_dict() if hasattr(self.synonym_dict, 'to_dict') else {}
    
    def _load_sample_knowledge(self):
        """Load sample medical knowledge into database"""
        if not self.neo4j_manager.driver:
            print("Cannot load sample knowledge: Neo4j not connected")
            return
        
        triples = load_sample_data()
        
        importer = MedicalDataImporter(self.neo4j_manager)
        stats = importer.import_triples(triples)
        
        print(f"Loaded {stats['success']} triples, {stats['entities_created']} entities")
    
    def ask(self, question: str, use_rag: bool = True) -> Dict[str, Any]:
        """
        Ask a question to the system
        
        Args:
            question: User question
            use_rag: Whether to use RAG (retrieval + generation)
            
        Returns:
            Dictionary containing answer and metadata
        """
        start_time = time.time()
        
        print("\n" + "=" * 80)
        print("🚀 [QA System] 开始处理用户问题")
        print("=" * 80)
        print(f"❓ 用户问题: {question}")
        print(f"🔍 RAG模式: {'启用' if use_rag else '禁用'}")
        print("-" * 80)
        
        # 实体提取
        print("📌 [步骤1] 实体识别...")
        entities = self._extract_entities(question)
        print(f"   ✅ 识别到 {len(entities)} 个实体: {entities if entities else '无'}")
        
        # 实体标准化
        print("📌 [步骤2] 实体标准化...")
        standardized_entities = self._standardize_entities(entities)
        if standardized_entities != entities:
            print(f"   ✅ 标准化结果: {standardized_entities}")
        else:
            print(f"   ✅ 无需标准化")
        
        # 知识检索
        context_triples = []
        if use_rag and self.retriever and self.neo4j_manager.driver:
            print("📌 [步骤3] 知识库检索...")
            try:
                context_triples = self.retriever.retrieve(standardized_entities)
                print(f"   ✅ 检索到 {len(context_triples)} 个相关三元组")
                if context_triples:
                    print(f"   📊 三元组示例: {context_triples[0] if len(context_triples) > 0 else ''}")
            except Exception as e:
                print(f"   ❌ 检索错误: {e}")
                context_triples = []
        elif not use_rag:
            print("📌 [步骤3] 知识库检索: 跳过（RAG已禁用）")
        elif not self.retriever:
            print("📌 [步骤3] 知识库检索: 跳过（检索器未初始化）")
        elif not self.neo4j_manager.driver:
            print("📌 [步骤3] 知识库检索: 跳过（Neo4j未连接）")
        
        # LLM 生成答案
        print("📌 [步骤4] LLM生成答案...")
        result = self.pipeline.answer(question, context_triples)
        
        result["extracted_entities"] = entities
        result["standardized_entities"] = standardized_entities
        result["retrieved_count"] = len(context_triples)
        result["total_time"] = time.time() - start_time
        
        print("-" * 80)
        print(f"✅ [QA System] 处理完成")
        print(f"   ⏱️  总耗时: {result['total_time']:.2f}秒")
        print(f"   📊 检索三元组数: {result['retrieved_count']}")
        print(f"   ✅ 生成成功: {'是' if result.get('success') else '否'}")
        print("=" * 80 + "\n")
        
        return result
    
    def _extract_entities(self, question: str) -> List[str]:
        """Extract entities from question"""
        return self.ner_model.extract(question)
    
    def _standardize_entities(self, entities: List[str]) -> List[str]:
        """Standardize entities using synonym dictionary"""
        if hasattr(self.synonym_dict, 'standardize'):
            return self.synonym_dict.standardize(entities)
        return entities
    
    def search_knowledge(self, keyword: str) -> List[Dict]:
        """
        Search knowledge base by keyword
        
        Args:
            keyword: Search keyword
            
        Returns:
            List of matching entities
        """
        if not self.retriever:
            return []
        
        entities = self.retriever.search_by_keyword(keyword)
        
        results = []
        for entity in entities:
            context = self.retriever.retrieve_with_context(entity)
            results.append(context)
        
        return results
    
    def get_entity_info(self, entity: str) -> Dict:
        """
        Get detailed information about an entity
        
        Args:
            entity: Entity name
            
        Returns:
            Entity information dictionary
        """
        if not self.retriever:
            return {}
        
        return self.retriever.retrieve_with_context(entity)
    
    def get_system_stats(self) -> Dict:
        """Get system statistics"""
        stats = {
            "neo4j_connected": bool(self.neo4j_manager.driver),
            "neo4j_uri": getattr(self.neo4j_manager, "uri", None),
            "neo4j_user": getattr(self.neo4j_manager, "user", None),
            "neo4j_error": getattr(self.neo4j_manager, "last_error", None),
            "ner_model_loaded": bool(self.ner_model),
            "synonym_count": len(self.synonym_dict.get_all_standard_terms()) if hasattr(self.synonym_dict, 'get_all_standard_terms') else 0
        }
        
        if self.neo4j_manager.driver:
            try:
                db_stats = self.neo4j_manager.get_stats()
                stats.update(db_stats)
            except Exception as e:
                stats["neo4j_connected"] = False
                stats["neo4j_error"] = str(e)
                stats["nodes"] = 0
                stats["relationships"] = 0
        
        return stats
    
    def close(self):
        """Close all connections"""
        if self.neo4j_manager:
            self.neo4j_manager.close()


def create_qa_system(config: Dict = None) -> MedicalQASystem:
    """
    Factory function to create the complete QA system
    
    Args:
        config: System configuration
        
    Returns:
        MedicalQASystem instance
    """
    config = config or {}
    
    return MedicalQASystem(
        neo4j_config=config.get("neo4j"),
        llm_config=config.get("llm"),
        ner_config=config.get("ner"),
        use_mock_llm=config.get("use_mock_llm", True),
        load_sample_knowledge=config.get("load_sample_knowledge", False)
    )


if __name__ == "__main__":
    qa_system = create_qa_system({
        "use_mock_llm": True,
        "load_sample_knowledge": True
    })
    
    result = qa_system.ask("感冒有哪些症状?")
    print(f"\nQuestion: {result['question']}")
    print(f"Answer: {result['answer']}")
    print(f"Entities: {result['extracted_entities']}")
    print(f"Retrieved: {result['retrieved_count']} triples")
    print(f"Time: {result['total_time']:.2f}s")
    
    qa_system.close()
