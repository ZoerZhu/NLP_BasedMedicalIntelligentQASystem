"""
Main Pipeline Controller
Orchestrates all modules to implement complete QA workflow
"""

import json
import time
from typing import Dict, Any, List, Optional, Generator

from .llm_client import ChatGLMClient, get_client
from .prompt_engineering import build_prompt, get_fallback_response
from .knowledge_textualizer import triples_to_text, extract_entity_info


class PipelineController:
    """
    QA System Main Controller
    
    Workflow: Input Question -> Build Prompt -> Call LLM -> Return Answer
    """
    
    def __init__(
        self,
        llm_client: ChatGLMClient = None,
        enable_retrieval: bool = False,
        neo4j_driver=None,
        ner_model=None,
        synonym_dict: Dict = None
    ):
        """
        Initialize controller
        
        Args:
            llm_client: LLM client instance
            enable_retrieval: Whether to enable knowledge retrieval
            neo4j_driver: Neo4j driver instance (for retrieval)
            ner_model: NER model instance (for entity extraction)
            synonym_dict: Synonym dictionary (for query standardization)
        """
        self.llm_client = llm_client or get_client(use_mock=True)
        self.enable_retrieval = enable_retrieval
        self.neo4j_driver = neo4j_driver
        self.ner_model = ner_model
        self.synonym_dict = synonym_dict or {}
        
        self.conversation_history = []
        self.max_history = 10
    
    def answer(
        self,
        question: str,
        context_triples: List[tuple] = None,
        use_stream: bool = False
    ) -> Dict[str, Any]:
        """
        Answer user question
        
        Args:
            question: User question
            context_triples: Knowledge context triples (optional)
            use_stream: Whether to use streaming output
            
        Returns:
            dict: Dictionary containing answer and metadata
        """
        start_time = time.time()
        
        prompt_data = build_prompt(question, context_triples)
        
        if use_stream:
            return self._answer_stream(question, prompt_data, start_time)
        else:
            return self._answer_sync(question, prompt_data, start_time)
    
    def _answer_sync(
        self,
        question: str,
        prompt_data: Dict,
        start_time: float
    ) -> Dict[str, Any]:
        """Synchronous answer"""
        # 输出管道处理信息
        print("\n" + "🔵 [Pipeline] 开始处理问答请求")
        print(f"   📋 问题: {question}")
        print(f"   📚 是否有上下文: {'是' if prompt_data.get('has_context') else '否'}")
        if prompt_data.get('has_context'):
            context_triples = getattr(self, '_current_context', None)
            if context_triples:
                print(f"   📊 上下文三元组数量: {len(context_triples)}")
        
        # 调用 LLM
        response = self.llm_client.chat(
            system_prompt=prompt_data["system_prompt"],
            user_prompt=prompt_data["user_prompt"]
        )
        
        elapsed_time = time.time() - start_time
        
        result = {
            "question": question,
            "answer": response.get("content", get_fallback_response()) if response.get("success") else response.get("error"),
            "success": response.get("success", False),
            "has_context": prompt_data["has_context"],
            "elapsed_time": elapsed_time,
            "model": response.get("model", "unknown")
        }
        
        if context_triples := getattr(self, '_current_context', None):
            result["context_info"] = extract_entity_info(context_triples)
        
        # 输出处理结果
        print(f"   ✅ Pipeline处理完成 (总耗时: {elapsed_time:.2f}秒)")
        print(f"   📝 答案长度: {len(result['answer'])} 字符")
        print("🔵 [Pipeline] 处理结束\n")
        
        self._add_to_history(question, result["answer"])
        
        return result
    
    def _answer_stream(
        self,
        question: str,
        prompt_data: Dict,
        start_time: float
    ) -> Generator[str, None, None]:
        """Streaming answer"""
        for chunk in self.llm_client.chat_stream(
            system_prompt=prompt_data["system_prompt"],
            user_prompt=prompt_data["user_prompt"]
        ):
            elapsed_time = time.time() - start_time
            yield json.dumps({
                "chunk": chunk,
                "elapsed_time": elapsed_time
            })
    
    def answer_with_retrieval(
        self,
        question: str,
        use_stream: bool = False
    ) -> Dict[str, Any]:
        """
        Full workflow: Retrieval + Generation
        
        Args:
            question: User question
            use_stream: Whether to use streaming output
            
        Returns:
            dict: Dictionary containing answer and retrieval info
        """
        context_triples = self._retrieve_context(question)
        
        self._current_context = context_triples
        
        result = self.answer(question, context_triples, use_stream)
        
        result["retrieved_triples"] = context_triples
        result["retrieval_count"] = len(context_triples)
        
        return result
    
    def _retrieve_context(self, question: str) -> List[tuple]:
        """
        Retrieve knowledge base for context
        
        Args:
            question: User question
            
        Returns:
            list: Knowledge triples list
        """
        if not self.enable_retrieval or not self.neo4j_driver:
            return []
        
        entities = self._extract_entities(question)
        
        if not entities:
            return []
        
        standardized_entities = self._standardize_entities(entities)
        
        triples = self._query_knowledge_base(standardized_entities)
        
        return triples
    
    def _extract_entities(self, question: str) -> List[str]:
        """Extract entities from question"""
        if not self.ner_model:
            return []
        return self.ner_model.extract(question)
    
    def _standardize_entities(self, entities: List[str]) -> List[str]:
        """Standardize entities"""
        standardized = []
        for entity in entities:
            standard = self.synonym_dict.get(entity, entity)
            standardized.append(standard)
        return standardized
    
    def _query_knowledge_base(self, entities: List[str]) -> List[tuple]:
        """Query knowledge base"""
        if not self.neo4j_driver:
            return []
        
        triples = []
        
        with self.neo4j_driver.session() as session:
            for entity in entities:
                query = """
                MATCH (a {name: $entity})-[r]->(b)
                RETURN a.name as head, type(r) as relation, b.name as tail
                UNION
                MATCH (a)-[r]->(b {name: $entity})
                RETURN a.name as head, type(r) as relation, b.name as tail
                """
                result = session.run(query, entity=entity)
                for record in result:
                    triples.append((
                        record["head"],
                        record["relation"],
                        record["tail"]
                    ))
        
        return triples
    
    def _add_to_history(self, question: str, answer: str):
        """Add conversation to history"""
        self.conversation_history.append({
            "question": question,
            "answer": answer
        })
        
        if len(self.conversation_history) > self.max_history:
            self.conversation_history = self.conversation_history[-self.max_history:]
    
    def get_history(self) -> List[Dict]:
        """Get conversation history"""
        return self.conversation_history
    
    def clear_history(self):
        """Clear conversation history"""
        self.conversation_history = []


def create_pipeline(
    api_key: str = None,
    use_mock: bool = True,
    neo4j_config: Dict = None
) -> PipelineController:
    """
    Factory function to create QA Pipeline
    
    Args:
        api_key: ChatGLM API key
        use_mock: Whether to use mock client
        neo4j_config: Neo4j configuration
        
    Returns:
        PipelineController: Controller instance
    """
    llm_client = get_client(use_mock=use_mock, api_key=api_key)
    
    neo4j_driver = None
    if neo4j_config:
        from neo4j import GraphDatabase
        neo4j_driver = GraphDatabase.driver(
            neo4j_config["uri"],
            auth=(neo4j_config["user"], neo4j_config["password"])
        )
    
    return PipelineController(
        llm_client=llm_client,
        enable_retrieval=bool(neo4j_driver),
        neo4j_driver=neo4j_driver
    )


if __name__ == "__main__":
    pipeline = create_pipeline(use_mock=True)
    
    result = pipeline.answer("What medicine should I take for a cold?")
    print(f"Question: {result['question']}")
    print(f"Answer: {result['answer']}")
    print(f"Time: {result['elapsed_time']:.2f}s")
