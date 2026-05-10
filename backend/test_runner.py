"""
Test and Validation Module
Functional testing, ablation experiments, and performance testing
"""

import time
import json
from typing import Dict, List, Tuple
from datetime import datetime


class TestRunner:
    """Test Runner for QA System"""
    
    TEST_QUESTIONS = [
        {
            "question": "感冒有什么症状?",
            "category": "symptom",
            "expected_entities": ["感冒"]
        },
        {
            "question": "肺炎有哪些并发症?",
            "category": "complication",
            "expected_entities": ["肺炎"]
        },
        {
            "question": "高血压用什么药物治疗?",
            "category": "drug",
            "expected_entities": ["高血压"]
        },
        {
            "question": "糖尿病的预防措施有哪些?",
            "category": "prevention",
            "expected_entities": ["糖尿病"]
        },
        {
            "question": "心脏病需要做什么检查?",
            "category": "exam",
            "expected_entities": ["心脏病"]
        },
        {
            "question": "脑卒中的治疗方法?",
            "category": "treatment",
            "expected_entities": ["脑卒中"]
        },
        {
            "question": "引起肺炎的原因是什么?",
            "category": "cause",
            "expected_entities": ["肺炎"]
        },
        {
            "question": "感冒和肺炎有什么区别?",
            "category": "comparison",
            "expected_entities": ["感冒", "肺炎"]
        },
        {
            "question": "降压药有什么副作用?",
            "category": "side_effect",
            "expected_entities": ["降压药"]
        },
        {
            "question": "如何诊断高血压?",
            "category": "diagnosis",
            "expected_entities": ["高血压"]
        },
        {
            "question": "发烧咳嗽怎么办?",
            "category": "symptom",
            "expected_entities": ["发烧", "咳嗽"]
        },
        {
            "question": "阿司匹林用于治疗什么疾病?",
            "category": "drug",
            "expected_entities": ["阿司匹林"]
        }
    ]
    
    def __init__(self, qa_system):
        """
        Initialize test runner
        
        Args:
            qa_system: QA system instance
        """
        self.qa_system = qa_system
        self.results = []
    
    def run_functional_tests(self) -> Dict:
        """
        Run functional tests
        
        Returns:
            Test results dictionary
        """
        print("\n" + "=" * 50)
        print("Running Functional Tests")
        print("=" * 50)
        
        passed = 0
        failed = 0
        
        for test in self.TEST_QUESTIONS:
            question = test["question"]
            category = test["category"]
            
            try:
                result = self.qa_system.ask(question, use_rag=True)
                
                success = self._verify_result(result, test)
                
                if success:
                    passed += 1
                    status = "PASS"
                else:
                    failed += 1
                    status = "FAIL"
                
                self.results.append({
                    "question": question,
                    "category": category,
                    "status": status,
                    "result": result
                })
                
                print(f"[{status}] {question}")
                
            except Exception as e:
                failed += 1
                print(f"[ERROR] {question}: {e}")
                self.results.append({
                    "question": question,
                    "category": category,
                    "status": "ERROR",
                    "error": str(e)
                })
        
        return {
            "total": len(self.TEST_QUESTIONS),
            "passed": passed,
            "failed": failed,
            "pass_rate": f"{passed / len(self.TEST_QUESTIONS) * 100:.1f}%"
        }
    
    def _verify_result(self, result: Dict, test: Dict) -> bool:
        """Verify test result"""
        if not result.get("answer"):
            return False
        
        if not result.get("success"):
            return False
        
        return True
    
    def run_ablation_study(self) -> Dict:
        """
        Run ablation experiment comparing RAG vs non-RAG
        
        Returns:
            Ablation study results
        """
        print("\n" + "=" * 50)
        print("Running Ablation Study")
        print("=" * 50)
        
        questions = [
            "感冒有什么症状?",
            "高血压用什么药?",
            "糖尿病的并发症有哪些?"
        ]
        
        results = []
        
        for question in questions:
            print(f"\nQuestion: {question}")
            
            result_with_rag = self.qa_system.ask(question, use_rag=True)
            print(f"  With RAG: {result_with_rag.get('answer', '')[:50]}...")
            print(f"  Retrieved: {result_with_rag.get('retrieved_count', 0)} triples")
            
            result_without_rag = self.qa_system.ask(question, use_rag=False)
            print(f"  Without RAG: {result_without_rag.get('answer', '')[:50]}...")
            
            results.append({
                "question": question,
                "with_rag": {
                    "answer": result_with_rag.get("answer"),
                    "retrieved_count": result_with_rag.get("retrieved_count", 0),
                    "elapsed_time": result_with_rag.get("elapsed_time", 0)
                },
                "without_rag": {
                    "answer": result_without_rag.get("answer"),
                    "elapsed_time": result_without_rag.get("elapsed_time", 0)
                }
            })
        
        return {
            "results": results,
            "analysis": "RAG provides context-aware answers based on knowledge base"
        }
    
    def run_performance_tests(self) -> Dict:
        """
        Run performance tests
        
        Returns:
            Performance test results
        """
        print("\n" + "=" * 50)
        print("Running Performance Tests")
        print("=" * 50)
        
        questions = self.TEST_QUESTIONS[:5]
        
        response_times = []
        retrieval_times = []
        
        for test in questions:
            start = time.time()
            result = self.qa_system.ask(test["question"], use_rag=True)
            elapsed = time.time() - start
            
            response_times.append(elapsed)
            retrieval_times.append(result.get("retrieved_count", 0))
            
            print(f"Question: {test['question'][:20]}...")
            print(f"  Response time: {elapsed:.3f}s")
            print(f"  Retrieval count: {result.get('retrieved_count', 0)}")
        
        avg_response_time = sum(response_times) / len(response_times)
        avg_retrieval_count = sum(retrieval_times) / len(retrieval_times)
        
        return {
            "total_queries": len(questions),
            "average_response_time": f"{avg_response_time:.3f}s",
            "min_response_time": f"{min(response_times):.3f}s",
            "max_response_time": f"{max(response_times):.3f}s",
            "average_retrieval_count": f"{avg_retrieval_count:.1f}"
        }
    
    def generate_report(self) -> str:
        """
        Generate test report
        
        Returns:
            Report string
        """
        report = []
        report.append("\n" + "=" * 60)
        report.append("TEST REPORT")
        report.append(f"Generated at: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
        report.append("=" * 60)
        
        for result in self.results:
            report.append(f"\nQuestion: {result.get('question')}")
            report.append(f"Category: {result.get('category')}")
            report.append(f"Status: {result.get('status')}")
        
        return "\n".join(report)
    
    def save_results(self, filename: str = "test_results.json"):
        """
        Save test results to file
        
        Args:
            filename: Output filename
        """
        with open(filename, 'w', encoding='utf-8') as f:
            json.dump({
                "test_results": self.results,
                "timestamp": datetime.now().isoformat()
            }, f, ensure_ascii=False, indent=2)
        
        print(f"\nResults saved to {filename}")


def run_all_tests(qa_system):
    """
    Run all tests
    
    Args:
        qa_system: QA system instance
    """
    runner = TestRunner(qa_system)
    
    functional_results = runner.run_functional_tests()
    print(f"\nFunctional Tests: {functional_results['passed']}/{functional_results['total']} passed")
    
    ablation_results = runner.run_ablation_study()
    
    performance_results = runner.run_performance_tests()
    print(f"\nAverage Response Time: {performance_results['average_response_time']}")
    
    runner.save_results("test_results.json")
    
    return {
        "functional": functional_results,
        "ablation": ablation_results,
        "performance": performance_results
    }


if __name__ == "__main__":
    from medical_qa_system import create_qa_system
    
    qa = create_qa_system({"use_mock_llm": True})
    
    results = run_all_tests(qa)
    
    print("\nTest completed!")
