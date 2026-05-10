"""
Main Application Entry Point
"""

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from backend.medical_qa_system import create_qa_system
from backend.config import get_system_config


def main():
    """Main entry point"""
    print("=" * 50)
    print("Medical Knowledge Q&A System")
    print("=" * 50)
    
    config = get_system_config()
    
    qa_system = create_qa_system(config)
    
    print("\nSystem initialized successfully!")
    print("Type 'quit' or 'exit' to exit\n")
    
    while True:
        try:
            question = input("You: ")
            
            if question.lower() in ['quit', 'exit']:
                break
            
            if not question.strip():
                continue
            
            result = qa_system.ask(question, use_rag=True)
            
            print(f"\nAnswer: {result.get('answer', 'No answer')}")
            print(f"Entities: {result.get('extracted_entities', [])}")
            print(f"Retrieved: {result.get('retrieved_count', 0)} triples")
            print(f"Time: {result.get('elapsed_time', 0):.2f}s")
            print()
            
        except KeyboardInterrupt:
            break
        except Exception as e:
            print(f"Error: {e}")
    
    qa_system.close()
    print("\nGoodbye!")


if __name__ == "__main__":
    main()
