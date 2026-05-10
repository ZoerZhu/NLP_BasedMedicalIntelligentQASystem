"""
Prompt Engineering Module

设计两套提示模板：
- 开启 RAG（有知识上下文）时：严格要求仅基于知识库回答
- 关闭 RAG（无知识上下文）时：允许模型基于自身医学常识回答
"""

SYSTEM_PROMPT = """You are a professional medical health Q&A assistant. Your task is to answer user questions based on provided medical knowledge.

Important rules:
1. Must strictly answer questions based on the provided knowledge context
2. If the knowledge context does not contain relevant information, clearly tell the user "Sorry, I could not find relevant information in the knowledge base"
3. Do not fabricate or hallucinate any information not in the knowledge context
4. Answers should be accurate, professional, and concise
5. If the question involves diagnostic advice, remind users to consult a professional doctor
6. All answers must be written in Simplified Chinese (do not respond in any other language)"""


# 无 RAG / 无知识上下文时使用：允许模型基于自身知识回答
NO_CONTEXT_SYSTEM_PROMPT = """You are a professional medical health Q&A assistant.

Important rules:
1. When no knowledge base context is provided, you should answer based on your own medical knowledge and general medical commonsense
2. If the question requires individualized diagnosis or treatment decisions, clearly remind the user to consult a professional doctor
3. Do not fabricate very specific data such as exact drug dosages, probabilities, or lab values; when unsure, explicitly say you are not sure
4. Be accurate, professional, empathetic, and concise
5. All answers must be written in Simplified Chinese (do not respond in any other language)"""


USER_PROMPT_TEMPLATE = """Answer the user's question based on the following medical knowledge.
Your final answer must be written in Simplified Chinese:

【Knowledge Context】
{context}

【User Question】
{question}

Please provide an answer in Chinese based on the above knowledge context."""


NO_CONTEXT_PROMPT = """你是一名专业的医疗健康问答助手。

用户问题如下：
{question}

请直接基于你掌握的一般医学知识和常识，用简体中文回答用户的问题。回答要求：
1. 用通俗、专业且尽量详尽的方式解释相关概念、症状、可能原因或常规处理建议
2. 不要给出具体药物剂量、处方或替代医生做出个体化诊断
3. 对于严重、紧急或存在明显危险信号的问题，要明确提醒用户尽快就医或咨询专业医生
4. 如果确实不确定或超出一般医学常识范围，请坦诚说明自己的不确定性并建议就医"""


def build_prompt(question, context_triples=None, max_context_length=500):
    """
    Build complete prompt
    
    Args:
        question: User question
        context_triples: Knowledge context triples list
        max_context_length: Max context length
        
    Returns:
        dict: Dictionary containing system_prompt and user_prompt
    """
    from .knowledge_textualizer import format_medical_context
    
    # 有检索到的知识上下文 → RAG 模式：严格按知识库回答
    if context_triples:
        context_text = format_medical_context(context_triples, max_context_length)
        user_prompt = USER_PROMPT_TEMPLATE.format(
            context=context_text,
            question=question
        )
        system_prompt = SYSTEM_PROMPT
    else:
        user_prompt = NO_CONTEXT_PROMPT.format(question=question)
        # 无知识上下文 → 非 RAG 模式：允许模型基于自身知识回答
        system_prompt = NO_CONTEXT_SYSTEM_PROMPT
    
    return {
        "system_prompt": system_prompt,
        "user_prompt": user_prompt,
        "has_context": bool(context_triples)
    }


def build_streaming_prompt(question, context_triples=None):
    """
    Build prompt suitable for streaming output
    
    Args:
        question: User question
        context_triples: Knowledge context triples list
        
    Returns:
        dict: Dictionary containing system_prompt and user_prompt
    """
    return build_prompt(question, context_triples)


def get_fallback_response():
    """
    Get response when knowledge base has no results or LLM call fails
    
    Returns:
        str: Friendly prompt message
    """
    return "抱歉，我在知识库中没有找到与您的问题相关的信息。建议您咨询专业医生以获得准确的诊断和治疗建议。"
