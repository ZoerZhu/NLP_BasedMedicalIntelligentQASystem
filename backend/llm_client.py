"""
ChatGLM API Client Module
Use native requests library to call ChatGLM LLM interface
"""

import json
import requests
import time
from typing import Optional, Generator, Dict, Any


class ChatGLMClient:
    """ChatGLM API Client"""
    
    def __init__(
        self,
        api_key: str = None,
        base_url: str = "https://open.bigmodel.cn/api/paas/v4",
        model: str = "glm-4",
        timeout: int = 60
    ):
        """
        Initialize ChatGLM client
        
        Args:
            api_key: API key
            base_url: API base URL
            model: Model name
            timeout: Request timeout in seconds
        """
        self.api_key = api_key or self._load_api_key()
        self.base_url = base_url
        self.model = model
        self.timeout = timeout
    
    def _load_api_key(self) -> str:
        """Load API key from environment or config"""
        import os
        return os.environ.get("CHATGLM_API_KEY", "")
    
    def _get_headers(self) -> Dict[str, str]:
        """Build request headers"""
        return {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json"
        }
    
    def chat(
        self,
        system_prompt: str,
        user_prompt: str,
        temperature: float = 0.7,
        max_tokens: int = 1024,
        top_p: float = 0.9
    ) -> Dict[str, Any]:
        """
        Non-streaming chat
        
        Args:
            system_prompt: System prompt
            user_prompt: User prompt
            temperature: Temperature parameter
            max_tokens: Max tokens
            top_p: Top p parameter
            
        Returns:
            dict: Response containing answer
        """
        url = f"{self.base_url}/chat/completions"
        
        payload = {
            "model": self.model,
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt}
            ],
            "temperature": temperature,
            "max_tokens": max_tokens,
            "top_p": top_p
        }
        
        # 输出调用信息
        print("\n" + "=" * 80)
        print("🤖 [LLM调用] 开始调用模型")
        print("=" * 80)
        print(f"📌 模型: {self.model}")
        print(f"🌐 API地址: {url}")
        print(f"📝 System Prompt长度: {len(system_prompt)} 字符")
        print(f"💬 User Prompt长度: {len(user_prompt)} 字符")
        print(f"⚙️  参数: temperature={temperature}, max_tokens={max_tokens}, top_p={top_p}")
        print("-" * 80)
        
        start_time = time.time()
        
        try:
            print("📤 发送请求中...")
            response = requests.post(
                url,
                headers=self._get_headers(),
                json=payload,
                timeout=self.timeout
            )
            
            elapsed_time = time.time() - start_time
            print(f"⏱️  请求耗时: {elapsed_time:.2f}秒")
            print(f"📊 HTTP状态码: {response.status_code}")
            
            response.raise_for_status()
            result = response.json()
            
            # 解析响应
            content = result["choices"][0]["message"]["content"]
            usage = result.get("usage", {})
            model_name = result.get("model", self.model)
            
            # 输出响应信息
            print("-" * 80)
            print("✅ [LLM调用] 调用成功")
            print(f"📌 返回模型: {model_name}")
            print(f"📊 Token使用:")
            print(f"   - Prompt Tokens: {usage.get('prompt_tokens', 'N/A')}")
            print(f"   - Completion Tokens: {usage.get('completion_tokens', 'N/A')}")
            print(f"   - Total Tokens: {usage.get('total_tokens', 'N/A')}")
            print(f"📝 响应内容长度: {len(content)} 字符")
            print(f"📄 响应内容预览: {content[:100]}..." if len(content) > 100 else f"📄 响应内容: {content}")
            print("=" * 80 + "\n")
            
            return {
                "success": True,
                "content": content,
                "usage": usage,
                "model": model_name
            }
        except requests.exceptions.RequestException as e:
            elapsed_time = time.time() - start_time
            print("-" * 80)
            print(f"❌ [LLM调用] 调用失败 (耗时: {elapsed_time:.2f}秒)")
            print(f"🔴 错误类型: RequestException")
            print(f"📋 错误信息: {str(e)}")
            print("=" * 80 + "\n")
            return {
                "success": False,
                "error": str(e),
                "content": None
            }
        except (KeyError, json.JSONDecodeError) as e:
            elapsed_time = time.time() - start_time
            print("-" * 80)
            print(f"❌ [LLM调用] 响应解析失败 (耗时: {elapsed_time:.2f}秒)")
            print(f"🔴 错误类型: ParseError")
            print(f"📋 错误信息: {str(e)}")
            print("=" * 80 + "\n")
            return {
                "success": False,
                "error": f"Response parse error: {str(e)}",
                "content": None
            }
    
    def chat_stream(
        self,
        system_prompt: str,
        user_prompt: str,
        temperature: float = 0.7,
        max_tokens: int = 1024,
        top_p: float = 0.9
    ) -> Generator[str, None, None]:
        """
        Streaming chat
        
        Args:
            system_prompt: System prompt
            user_prompt: User prompt
            temperature: Temperature parameter
            max_tokens: Max tokens
            top_p: Top p parameter
            
        Yields:
            str: Text chunks for streaming output
        """
        url = f"{self.base_url}/chat/completions"
        
        payload = {
            "model": self.model,
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt}
            ],
            "temperature": temperature,
            "max_tokens": max_tokens,
            "top_p": top_p,
            "stream": True
        }
        
        # 输出流式调用信息
        print("\n" + "=" * 80)
        print("🤖 [LLM流式调用] 开始调用模型")
        print("=" * 80)
        print(f"📌 模型: {self.model}")
        print(f"🌐 API地址: {url}")
        print(f"📝 System Prompt长度: {len(system_prompt)} 字符")
        print(f"💬 User Prompt长度: {len(user_prompt)} 字符")
        print(f"⚙️  参数: temperature={temperature}, max_tokens={max_tokens}, top_p={top_p}")
        print("-" * 80)
        print("📤 发送流式请求中...")
        
        start_time = time.time()
        chunk_count = 0
        
        try:
            response = requests.post(
                url,
                headers=self._get_headers(),
                json=payload,
                timeout=self.timeout,
                stream=True
            )
            response.raise_for_status()
            
            print("✅ 连接成功，开始接收流式数据...")
            print("-" * 80)
            
            for line in response.iter_lines():
                if line:
                    line = line.decode('utf-8')
                    if line.startswith('data: '):
                        data = line[6:]
                        if data == '[DONE]':
                            elapsed_time = time.time() - start_time
                            print("-" * 80)
                            print(f"✅ [LLM流式调用] 完成 (耗时: {elapsed_time:.2f}秒, 共接收 {chunk_count} 个数据块)")
                            print("=" * 80 + "\n")
                            break
                        try:
                            json_data = json.loads(data)
                            content = json_data.get("choices", [{}])[0].get("delta", {}).get("content", "")
                            if content:
                                chunk_count += 1
                                yield content
                        except json.JSONDecodeError:
                            continue
            
        except requests.exceptions.RequestException as e:
            elapsed_time = time.time() - start_time
            print("-" * 80)
            print(f"❌ [LLM流式调用] 调用失败 (耗时: {elapsed_time:.2f}秒)")
            print(f"🔴 错误信息: {str(e)}")
            print("=" * 80 + "\n")
            yield f"[Error: {str(e)}]"
    
    def test_connection(self) -> bool:
        """
        Test API connection
        
        Returns:
            bool: Whether connection is successful
        """
        result = self.chat(
            system_prompt="You are a test assistant",
            user_prompt="Hello",
            max_tokens=10
        )
        return result.get("success", False)


class MockChatGLMClient:
    """Mock client for testing"""
    
    def __init__(self, mock_response: str = "This is a test response"):
        self.mock_response = mock_response
    
    def chat(
        self,
        system_prompt: str,
        user_prompt: str,
        temperature: float = 0.7,
        max_tokens: int = 1024,
        top_p: float = 0.9
    ) -> Dict[str, Any]:
        # 输出 Mock 调用信息
        print("\n" + "=" * 80)
        print("🤖 [LLM调用] Mock模式 - 开始调用模型")
        print("=" * 80)
        print(f"📌 模型: mock-model (测试模式)")
        print(f"📝 System Prompt长度: {len(system_prompt)} 字符")
        print(f"💬 User Prompt长度: {len(user_prompt)} 字符")
        print(f"⚙️  参数: temperature={temperature}, max_tokens={max_tokens}, top_p={top_p}")
        print("-" * 80)
        print("📤 使用Mock响应（跳过实际API调用）")
        print("-" * 80)
        print("✅ [LLM调用] Mock调用成功")
        print(f"📌 返回模型: mock-model")
        print(f"📊 Token使用: Prompt=100, Completion=50, Total=150")
        print(f"📝 响应内容: {self.mock_response}")
        print("=" * 80 + "\n")
        
        return {
            "success": True,
            "content": self.mock_response,
            "usage": {"prompt_tokens": 100, "completion_tokens": 50},
            "model": "mock-model"
        }
    
    def chat_stream(
        self,
        system_prompt: str,
        user_prompt: str,
        temperature: float = 0.7,
        max_tokens: int = 1024,
        top_p: float = 0.9
    ) -> Generator[str, None, None]:
        for char in self.mock_response:
            yield char
    
    def test_connection(self) -> bool:
        return True


def get_client(use_mock: bool = False, **kwargs) -> Any:
    """
    Get LLM client
    
    Args:
        use_mock: Whether to use mock client
        **kwargs: Parameters to pass to client
        
    Returns:
        ChatGLMClient or MockChatGLMClient
    """
    if use_mock:
        return MockChatGLMClient()
    return ChatGLMClient(**kwargs)
