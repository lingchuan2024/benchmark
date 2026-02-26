import os
import requests
import time
import base64
import json
from typing import Optional, Dict, Any, List
from abc import ABC, abstractmethod

class ModelProvider(ABC):
    def __init__(self, api_key: str, model_name: str, base_url: Optional[str] = None):
        self.api_key = api_key
        self.model_name = model_name
        self.base_url = base_url or "https://api.openai.com/v1"
        self.headers = {
            "Authorization": f"Bearer {api_key}",
            "Content-Type": "application/json"
        }

    @abstractmethod
    def generate(self, prompt: str, image_url: Optional[str] = None) -> str:
        """
        Sends a request to the model API.
        
        Args:
            prompt: The user query.
            image_url: URL or base64 data URI of the image.
            
        Returns:
            The raw text response from the model.
        """
        pass

    def _retry_request(self, func, *args, max_retries: int = 3, **kwargs):
        """Helper to retry API calls on transient errors."""
        for attempt in range(max_retries):
            try:
                return func(*args, **kwargs)
            except (requests.exceptions.RequestException, TimeoutError) as e:
                if attempt == max_retries - 1:
                    raise e
                time.sleep(2 ** attempt)  # Exponential backoff

class OpenAICompatibleProvider(ModelProvider):
    """
    Generic provider for OpenAI-compatible APIs (DeepSeek, GLM-4V via OpenAI format, etc.)
    """
    def generate(self, prompt: str, image_url: Optional[str] = None) -> str:
        messages = [{"role": "user", "content": []}]
        
        if image_url:
            messages[0]["content"].append({
                "type": "image_url",
                "image_url": {"url": image_url}
            })
            
        messages[0]["content"].append({
            "type": "text",
            "text": prompt
        })

        payload = {
            "model": self.model_name,
            "messages": messages,
            "max_tokens": 1024,
            "temperature": 0.1  # Low temp for deterministic answers
        }

        def _make_request():
            resp = requests.post(
                f"{self.base_url}/chat/completions",
                headers=self.headers,
                json=payload,
                timeout=60
            )
            resp.raise_for_status()
            return resp.json()

        try:
            result = self._retry_request(_make_request)
            return result["choices"][0]["message"]["content"]
        except Exception as e:
            print(f"Error calling model {self.model_name}: {e}")
            return ""

class QwenProvider(ModelProvider):
    """
    Special handling for DashScope (Aliyun) if using their SDK or specific API format.
    Here we assume DashScope's OpenAI-compatible endpoint for simplicity, 
    but we can override if needed.
    """
    def __init__(self, api_key: str, model_name: str = "qwen-vl-max"):
        super().__init__(api_key, model_name, base_url="https://dashscope.aliyuncs.com/compatible-mode/v1")

    def generate(self, prompt: str, image_url: Optional[str] = None) -> str:
        # DashScope supports OpenAI format perfectly for Qwen-VL
        return OpenAICompatibleProvider.generate(self, prompt, image_url)

class ZhipuProvider(ModelProvider):
    """
    ZhipuAI (GLM-4V) provider. 
    They also support OpenAI SDK now, but let's be explicit with the endpoint.
    """
    def __init__(self, api_key: str, model_name: str = "glm-4v"):
        super().__init__(api_key, model_name, base_url="https://open.bigmodel.cn/api/paas/v4")

    def generate(self, prompt: str, image_url: Optional[str] = None) -> str:
        return OpenAICompatibleProvider.generate(self, prompt, image_url)

class DeepSeekProvider(ModelProvider):
    """
    DeepSeek provider.
    Note: The public 'deepseek-chat' (V3) API is currently text-only.
    To use DeepSeek-VL, you usually need to run it locally (e.g. via vLLM) and point to that endpoint.
    """
    def __init__(self, api_key: str, model_name: str = "deepseek-chat", base_url: str = "https://api.deepseek.com"):
        # Allow overriding base_url for local deployment (e.g., http://localhost:8000/v1)
        super().__init__(api_key, model_name, base_url=base_url)

    def generate(self, prompt: str, image_url: Optional[str] = None) -> str:
        # Check if we are using the public API with an image
        if image_url and "api.deepseek.com" in self.base_url:
            print(f"WARNING: The public DeepSeek API ({self.base_url}) currently does not support image inputs.")
            print("To benchmark DeepSeek-VL, please deploy it locally (e.g. with vLLM) and set --base-url.")
            # We proceed anyway, but it will likely fail or ignore the image
            
        return OpenAICompatibleProvider.generate(self, prompt, image_url)

class YiProvider(ModelProvider):
    """
    Yi-VL (01.AI) provider.
    Model: 'yi-vision'
    """
    def __init__(self, api_key: str, model_name: str = "yi-vision"):
        super().__init__(api_key, model_name, base_url="https://api.lingyiwanwu.com/v1")

    def generate(self, prompt: str, image_url: Optional[str] = None) -> str:
        return OpenAICompatibleProvider.generate(self, prompt, image_url)

class StepFunProvider(ModelProvider):
    """
    StepFun (Step-1V) provider.
    Model: 'step-1v-8k'
    """
    def __init__(self, api_key: str, model_name: str = "step-1v-8k"):
        super().__init__(api_key, model_name, base_url="https://api.stepfun.com/v1")

    def generate(self, prompt: str, image_url: Optional[str] = None) -> str:
        return OpenAICompatibleProvider.generate(self, prompt, image_url)

class SiliconFlowProvider(ModelProvider):
    """
    SiliconFlow (Aggregated API for Open Source Models).
    Supports:
      - 'Qwen/Qwen2-VL-72B-Instruct'
      - 'OpenGVLab/InternVL2-26B'
      - 'deepseek-ai/deepseek-vl-7b-chat' (if available)
      - 'Pro/Qwen/Qwen2-VL-7B-Instruct' (Pro tier)
    """
    def __init__(self, api_key: str, model_name: str):
        # SiliconFlow's base URL is consistent
        super().__init__(api_key, model_name, base_url="https://api.siliconflow.cn/v1")

    def generate(self, prompt: str, image_url: Optional[str] = None) -> str:
        return OpenAICompatibleProvider.generate(self, prompt, image_url)

def get_provider(model_name: str, api_key: str, base_url: Optional[str] = None) -> ModelProvider:
    lower_name = model_name.lower()
    
    # 0. If explicit base_url is provided, trust it and use Generic OpenAI Provider
    if base_url:
        return OpenAICompatibleProvider(api_key, model_name, base_url=base_url)

    # 1. SiliconFlow Priority Check (Most comprehensive aggregator)
    # Check for common SiliconFlow model patterns (containing slash usually means HF repo format)
    # Examples: "Qwen/Qwen2-VL-72B", "OpenGVLab/InternVL2-26B", "Pro/..."
    if "/" in model_name:
        return SiliconFlowProvider(api_key, model_name)

    # 2. Check explicit provider names
    if "yi-" in lower_name:
        return YiProvider(api_key, model_name)
    elif "step-" in lower_name:
        return StepFunProvider(api_key, model_name)
    elif "internvl" in lower_name or "silicon" in lower_name:
        return SiliconFlowProvider(api_key, model_name)
        
    # 3. Check standard providers
    elif "qwen" in lower_name:
        # If user just says "qwen-vl-max" without slash, assume DashScope unless using SiliconFlow key
        # But if they use SiliconFlow models, they usually have the full name.
        return QwenProvider(api_key, model_name)
    elif "glm" in lower_name:
        return ZhipuProvider(api_key, model_name)
    elif "deepseek" in lower_name:
        return DeepSeekProvider(api_key, model_name)
    else:
        # Default to generic OpenAI
        return OpenAICompatibleProvider(api_key, model_name)
