import os
import requests
from typing import List, Dict, Any

from src.config import OLLAMA_BASE_URL, OLLAMA_MODEL


class LlamaClient:
    def __init__(self, base_url: str | None = None, model: str | None = None):
        self.base_url = base_url or OLLAMA_BASE_URL
        self.model = model or OLLAMA_MODEL
        self._chat_url = f"{self.base_url}/v1/chat/completions"

    def chat(self, messages: List[Dict[str, str]], temperature: float = 0.2, max_tokens: int = 512) -> str:
        payload: Dict[str, Any] = {
            "model": self.model,
            "messages": messages,
            "temperature": temperature,
            "max_tokens": max_tokens,
        }
        resp = requests.post(self._chat_url, json=payload, timeout=120)
        resp.raise_for_status()
        data = resp.json()
        return data["choices"][0]["message"]["content"]

    def simple_qa(self, system: str, user: str, **kwargs: Any) -> str:
        messages = [
            {"role": "system", "content": system},
            {"role": "user", "content": user},
        ]
        return self.chat(messages, **kwargs)
