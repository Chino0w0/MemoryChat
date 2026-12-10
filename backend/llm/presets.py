"""Settings templates only: no provider or credential is seeded by these defaults."""
from __future__ import annotations

from typing_extensions import TypedDict

from contracts import ProviderProtocol


class ProviderPreset(TypedDict):
    id: str
    name: str
    protocol: ProviderProtocol
    base_url: str
    default_models: list[str]
    requires_key: bool


PROVIDER_PRESETS: list[ProviderPreset] = [
    {"id": "openai", "name": "OpenAI 兼容", "protocol": "openai",
     "base_url": "https://api.openai.com/v1", "default_models": ["gpt-4o-mini"], "requires_key": True},
    {"id": "deepseek", "name": "DeepSeek", "protocol": "deepseek",
     "base_url": "https://api.deepseek.com", "default_models": ["deepseek-chat", "deepseek-reasoner"], "requires_key": True},
    {"id": "gemini", "name": "Gemini", "protocol": "gemini",
     "base_url": "https://generativelanguage.googleapis.com/v1beta/openai",
     "default_models": ["gemini-2.5-flash"], "requires_key": True},
    {"id": "ollama", "name": "本地 Ollama", "protocol": "ollama",
     "base_url": "http://127.0.0.1:11434/v1", "default_models": ["qwen3:4b-instruct-2507-q4_K_M"], "requires_key": False},
    {"id": "siliconflow", "name": "硅基流动", "protocol": "openai",
     "base_url": "https://api.siliconflow.cn/v1", "default_models": ["Qwen/Qwen2.5-7B-Instruct"], "requires_key": True},
]
