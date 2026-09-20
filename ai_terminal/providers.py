"""
Term-AI model providers — three free options, one command to switch.

All three expose OpenAI-compatible chat endpoints, so the same native
client (llm.py) works with each — only the base URL, key env var and
model list differ.

  provider      key env               free key from
  openrouter    OPENROUTER_API_KEY    https://openrouter.ai/settings/keys
  gemini        GEMINI_API_KEY        https://aistudio.google.com/apikey
  groq          GROQ_API_KEY          https://console.groq.com/keys
"""
from __future__ import annotations

PROVIDERS: dict[str, dict] = {
    "openrouter": {
        "label": "OpenRouter",
        "base_url": "https://openrouter.ai/api/v1",
        "key_env": "OPENROUTER_API_KEY",
        "keys_url": "https://openrouter.ai/settings/keys",
        "key_prefix": "sk-or-",
        "signup_hint": ("Sign up free with Google/GitHub — no credit card. "
                        "Free models: ~50 requests/day (1000/day after a "
                        "one-time $10 credit purchase)."),
        "models": [],   # fetched live from the OpenRouter catalog
        "dynamic": True,
    },
    "gemini": {
        "label": "Google Gemini (free tier)",
        "base_url": "https://generativelanguage.googleapis.com/v1beta/openai",
        "key_env": "GEMINI_API_KEY",
        "keys_url": "https://aistudio.google.com/apikey",
        "key_prefix": "AIza",
        "signup_hint": ("Get a FREE key from Google AI Studio with any "
                        "Google account — generous daily limits and vision "
                        "included. No credit card."),
        "models": [
            ("Gemini 2.5 Flash  [1M · Vision]", "gemini-2.5-flash", True),
            ("Gemini 2.5 Flash Lite  [1M · Vision]", "gemini-2.5-flash-lite", True),
            ("Gemini 2.0 Flash  [1M · Vision]", "gemini-2.0-flash", True),
        ],
        "dynamic": False,
    },
    "groq": {
        "label": "Groq (free & ultra-fast)",
        "base_url": "https://api.groq.com/openai/v1",
        "key_env": "GROQ_API_KEY",
        "keys_url": "https://console.groq.com/keys",
        "key_prefix": "gsk_",
        "signup_hint": ("Get a FREE Groq key — Llama models running on "
                        "specialised hardware, extremely fast, generous "
                        "free limits. No credit card."),
        "models": [
            ("Llama 3.3 70B Versatile", "llama-3.3-70b-versatile", False),
            ("Llama 3.1 8B Instant", "llama-3.1-8b-instant", False),
            ("GPT-OSS 120B", "openai/gpt-oss-120b", False),
        ],
        "dynamic": False,
    },
}

PROVIDER_ORDER = ["openrouter", "gemini", "groq"]


def info(provider: str) -> dict:
    """Provider record with safe fallback to OpenRouter."""
    return PROVIDERS.get((provider or "openrouter").lower(),
                         PROVIDERS["openrouter"])


def first_model_id(provider: str) -> str | None:
    """Default model id for static providers; None for dynamic (OpenRouter)."""
    models = info(provider)["models"]
    return models[0][1] if models else None
