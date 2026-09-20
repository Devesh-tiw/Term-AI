"""
Term-AI configuration management.

Lives in ~/.term-ai/config.json so it survives pip installs/upgrades and
works identically whether run from source or from the PyPI package.
"""
from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

def app_dir() -> Path:
    """Data dir (~/.term-ai) — resolved at CALL time so tests and custom
    installs can redirect it via $TERM_AI_HOME."""
    return Path(os.environ.get("TERM_AI_HOME", str(Path.home() / ".term-ai")))


def config_file() -> Path:
    return app_dir() / "config.json"


def db_file() -> Path:
    return app_dir() / "term_ai.db"


def export_dir() -> Path:
    return app_dir() / "exports"

DEFAULTS: dict[str, Any] = {
    # Provider: openrouter | gemini | groq (see providers.py)
    "provider": "openrouter",
    # Persona
    "assistant_name": "Term-AI",
    "user_name": None,                # auto-learned from chat when None
    # Model routing
    "default_model": None,            # None = pick best free model at launch
    "temperature": 0.7,
    "max_reply_tokens": None,         # None = model default
    # Autonomous agent
    "agent_max_steps": 12,
    "agent_confirm_dangerous": True,  # always confirm risky shell commands
    # Conversation / memory
    "context_token_limit": 7000,      # ~chars/4; compaction threshold
    "memory_extract_every": 3,        # extract memories every N exchanges
    "memory_recall_top_k": 12,
    # Voice
    "tts_voice": "en-US-AriaNeural",
    "tts_auto_listen": False,         # hands-free: re-open mic after each reply
    # Integrations
    "music_service": "spotify",       # spotify | youtube
    # Scheduler
    "reminder_poll_seconds": 15,
    # Developer
    "debug": False,
}


class Config:
    """Simple attribute-style config persisted to JSON, with defaults."""

    def __init__(self, path: Path | None = None):
        self.path = Path(path) if path else config_file()
        self._data: dict[str, Any] = dict(DEFAULTS)
        self.load()

    # ------------------------------------------------------------------
    def load(self) -> None:
        if self.path.exists():
            try:
                stored = json.loads(self.path.read_text(encoding="utf-8"))
                if isinstance(stored, dict):
                    # keep unknown keys so downgrades don't lose settings
                    merged = dict(DEFAULTS)
                    merged.update(stored)
                    self._data = merged
            except (json.JSONDecodeError, OSError):
                pass  # corrupt file → fall back to defaults

    def save(self) -> None:
        try:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            self.path.write_text(
                json.dumps(self._data, indent=2, ensure_ascii=False) + "\n",
                encoding="utf-8",
            )
        except OSError:
            pass

    # ------------------------------------------------------------------
    def __getattr__(self, name: str) -> Any:
        try:
            return self.__dict__["_data"][name]
        except KeyError:
            raise AttributeError(name)

    def __setattr__(self, name: str, value: Any) -> None:
        if name in {"path", "_data"}:
            self.__dict__[name] = value
            return
        self._data[name] = value

    def as_dict(self) -> dict[str, Any]:
        return dict(self._data)

    def update(self, key: str, value: Any) -> None:
        self._data[key] = value
        self.save()


# Singleton used across the app
_config: Config | None = None


def get_config() -> Config:
    global _config
    if _config is None:
        _config = Config()
    return _config
