"""
Term-AI native OpenRouter client (httpx, zero heavy deps).

Features:
  * streaming (SSE) and non-streaming chat
  * automatic model failover across free models
  * key validation + usage info via /api/v1/key
  * vision support (base64 data-URI images as content parts)

Messages are plain dicts: {"role": "system|user|assistant", "content": str}
or {"role": "user", "content": [{"type": "text", ...}, {"type": "image_url", ...}]}
"""
from __future__ import annotations

import asyncio
import json
import logging
from typing import AsyncIterator, Callable

import httpx

logger = logging.getLogger(__name__)


def extract_error_message(text: str) -> str:
    """Human-readable message from a raw error body (JSON or plain)."""
    text = (text or "").strip()
    try:
        data = json.loads(text)
        if isinstance(data, dict):
            msg = (data.get("error") or {})
            if isinstance(msg, dict) and msg.get("message"):
                return str(msg["message"])[:220]
            if data.get("message"):
                return str(data["message"])[:220]
            return str(data)[:220]
    except (json.JSONDecodeError, ValueError):
        pass
    return text[:220] or "no details given by provider"

BASE_URL = "https://openrouter.ai/api/v1"
REQUEST_HEADERS = {
    "HTTP-Referer": "https://github.com/Devesh-tiw/Term-AI",
    "X-Title": "Term-AI",
}


class LLMAuthError(Exception):
    """Invalid / missing API key — carries the provider's own message."""


class LLMError(Exception):
    """Generic provider failure after all retries."""


class OpenRouterClient:
    def __init__(self, api_key: str, base_url: str | None = None):
        self.api_key = api_key
        self.base_url = (base_url or BASE_URL).rstrip("/")

    @staticmethod
    def _error_message(resp) -> str:
        """Human-readable message from a NON-streaming error response.
        (Streaming responses must use aread() + extract_error_message.)"""
        try:
            text = resp.text
        except Exception:  # noqa: BLE001
            text = ""
        return extract_error_message(text)

    # ------------------------------------------------------------------ core
    def _headers(self) -> dict:
        return {"Authorization": f"Bearer {self.api_key}",
                "Content-Type": "application/json", **REQUEST_HEADERS}

    async def validate_key(self) -> dict | None:
        """Verify the key works. OpenRouter: /key with usage info.
        Other providers (Gemini/Groq): authenticated GET /models."""
        if "openrouter.ai" not in self.base_url:
            try:
                async with httpx.AsyncClient(timeout=12) as client:
                    resp = await client.get(f"{self.base_url}/models",
                                            headers=self._headers())
                    if resp.status_code in (401, 403):
                        raise LLMAuthError(self._error_message(resp))
                    resp.raise_for_status()
                    return {"label": "valid", "usage": "$0.00",
                            "limit": "provider free tier", "free_tier": True}
            except LLMAuthError:
                raise
            except Exception:  # noqa: BLE001
                return None
        try:
            async with httpx.AsyncClient(timeout=12) as client:
                resp = await client.get(f"{self.base_url}/key",
                                        headers=self._headers())
                if resp.status_code in (401, 403):
                    raise LLMAuthError(self._error_message(resp))
                resp.raise_for_status()
                data = resp.json().get("data", {})
                return {
                    "label": data.get("label"),
                    "usage": f"${data.get('usage', 0):.4f}",
                    "limit": data.get("limit") if data.get("limit") is not None
                             else "unlimited",
                    "free_tier": data.get("is_free_tier"),
                }
        except LLMAuthError:
            raise
        except Exception as e:  # noqa: BLE001
            logger.debug("key validation failed: %s", e)
            return None

    async def chat(self, messages: list[dict], model: str,
                   temperature: float = 0.7, max_tokens: int | None = None,
                   timeout: float = 90.0) -> str:
        """One-shot (non-streaming) completion."""
        payload: dict = {
            "model": model,
            "messages": messages,
            "temperature": temperature,
        }
        if max_tokens:
            payload["max_tokens"] = max_tokens
        async with httpx.AsyncClient(timeout=timeout) as client:
            resp = await client.post(f"{self.base_url}/chat/completions",
                                     headers=self._headers(), json=payload)
            if resp.status_code == 401:
                raise LLMAuthError(self._error_message(resp))
            if resp.status_code in (402, 403):
                # MODEL-level problem (needs credits / tier / moderation) —
                # NOT a key problem: failover should try another model.
                raise LLMError(
                    f"model unavailable ({resp.status_code}): "
                    f"{self._error_message(resp)}")
            if resp.status_code == 429:
                raise LLMError("Rate limited (429)")
            resp.raise_for_status()
            data = resp.json()
            try:
                return data["choices"][0]["message"]["content"] or ""
            except (KeyError, IndexError, TypeError) as e:
                raise LLMError(f"Malformed response: {data}") from e

    async def chat_stream(self, messages: list[dict], model: str,
                          temperature: float = 0.7,
                          max_tokens: int | None = None,
                          timeout: float = 120.0,
                          cancel_event: asyncio.Event | None = None,
                          ) -> AsyncIterator[str]:
        """Yield text deltas as they arrive. Raises before first token on
        failure (so callers can fail over), raises mid-stream on drops."""
        payload: dict = {
            "model": model,
            "messages": messages,
            "temperature": temperature,
            "stream": True,
        }
        if max_tokens:
            payload["max_tokens"] = max_tokens

        first_token = True
        async with httpx.AsyncClient(timeout=httpx.Timeout(timeout, connect=15)) \
                as client:
            async with client.stream(
                "POST", f"{self.base_url}/chat/completions",
                headers=self._headers(), json=payload,
            ) as resp:
                if resp.status_code == 401:
                    raw = (await resp.aread()).decode(errors="replace")[:600]
                    raise LLMAuthError(extract_error_message(raw))
                if resp.status_code in (402, 403):
                    raw = (await resp.aread()).decode(errors="replace")[:600]
                    raise LLMError(
                        f"model unavailable ({resp.status_code}): "
                        f"{extract_error_message(raw)}")
                if resp.status_code != 200:
                    body = (await resp.aread()).decode(errors="replace")[:300]
                    raise LLMError(f"HTTP {resp.status_code}: {body}")
                async for line in resp.aiter_lines():
                    if cancel_event is not None and cancel_event.is_set():
                        return
                    line = line.strip()
                    if not line or not line.startswith("data:"):
                        continue
                    data = line[5:].strip()
                    if data == "[DONE]":
                        return
                    try:
                        chunk = json.loads(data)
                        delta = chunk["choices"][0].get("delta", {})
                        piece = delta.get("content")
                        if piece:
                            first_token = False
                            yield piece
                    except (json.JSONDecodeError, KeyError, IndexError):
                        continue


async def stream_with_failover(
    client: OpenRouterClient,
    messages: list[dict],
    primary_model: str,
    fallback_models: list[str],
    on_model_switch: Callable[[str], None] | None = None,
    **kwargs,
) -> AsyncIterator[str]:
    """
    Try streaming from primary_model; if it fails BEFORE any content is
    produced, silently move to the next candidate. Yields text deltas.
    Emits nothing on total failure — raises LLMError.
    """
    candidates = [primary_model] + [m for m in fallback_models
                                    if m and m != primary_model]
    last_error: Exception | None = None
    for i, model in enumerate(candidates[:4]):
        try:
            got_any = False
            async for piece in client.chat_stream(messages, model, **kwargs):
                if not got_any:
                    got_any = True
                    if i > 0 and on_model_switch:
                        on_model_switch(model)
                yield piece
            return  # completed fine
        except (LLMAuthError,) :
            raise  # switching models can't fix a bad key
        except Exception as e:  # noqa: BLE001
            last_error = e
            logger.warning("model %s failed (%s), trying next…", model, e)
            continue
    raise LLMError(f"All models failed. Last error: {last_error}")


async def chat_with_failover(
    client: OpenRouterClient,
    messages: list[dict],
    primary_model: str,
    fallback_models: list[str],
    **kwargs,
) -> tuple[str, str]:
    """Non-streaming chat with the same failover chain. Returns (text, model)."""
    candidates = [primary_model] + [m for m in fallback_models
                                    if m and m != primary_model]
    last_error: Exception | None = None
    for model in candidates[:4]:
        try:
            text = await client.chat(messages, model, **kwargs)
            if text and text.strip():
                return text, model
            last_error = LLMError("empty response")
        except LLMAuthError:
            raise
        except Exception as e:  # noqa: BLE001
            last_error = e
            logger.warning("model %s failed (%s), trying next…", model, e)
            continue
    raise LLMError(f"All models failed. Last error: {last_error}")


# --------------------------------------------------------------------------- #
#  Vision helpers
# --------------------------------------------------------------------------- #
def image_part(path: str) -> dict:
    """Build an OpenRouter vision content part from an image file path."""
    import base64
    from pathlib import Path
    p = Path(path).expanduser()
    suffix = p.suffix.lower().lstrip(".") or "png"
    if suffix == "jpg":
        suffix = "jpeg"
    b64 = base64.b64encode(p.read_bytes()).decode()
    return {"type": "image_url",
            "image_url": {"url": f"data:image/{suffix};base64,{b64}"}}


def text_part(text: str) -> dict:
    return {"type": "text", "text": text}
