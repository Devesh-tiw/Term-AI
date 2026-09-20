"""
Term-AI autonomous agent.

A real ReAct-style loop — completely different from v2's "grep /shell from
the reply". The model plans, calls ONE tool per step, sees the real
observation, self-corrects, and repeats until the goal is done or the step
budget is spent. Dangerous shell commands are gated by a UI confirmation.

Event stream (consumed by the TUI):
  {"type": "plan",     "text": str}
  {"type": "step",     "step": int, "max": int}
  {"type": "thought",  "text": str}
  {"type": "tool",     "name": str, "args": dict}
  {"type": "result",   "name": str, "preview": str, "ok": bool}
  {"type": "note",     "text": str}          # protocol corrections etc.
  {"type": "final",    "text": str, "steps": int}
"""
from __future__ import annotations

import asyncio
import json
import logging
import re
from dataclasses import dataclass, field
from typing import AsyncIterator, TYPE_CHECKING

from .llm import LLMAuthError, chat_with_failover
from .persona import build_agent_system_prompt

if TYPE_CHECKING:  # pragma: no cover
    from .config import Config
    from .llm import OpenRouterClient
    from .memory import MemoryManager
    from .tools import ToolBox

logger = logging.getLogger(__name__)

MAX_PARSE_RETRIES = 2


@dataclass
class AgentStep:
    step: int
    thought: str = ""
    tool: str = ""
    args: dict = field(default_factory=dict)
    result: str = ""


class AutonomousAgent:
    def __init__(
        self,
        client: "OpenRouterClient",
        toolbox: "ToolBox",
        memory: "MemoryManager | None",
        cfg: "Config",
    ):
        self.client = client
        self.toolbox = toolbox
        self.memory = memory
        self.cfg = cfg
        self.cancel = asyncio.Event()

    # ------------------------------------------------------------------ main
    async def run(
        self,
        goal: str,
        chat_history: list[dict],
        model_id: str,
        fallback_models: list[str],
    ) -> AsyncIterator[dict]:
        """Yield events; the final event is {"type": "final", ...}."""
        max_steps = max(3, int(self.cfg.agent_max_steps))
        system_prompt = build_agent_system_prompt(self.cfg,
                                                  self.toolbox.catalog_for_prompt())
        convo: list[dict] = [{"role": "system", "content": system_prompt}]

        # Re-inject context so the agent knows what came before this task.
        context_tail = [
            m for m in chat_history[-6:]
            if m.get("role") in ("user", "assistant")
        ]
        if context_tail:
            rendered = "\n\n".join(
                f"{'User' if m['role'] == 'user' else 'Assistant (earlier)'}: "
                f"{_clip(m['content'], 700)}"
                for m in context_tail if isinstance(m.get("content"), str)
            )
            convo.append({
                "role": "user",
                "content": f"[Recent conversation context]\n{rendered}\n\n"
                           f"[Your current GOAL — work on ONLY this]\n{goal}",
            })
        else:
            convo.append({"role": "user", "content": goal})

        parse_failures = 0
        steps: list[AgentStep] = []
        current_model = model_id   # sticky: once a model works, keep using it

        for step_no in range(1, max_steps + 1):
            if self.cancel.is_set():
                yield {"type": "final", "text": "🛑 Stopped by user.",
                       "steps": step_no - 1}
                return

            yield {"type": "step", "step": step_no, "max": max_steps}

            # Ask the model for the next action ----------------------------
            # Failover across free models + one patient retry, because free
            # models get rate-limited (429) constantly.
            try:
                raw, used_model = await chat_with_failover(
                    self.client, convo, current_model, fallback_models,
                    temperature=0.2, timeout=75)
                if used_model != current_model:
                    yield {"type": "note",
                           "text": f"🔁 {current_model.split('/')[-1]} was "
                                   f"unavailable (rate-limited) — switched to "
                                   f"{used_model.split('/')[-1]}"}
                    current_model = used_model
            except LLMAuthError:
                yield {"type": "final",
                       "text": "🔑 **Your API key was rejected by OpenRouter.**\n\n"
                               "Paste the correct key — the setup window opens "
                               "automatically (or press the error's "
                               "instructions). The agent works instantly once "
                               "the key is valid. No key working? Switch to another "
                               "free provider: /provider gemini or /provider "
                               "groq.",
                       "steps": step_no - 1}
                return
            except Exception as e:  # noqa: BLE001 — every model busy → wait & retry
                yield {"type": "note",
                       "text": f"⏳ All models busy right now "
                               f"({_clip(str(e), 110)}) — waiting 8 s and "
                               f"retrying (free models recover quickly)…"}
                await asyncio.sleep(8)
                try:
                    raw, used_model = await chat_with_failover(
                        self.client, convo, current_model, fallback_models,
                        temperature=0.2, timeout=75)
                    if used_model != current_model:
                        yield {"type": "note",
                               "text": f"🔁 Switched to "
                                       f"{used_model.split('/')[-1]}"}
                        current_model = used_model
                except Exception as e2:  # noqa: BLE001
                    yield {"type": "final",
                           "text": f"❌ Model call failed at step {step_no} "
                                   f"(after failover + retry): {e2}\n\n"
                                   f"Free models get crowded — try again in a "
                                   f"minute, or pick a different model in the "
                                   f"dropdown.",
                           "steps": step_no - 1}
                    return

            parsed = _extract_action(raw)
            if parsed is None:
                parse_failures += 1
                if parse_failures > MAX_PARSE_RETRIES:
                    # Model can't follow the protocol — salvage its text.
                    yield {"type": "final",
                           "text": _strip_protocol(raw) or
                                   "I couldn't complete this task — the model "
                                   "kept answering in the wrong format. Try "
                                   "again or pick a stronger model.",
                           "steps": step_no}
                    return
                yield {"type": "note",
                       "text": "Reply wasn't valid protocol JSON — asking the "
                               "model to retry."}
                convo.append({"role": "assistant", "content": _clip(raw, 900)})
                convo.append({"role": "user", "content":
                    "Your reply violated the protocol. Reply with EXACTLY ONE "
                    "JSON object: {\"thought\": ..., \"action\": {\"tool\": ..., "
                    "\"args\": {...}}} — or {\"thought\": ..., \"final\": ...} "
                    "if done. No other text."})
                continue

            parse_failures = 0
            thought = str(parsed.get("thought", "")).strip()

            # Final answer? -----------------------------------------------
            if "final" in parsed and parsed.get("final") is not None:
                yield {"type": "thought", "text": thought}
                yield {"type": "final", "text": str(parsed["final"]).strip(),
                       "steps": step_no}
                return

            # Tool call ----------------------------------------------------
            action = parsed.get("action") or {}
            tool_name = str(action.get("tool", "")).strip()
            tool_args = action.get("args") or {}
            if not isinstance(tool_args, dict):
                tool_args = {"value": tool_args}

            yield {"type": "thought", "text": thought}
            yield {"type": "tool", "name": tool_name, "args": tool_args}

            observation = await self.toolbox.execute(tool_name, tool_args)
            ok = not observation.startswith(("❌", "🚫", "⏱"))
            yield {"type": "result", "name": tool_name,
                   "preview": _clip(observation, 900), "ok": ok}

            steps.append(AgentStep(step_no, thought, tool_name, tool_args,
                                   observation))

            convo.append({"role": "assistant", "content": _clip(raw, 1200)})
            convo.append({"role": "user", "content":
                f"[OBSERVATION from `{tool_name}`]\n{_clip(observation, 3500)}\n\n"
                f"Step {step_no}/{max_steps}. Continue: next action JSON, or "
                f"final answer if the goal is complete."})

        # Budget exhausted ----------------------------------------------
        yield {"type": "note", "text": f"Step budget ({max_steps}) reached."}
        try:
            convo.append({"role": "user", "content":
                "You are out of steps. Give your FINAL answer now summarising "
                "what was completed and what remains."})
            raw, _used = await chat_with_failover(
                self.client, convo, current_model, fallback_models,
                temperature=0.2, timeout=60)
            parsed = _extract_action(raw)
            final_text = (parsed or {}).get("final") or _strip_protocol(raw)
        except Exception as e:  # noqa: BLE001
            final_text = f"Stopped after {max_steps} steps (summary failed: {e})."
        yield {"type": "final", "text": (final_text or "").strip(),
               "steps": max_steps}

    def stop(self) -> None:
        self.cancel.set()


# --------------------------------------------------------------------------- #
#  Protocol parsing
# --------------------------------------------------------------------------- #
def _extract_json_objects(text: str) -> list[dict]:
    """Find every balanced {...} JSON object in the text; return parsed ones."""
    candidates: list[dict] = []
    text = re.sub(r"```(?:json)?", "", text)
    depth = 0
    start = -1
    in_str = False
    esc = False
    for i, ch in enumerate(text):
        if esc:
            esc = False
            continue
        if ch == "\\":
            esc = True
            continue
        if ch == '"':
            in_str = not in_str
            continue
        if in_str:
            continue
        if ch == "{":
            if depth == 0:
                start = i
            depth += 1
        elif ch == "}":
            if depth > 0:
                depth -= 1
                if depth == 0 and start != -1:
                    snippet = text[start:i + 1]
                    try:
                        obj = json.loads(snippet)
                        if isinstance(obj, dict):
                            candidates.append(obj)
                    except json.JSONDecodeError:
                        pass
                    start = -1
    return candidates


def _extract_action(text: str) -> dict | None:
    """Return the last valid protocol object with thought/action|final."""
    for obj in reversed(_extract_json_objects(text)):
        if "final" in obj or ("action" in obj and
                              isinstance(obj.get("action"), dict)):
            return obj
        if "thought" in obj and "action" in obj:
            return obj
    return None


def _strip_protocol(text: str) -> str:
    """Best-effort: show the model's reply without protocol noise."""
    text = re.sub(r"```(?:json)?|```", "", text).strip()
    if text.lower().startswith("thought"):
        text = re.sub(r"^thought\"?\s*[:\-]\s*", "", text, flags=re.IGNORECASE)
    return text.strip() or ""


def _clip(text: str, limit: int) -> str:
    text = str(text)
    return text if len(text) <= limit else text[:limit] + " …[clipped]"
