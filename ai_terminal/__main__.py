"""
Term-AI v3 — Autonomous Assistant Edition.

A terminal AI that behaves like ChatGPT but can actually DO things:
  * every chat stored in SQL (SQLite) — resume/search/export any time
  * long-term memory about you, learned automatically, recalled forever
  * a real autonomous agent: plans → uses tools → self-corrects → finishes
  * reminders, notes, to-dos, web search, system control, voice in & out
"""
from __future__ import annotations

import asyncio
import json
import os
import platform
import re
import subprocess
import tempfile
import sys
import threading
import time
import webbrowser
from datetime import datetime
from pathlib import Path
from urllib.parse import quote

from dotenv import load_dotenv

from .config import app_dir, export_dir, get_config
from .db import Database, estimate_tokens
from .llm import (LLMAuthError, LLMError, OpenRouterClient,
                  chat_with_failover, image_part, stream_with_failover,
                  text_part)
from .memory import MemoryManager
from .agent import AutonomousAgent
from .scheduler import (ReminderScheduler, parse_when,
                        send_desktop_notification)
from .tools import ToolBox, danger_reason
from .providers import (PROVIDERS, PROVIDER_ORDER, first_model_id,
                        info as provider_info)
from .persona import (COMPACTION_PROMPT, TITLE_PROMPT, build_system_prompt,
                      title_from_message)

def _read_env_file_vars(path) -> dict:
    """Parse a simple .env file (KEY=VALUE, quotes stripped). No magic."""
    out = {}
    try:
        for line in Path(path).read_text().splitlines():
            line = line.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            k, _, v = line.partition("=")
            out[k.strip()] = _sanitize_key(v)
    except OSError:
        pass
    return out


def resolve_api_keys(candidates: list | None = None) -> None:
    """Fill os.environ with the BEST available key for every provider.

    Priority per provider key-var:
      1. a valid key already in the process environment
      2. ~/.term-ai/.env            (where the in-app setup saves)
      3. <repo>/.env,  ./env        (v2 leftovers — still honoured!)

    A stale/empty/placeholder value in one file NEVER shadows a real key
    from another. Result: if you have a key anywhere, Term-AI starts
    silently with it — it will NOT ask you for a key again.
    """
    if candidates is None:
        candidates = [app_dir() / ".env",
                      Path(__file__).resolve().parent.parent / ".env",
                      Path.cwd() / ".env"]
    file_vars: dict[str, str] = {}
    for path in candidates:
        for k, v in _read_env_file_vars(path).items():
            current = file_vars.get(k, "")
            # keep the first VALID value; a placeholder/empty first value
            # never shadows a real key found in a later file
            if not current or _is_placeholder_key(current):
                if v and not _is_placeholder_key(v):
                    file_vars[k] = v
                else:
                    file_vars.setdefault(k, v)

    for pname in PROVIDER_ORDER:
        env_var = provider_info(pname)["key_env"]
        current = os.environ.get(env_var, "").strip()
        if _sanitize_key(current) and not _is_placeholder_key(current):
            continue                      # process env already has a real key
        candidate = _sanitize_key(file_vars.get(env_var, ""))
        if candidate and not _is_placeholder_key(candidate):
            os.environ[env_var] = candidate

from textual import work
from textual.app import App, ComposeResult
from textual.containers import Container, Horizontal, Vertical, VerticalScroll
from textual.reactive import reactive
from textual.screen import ModalScreen, Screen
from textual.widgets import (Button, Footer, Header, Input, Label, ListView,
                             ListItem, Markdown, Select, Static, Switch,
                             TextArea)

OPENROUTER_KEYS_URL = "https://openrouter.ai/keys"

try:
    from .open_router import aget_available_models, aget_model_catalog
    DYNAMIC_MODELS = True
except ImportError:  # pragma: no cover
    DYNAMIC_MODELS = False

    async def aget_available_models(*a, **kw):
        return [("OpenRouter Auto-Free Router", "openrouter/free")]

    async def aget_model_catalog(*a, **kw):
        return [{"label": "OpenRouter Auto-Free Router",
                 "id": "openrouter/free", "vision": False, "context": 0}]

# --------------------------------------------------------------------------- #
#  Optional voice stack
# --------------------------------------------------------------------------- #
try:
    import sounddevice as sd
    import numpy as np
    AUDIO_AVAILABLE = True
except ImportError:
    AUDIO_AVAILABLE = False

try:
    from faster_whisper import WhisperModel
    WHISPER_AVAILABLE = True
except ImportError:
    WHISPER_AVAILABLE = False

try:
    import edge_tts
    TTS_AVAILABLE = True
except ImportError:
    TTS_AVAILABLE = False


# --------------------------------------------------------------------------- #
#  Voice engine (kept from v2, config-driven voice + auto-listen)
# --------------------------------------------------------------------------- #
class VoiceEngine:
    """STT: faster-whisper (local, offline). TTS: edge-tts (free, async)."""

    SAMPLE_RATE = 16_000

    def __init__(self, tts_voice: str = "en-US-AriaNeural"):
        self.TTS_VOICE = tts_voice
        self._whisper: "WhisperModel | None" = None
        self._recording = False
        self._recorded_frames: list = []
        self._tts_enabled = False
        self._tts_proc = None
        self._record_lock = threading.Lock()
        self.model_ready = False

    def preload_whisper(self) -> None:
        if not WHISPER_AVAILABLE:
            return
        if self._whisper is None:
            self._whisper = WhisperModel("tiny", device="cpu",
                                         compute_type="int8")
        self.model_ready = True

    def _get_whisper(self):
        if self._whisper is None:
            if not WHISPER_AVAILABLE:
                raise RuntimeError("faster-whisper not installed")
            self._whisper = WhisperModel("tiny", device="cpu",
                                         compute_type="int8")
            self.model_ready = True
        return self._whisper

    def start_recording(self) -> bool:
        if not AUDIO_AVAILABLE:
            return False
        with self._record_lock:
            if self._recording:
                return False
            self._recording = True
            self._recorded_frames = []

        def _callback(indata, frames, time_info, status):
            if self._recording:
                self._recorded_frames.append(indata.copy())

        self._stream = sd.InputStream(samplerate=self.SAMPLE_RATE, channels=1,
                                      dtype="float32", callback=_callback)
        self._stream.start()
        return True

    def stop_recording(self):
        if not AUDIO_AVAILABLE:
            return None
        with self._record_lock:
            self._recording = False
        self._stream.stop()
        self._stream.close()
        if not self._recorded_frames:
            return None
        return np.concatenate(self._recorded_frames, axis=0).flatten()

    async def transcribe(self, audio) -> str:
        if not WHISPER_AVAILABLE:
            return ""
        loop = asyncio.get_event_loop()

        def _run():
            model = self._get_whisper()
            segments, _ = model.transcribe(audio, beam_size=1)
            return " ".join(s.text for s in segments).strip()

        return await loop.run_in_executor(None, _run)

    async def speak(self, text: str) -> None:
        if not TTS_AVAILABLE or not self._tts_enabled:
            return
        try:
            with tempfile.NamedTemporaryFile(suffix=".mp3", delete=False) as f:
                tmp_path = f.name
            communicate = edge_tts.Communicate(text[:2000], self.TTS_VOICE)
            await communicate.save(tmp_path)

            system = platform.system()
            if system == "Darwin":
                player_cmd = ["afplay", tmp_path]
            elif system == "Windows":
                player_cmd = ["powershell", "-c",
                              f"(New-Object Media.SoundPlayer "
                              f"'{tmp_path}').PlaySync()"]
            else:
                player_cmd = None
                for player, args in (
                    ("mpg123", ["mpg123", "-q", tmp_path]),
                    ("ffplay", ["ffplay", "-nodisp", "-autoexit",
                                "-loglevel", "quiet", tmp_path]),
                    ("aplay", ["aplay", tmp_path]),
                ):
                    if subprocess.run(["which", player],
                                      stdout=subprocess.DEVNULL,
                                      stderr=subprocess.DEVNULL
                                      ).returncode == 0:
                        player_cmd = args
                        break
                if player_cmd is None:
                    player_cmd = ["aplay", tmp_path]

            proc = await asyncio.create_subprocess_exec(
                *player_cmd, stdout=asyncio.subprocess.DEVNULL,
                stderr=asyncio.subprocess.DEVNULL)
            self._tts_proc = proc
            try:
                await proc.wait()
            except asyncio.CancelledError:
                proc.kill()
                raise
            finally:
                self._tts_proc = None
                Path(tmp_path).unlink(missing_ok=True)
        except Exception:
            pass

    def stop_speaking(self) -> None:
        proc = self._tts_proc
        if proc is not None:
            try:
                proc.kill()
            except Exception:
                pass
        self._tts_proc = None

    def toggle_tts(self) -> bool:
        self._tts_enabled = not self._tts_enabled
        return self._tts_enabled


# --------------------------------------------------------------------------- #
#  Quick local actions (no LLM round-trip)
# --------------------------------------------------------------------------- #
_SPOTIFY_RE = re.compile(r"^\s*play\s+(.+?)\s+on\s+(spotify|youtube)\s*$",
                         re.IGNORECASE)
_OPEN_APP_RE = re.compile(
    r"^\s*open\s+(?:the\s+)?([A-Za-z0-9 _\-\.]{2,40}?)(?:\s+app)?\s*$",
    re.IGNORECASE)


def match_local_action(text: str):
    text = text.strip()
    if not text or len(text.split()) > 8:
        return None
    m = _SPOTIFY_RE.match(text)
    if m:
        return ("music", m.group(1).strip(), m.group(2).lower())
    m = _OPEN_APP_RE.match(text)
    if m:
        target = m.group(1).strip()
        if len(target.split()) > 3 or target.lower() in ("your", "my"):
            return None
        return ("open_app", target, None)
    return None


# --------------------------------------------------------------------------- #
#  Screens
# --------------------------------------------------------------------------- #
class ApiKeyScreen(Screen):
    """One-time setup: gets a FREE API key for the active provider
    (OpenRouter by default — /provider gemini | groq switches)."""

    CSS = """
    ApiKeyScreen { align: center middle; background: $surface; }
    #setup-card { width: 74; height: auto; border: thick $accent;
                  padding: 2 3; background: $panel; }
    #setup-title { text-style: bold; color: $accent; padding-bottom: 1; }
    #step-indicator, #step-indicator-2 { color: $text-muted;
                                         padding-bottom: 1; }
    #step1-body, #step2-body { padding-bottom: 1; }
    #key-input { margin-bottom: 1; }
    #setup-error { color: $text; padding-bottom: 1; }
    #step1-buttons, #step2-buttons { height: 3; align-horizontal: right; }
    #step1-buttons Button, #step2-buttons Button { margin-left: 1; }
    """

    def _info(self) -> dict:
        return provider_info(getattr(self.app, "provider", "openrouter"))

    def compose(self) -> ComposeResult:
        info = self._info()
        with Vertical(id="setup-card"):
            yield Static(f"🔑  Welcome to Term-AI — one-time setup  "
                         f"({info['label']})", id="setup-title")
            with Vertical(id="step-1"):
                yield Static("Step 1 of 2 — Get your FREE API key",
                             id="step-indicator")
                yield Static(
                    f"{info['signup_hint']}\n\n"
                    f"1. Open:  {info['keys_url']}\n"
                    f"2. Create a key and copy it (starts with "
                    f"'{info['key_prefix']}')\n"
                    f"3. Paste it on the next screen\n\n"
                    f"Prefer a different free provider? Type in the app:\n"
                    f"   /provider gemini   ← Google, free, vision\n"
                    f"   /provider groq     ← free & ultra-fast",
                    id="step1-body")
                with Horizontal(id="step1-buttons"):
                    yield Button("Open keys page", id="open-browser-btn")
                    yield Button("Next →", id="next-btn", variant="primary")
            with Vertical(id="step-2"):
                yield Static(
                    f"Step 2 of 2 — Paste your {info['label']} key",
                    id="step-indicator-2")
                yield Static("It's verified live with the provider before "
                             "saving.", id="step2-body")
                yield Input(placeholder=info["key_prefix"] + "…",
                            password=True, id="key-input")
                yield Static("", id="setup-error")
                with Horizontal(id="step2-buttons"):
                    yield Button("← Back", id="back-btn")
                    yield Button("Save & continue", id="save-key-btn",
                                 variant="success")

    def on_mount(self) -> None:
        self.query_one("#step-2").display = False

    def on_button_pressed(self, event: Button.Pressed) -> None:
        bid = event.button.id
        if bid == "open-browser-btn":
            try:
                webbrowser.open(self._info()["keys_url"])
            except Exception:
                pass
        elif bid == "next-btn":
            self.query_one("#step-1").display = False
            self.query_one("#step-2").display = True
            self.query_one("#key-input", Input).focus()
        elif bid == "back-btn":
            self.query_one("#step-2").display = False
            self.query_one("#step-1").display = True
        elif bid == "save-key-btn":
            self._save_key()

    def on_input_submitted(self, event: Input.Submitted) -> None:
        if event.input.id == "key-input":
            self._save_key()

    def _save_key(self) -> None:
        error = self.query_one("#setup-error", Static)
        info = self._info()
        key = _sanitize_key(self.query_one("#key-input", Input).value)
        if not key:
            error.update("❌ Please paste a key first.")
            return
        if _is_placeholder_key(key):
            error.update("❌ That's the example placeholder, not a real "
                         "key. Create one at " + info["keys_url"])
            return
        if not key.startswith(info["key_prefix"]):
            error.update(f"⚠️  {info['label']} keys usually start with "
                         f"'{info['key_prefix']}' — saving anyway.")
        try:
            self._write_env_key(key, info["key_env"])
        except Exception as e:
            error.update(f"❌ Could not save key: {e}")
            return
        if hasattr(self.app, "set_api_key"):
            self.app.set_api_key(key)
        error.update("⏳ Key saved — verifying with the provider…")
        self._validate_and_close(key, info)

    @work(exclusive=True)
    async def _validate_and_close(self, key: str, info: dict) -> None:
        error = self.query_one("#setup-error", Static)
        try:
            client = OpenRouterClient(key, base_url=_provider_base(
                getattr(self.app, "provider", "openrouter")))
            info_result = await client.validate_key()
        except LLMAuthError as auth_err:
            error.update(
                f"❌ REJECTED (401) — provider says: {auth_err}\n"
                f"Your paste: {len(key)} characters. Checklist:\n"
                "• copy the FULL key with the dashboard's copy button\n"
                f"• from {info['keys_url']}, starts with "
                f"'{info['key_prefix']}', no quotes/spaces\n"
                "• key not deleted/disabled; account email verified")
            return
        except Exception as e:  # noqa: BLE001 — network hiccup: keep key
            error.update(f"⚠️  Saved, but couldn't verify now ({e}). "
                         f"Continuing — if chats fail, re-check the key.")
            await asyncio.sleep(1.2)
            self.app.pop_screen()
            return
        if info_result is None:
            error.update("⚠️  Saved, but couldn't verify right now — "
                         "continuing anyway.")
        else:
            error.update(f"✅ Key valid! ({info['label']}) — you're all set!")
        await asyncio.sleep(0.8)
        self.app.pop_screen()

    @staticmethod
    def _write_env_key(key: str, env_var: str = "OPENROUTER_API_KEY") -> None:
        env_path = app_dir() / ".env"
        lines: list[str] = []
        found = False
        prefix = f"{env_var}="
        if env_path.exists():
            for line in env_path.read_text().splitlines():
                if line.strip().startswith(prefix):
                    lines.append(f"{env_var}={key}")
                    found = True
                else:
                    lines.append(line)
        if not found:
            lines.append(f"{env_var}={key}")
        env_path.parent.mkdir(parents=True, exist_ok=True)
        env_path.write_text("\n".join(lines) + "\n")


class HistoryScreen(ModalScreen):
    """🕘 Chat history — a separate section, so the main screen stays clean
    like ChatGPT. Pick a chat to resume, Esc to go back."""

    CSS = """
    HistoryScreen { align: center middle; }
    #history-card { width: 90; height: 70%; border: thick $accent;
                    padding: 1 2; background: $panel; }
    #history-title { text-style: bold; color: $accent; padding-bottom: 1; }
    #history-list { height: 1fr; border: solid $surface-darken-2; }
    #history-hint { color: $text-muted; padding-top: 1; }
    """
    BINDINGS = [("escape", "close", "Close")]

    def __init__(self, sessions: list[dict]) -> None:
        super().__init__()
        self.sessions = sessions

    def compose(self) -> ComposeResult:
        with Vertical(id="history-card"):
            yield Static(f"🕘  Chat history — {len(self.sessions)} saved "
                         f"chat(s), all stored in SQL", id="history-title")
            items = []
            for s in self.sessions[:100]:
                when = (s.get("updated_at") or "")[:16].replace("T", " ")
                label = (f"#{s['id']}  ·  {(s['title'] or 'Untitled')[:44]}  "
                         f"·  {s['msg_count']} msgs  ·  {when}")
                item = ListItem(Label(label), name=str(s["id"]))
                items.append(item)
            if not items:
                items = [ListItem(Label("(no chats yet — say something!)"),
                                  name="0")]
            yield ListView(*items, id="history-list")
            yield Static("Enter/click = open chat · Esc = back · "
                         "`/delete session <id>` to remove one",
                         id="history-hint")

    def on_mount(self) -> None:
        self.query_one("#history-list", ListView).focus()

    def on_list_view_selected(self, event: ListView.Selected) -> None:
        name = getattr(event.item, "name", "") or "0"
        self.dismiss(int(name) if name.isdigit() else None)

    def action_close(self) -> None:
        self.dismiss(None)


class ConfirmCommandScreen(ModalScreen[bool]):
    """Confirmation gate for dangerous agent-suggested actions."""

    CSS = """
    ConfirmCommandScreen { align: center middle; }
    #confirm-card { width: 78; height: auto; border: thick $warning;
                    padding: 2 3; background: $panel; }
    #confirm-title { text-style: bold; color: $warning; padding-bottom: 1; }
    #confirm-command { background: $surface; padding: 1; margin-bottom: 1; }
    #confirm-buttons { height: 3; align-horizontal: right; }
    #confirm-buttons Button { margin-left: 1; }
    """
    BINDINGS = [("escape", "skip", "Skip")]

    def __init__(self, command: str, kind: str = "command") -> None:
        super().__init__()
        self.command = command
        self.kind = kind

    def compose(self) -> ComposeResult:
        with Vertical(id="confirm-card"):
            yield Static(f"⚠️  Confirm — {self.kind}:",
                         id="confirm-title")
            yield Static(self.command, id="confirm-command")
            with Horizontal(id="confirm-buttons"):
                yield Button("❌ Skip", id="skip-btn")
                yield Button("✅ Allow", id="run-btn", variant="success")

    def on_mount(self) -> None:
        self.query_one("#run-btn", Button).focus()

    def on_button_pressed(self, event: Button.Pressed) -> None:
        self.dismiss(event.button.id == "run-btn")

    def action_skip(self) -> None:
        self.dismiss(False)


FALLBACK_MODELS = [("OpenRouter Auto-Free Router", "openrouter/free")]


# --------------------------------------------------------------------------- #
#  J.A.R.V.I.S-style arc reactor — the UI reacts to what Term-AI is doing
# --------------------------------------------------------------------------- #
_REACTOR_RING = {
    "idle":       ["◇", "◆"],
    "thinking":   ["◐", "◓", "◑", "◒"],
    "responding": ["◉", "◎"],
    "speaking":   ["◍", "◉"],
}
_REACTOR_CAPTION = {
    "idle":       "S T A N D B Y",
    "thinking":   "P R O C E S S I N G",
    "responding": "R E S P O N D I N G",
    "speaking":   "S P E A K I N G",
}


class ReactorWidget(Static):
    """Amber arc-reactor HUD: idles with a slow pulse, spins while thinking,
    beats while responding, oscillates while speaking."""

    def __init__(self, **kwargs):
        super().__init__("", **kwargs)
        self._state = "idle"
        self._tick_n = 0

    def on_mount(self) -> None:
        self.set_interval(0.16, self._tick)
        self._render_frame()

    def set_state(self, state: str) -> None:
        if state in _REACTOR_RING and state != self._state:
            self._state = state
            self._tick_n = 0
            self._render_frame()

    def _tick(self) -> None:
        self._tick_n += 1
        self._render_frame()

    def _render_frame(self) -> None:
        from rich.text import Text
        symbols = _REACTOR_RING.get(self._state, ["◇"])
        art = symbols[self._tick_n % len(symbols)]
        caption = _REACTOR_CAPTION.get(self._state, "STANDBY")
        # heartbeat: brightest on even ticks
        hot = "bold #ffb347" if self._tick_n % 2 == 0 else "#c67c13"
        dim = "#8a5a10"
        edge = "bold #ff9f1c" if self._state != "idle" else "#a86e12"
        t = Text()
        t.append("╭" + "─" * 34 + "╮\n", style=edge)
        mid = f"│    {art}  ●  T E R M – A I  ●  {art}    │"
        t.append(mid + "\n", style=hot)
        t.append("╰" + "─" * 12 + f" {caption} " + "─" * 4 + "╯",
                 style=dim)
        self.update(t)


_PLACEHOLDER_KEYS = {"", "your_api_key_here", "sk-or-...", "changeme",
                     "xxx", "test", "none", "null"}


def _is_placeholder_key(key: str) -> bool:
    """True for empty/example keys copied straight from .env.example."""
    k = (key or "").strip().strip('"').strip("'")
    if k.lower() in _PLACEHOLDER_KEYS:
        return True
    return k.startswith("sk-or-") and "..." in k


def _provider_base(provider: str) -> str | None:
    """base_url for non-OpenRouter providers; None for OpenRouter so the
    client uses the module-level default (patchable in tests)."""
    if provider == "openrouter":
        return None
    return provider_info(provider)["base_url"]


def _sanitize_key(key: str) -> str:
    """Strip whitespace, surrounding quotes and invisible characters that
    users commonly paste together with the key ('"sk-or-…"' with quotes,
    trailing newlines, zero-width chars). A pasted-with-quotes key ALWAYS
    authenticates as invalid — the classic 'my correct key says invalid'
    bug. This kills it."""
    k = (key or "").strip()
    if len(k) >= 2 and k[0] == k[-1] and k[0] in ('"', "'"):
        k = k[1:-1].strip()
    return k.replace("\u200b", "").replace("\ufeff", "").strip()


def _mask_key(key: str) -> str:
    key = (key or "").strip()
    if not key:
        return "(no key)"
    if len(key) <= 12:
        return key[:4] + "…"
    return f"{key[:9]}…{key[-4:]}"


resolve_api_keys()   # noqa: E305 — must run after the helpers above

WELCOME = """### 🤖 Term-AI v3 — Autonomous Assistant

Your chats are **saved to SQL automatically**, and I learn long-term memories
about you across sessions — just talk to me like ChatGPT.

| Key / Command | What it does |
|---|---|
| just type | Chat naturally — I remember you |
| **F7** | 🤖 Agent mode — give me a goal, I do it end-to-end |
| **F5 / F6 / F8** | 🎙 Record voice / 🔊 TTS on-off / 🛑 stop talking |
| **Ctrl+N** | New chat (old chats: `/sessions`, `/resume <id>`) |
| `/help` | All commands |
| **Ctrl+Shift+V** | Paste into the input (terminal paste) |
| `/history` or **Ctrl+O** | Open chat history (separate section — this screen stays clean) |
| **F10** or `/screen` | 🖥 I look at your screen and answer |
| `/tools` | Everything I can DO on this machine |
| `/memory` | What I remember about you |
| `/remind 10m stretch` | Real reminders that pop + beep |
| `/note`, `/todo`, `/search` | Notes, to-dos, chat history search |
| `ai-agent tray` | 📌 Taskbar icon — assistant always on your desktop |
| `/doctor`, `/status` | Health check & session stats |
"""


# --------------------------------------------------------------------------- #
#  Main application
# --------------------------------------------------------------------------- #
class AITerminalApp(App):

    TITLE = "Term-AI v3 — Autonomous Assistant"

    BINDINGS = [
        ("ctrl+c", "quit", "Quit"),
        ("ctrl+l", "clear", "Clear view"),
        ("ctrl+n", "new_chat", "New chat"),
        ("ctrl+p", "toggle_panel", "Input Panel"),
        ("ctrl+y", "copy_output", "📋 Copy"),
        ("ctrl+h", "show_help", "Help"),
        ("ctrl+o", "show_history", "🕘 History"),
        ("f10", "screen_look", "🖥 See screen"),
        ("f5", "record_voice", "🎙 Record"),
        ("f6", "toggle_tts", "🔊 TTS"),
        ("f7", "toggle_agent", "🤖 Agent"),
        ("f8", "stop_tts", "🛑 Stop TTS"),
        ("f9", "stop_agent", "⏹ Stop agent"),
    ]

    CSS = """
    Screen { background: #0b0b10; layout: vertical; }
    #reactor { height: 4; content-align: center middle; }
    #output-container { height: 1fr; border: solid #ff9f1c; padding: 1 2;
                        margin: 1 1 0 1; background: #101018; }
    #voice-bar { height: 1; margin: 0 1; padding: 0 1; color: #c67c13; }
    .recording { color: $error; text-style: bold; }
    .tts-on { color: $success; }
    #input-panel { height: auto; max-height: 14; margin: 0 1;
                   border: dashed #b96f0e; padding: 0 1; }
    #panel-header { color: #ffb347; text-style: bold; padding: 0 1; }
    #panel-type-row { height: 3; margin-bottom: 0; }
    #panel-type-label { width: auto; padding: 1 1 0 0; color: $text-muted; }
    #content-type-selector { width: 40%; }
    #paste-area { height: 8; border: solid $surface-darken-2; margin: 0; }
    #panel-hint { color: $text-muted; padding: 0 1 1 1; }
    #input-area { height: auto; margin: 0 1 1 1; }
    #controls-row { height: 3; margin-bottom: 1; }
    #model-selector { width: 45%; }
    #agent-toggle-label { width: auto; padding: 1 1 0 1; color: $text-muted; }
    #agent-toggle { margin-top: 1; }

    #attachment-row { height: 3; margin: 0 0 1 0; }
    #add-attachment-btn { width: auto; }
    #attachment-status { width: 1fr; padding: 1 0 0 1; color: $text-muted; }
    """

    CONTENT_TYPES = [
        ("💬 Plain text / question", "text"),
        ("🖼️  Image file path", "image"),
        ("📄  Document / long text", "document"),
        ("🗂️  File path → read & send", "filepath"),
        ("💻  Code snippet", "code"),
    ]

    agent_mode: reactive[bool] = reactive(False)
    panel_open: reactive[bool] = reactive(False)
    is_recording: reactive[bool] = reactive(False)
    is_speaking: reactive[bool] = reactive(False)
    tts_on: reactive[bool] = reactive(False)

    MAX_VISIBLE_BLOCKS = 30

    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        # --- core services -------------------------------------------------
        self.cfg = get_config()
        self.provider = getattr(self.cfg, "provider", "openrouter") or "openrouter"
        self.db = Database()
        pinfo = provider_info(self.provider)
        api_key = _sanitize_key(os.environ.get(pinfo["key_env"], ""))
        if _is_placeholder_key(api_key):
            api_key = ""    # e.g. .env.example copied verbatim → run setup
        self.llm = OpenRouterClient(api_key,
                                    base_url=_provider_base(self.provider)) \
            if api_key else None
        self.toolbox = ToolBox(self.db, confirm_cb=self._confirm_tool)
        self.memory = MemoryManager(self.db, self.cfg, self.llm)
        self.agent = AutonomousAgent(self.llm, self.toolbox, self.memory,
                                     self.cfg) if self.llm else None
        self.scheduler = ReminderScheduler(
            self.db, self._on_reminder_fired,
            poll_seconds=float(self.cfg.reminder_poll_seconds))
        # --- conversation state --------------------------------------------
        self.session_id: int | None = None
        self.session_summary: str = ""
        self.chat_history: list[dict] = []       # past turns, text-only
        self.visible_transcript: list[str] = []
        self._models: list = list(FALLBACK_MODELS)
        self._vision_ids: set[str] = set()
        self._titled_session = False
        self._started_at = datetime.now().astimezone()
        # --- hardware -------------------------------------------------------
        self.voice = VoiceEngine(self.cfg.tts_voice)

    def set_api_key(self, key: str, provider: str | None = None) -> None:
        """Hot-swap the API key (and optionally the provider) in the RUNNING
        app — no restart. Rebuilds the LLM client, re-points memory
        extraction at it and recreates the agent."""
        if provider and provider in PROVIDERS:
            self.provider = provider
            self.cfg.update("provider", provider)
        pinfo = provider_info(self.provider)
        key = _sanitize_key(key)
        os.environ[pinfo["key_env"]] = key
        self.llm = OpenRouterClient(key, base_url=_provider_base(self.provider))
        self.memory.client = self.llm
        self.agent = AutonomousAgent(self.llm, self.toolbox, self.memory,
                                     self.cfg)

    # =======================================================================
    #  UI composition
    # =======================================================================
    def compose(self) -> ComposeResult:
        yield Header(show_clock=True)
        yield ReactorWidget(id="reactor")
        yield VerticalScroll(Markdown(WELCOME, id="ai-response"),
                             id="output-container")
        yield Static("", id="voice-bar")
        with Vertical(id="input-panel"):
            yield Static("📎  Rich Input Panel  (Ctrl+P to toggle)",
                         id="panel-header")
            with Horizontal(id="panel-type-row"):
                yield Static("Type:", id="panel-type-label")
                yield Select(self.CONTENT_TYPES, prompt="Content type",
                             value="text", id="content-type-selector")
            with Horizontal(id="attachment-row"):
                yield Static("No file selected", id="attachment-status")
            yield TextArea("", id="paste-area", show_line_numbers=False)
            yield Static("Pick files with 📎 Attach, or paste text — injected "
                         "automatically on Enter.", id="panel-hint")
        yield Container(
            Horizontal(
                Select(FALLBACK_MODELS, prompt="⏳ Loading models…",
                       id="model-selector"),
                Static("Agent:", id="agent-toggle-label"),
                Switch(value=False, id="agent-toggle"),
                Button("📎 Attach", id="add-attachment-btn", variant="primary"),
                Static("Ready.", id="status-label"),
                id="controls-row",
            ),
            Input(placeholder="Ask anything…  (Agent mode F7 = I do it "
                              "myself · /help for commands)",
                  id="prompt-input"),
            id="input-area",
        )
        yield Footer()

    def on_mount(self) -> None:
        self.query_one("#input-panel").display = False
        self.load_models_async()
        self.preload_voice_model()
        self._update_voice_bar()
        if self.llm is None:
            self.push_screen(ApiKeyScreen())
        else:
            penv = provider_info(self.provider)["key_env"]
            self._set_status(f"🔑 key {_mask_key(os.environ.get(penv, ''))} "
                             f"loaded from .env — /keytest to verify, "
                             f"/key to change")

    @work(thread=True)
    def preload_voice_model(self) -> None:
        try:
            self.voice.preload_whisper()
        except Exception:
            pass

    @work(exclusive=True)
    async def load_models_async(self) -> None:
        selector = self.query_one("#model-selector", Select)
        status = self.query_one("#status-label", Static)
        if self.provider != "openrouter":
            pinfo = provider_info(self.provider)
            self._models = [(label, mid) for label, mid, _v in pinfo["models"]]
            self._vision_ids = {mid for _l, mid, v in pinfo["models"] if v}
            selector.set_options(self._models)
            ids = [mid for _, mid in self._models]
            preferred = self.cfg.default_model
            selector.value = preferred if preferred in ids else \
                (ids[0] if ids else FALLBACK_MODELS[0][1])
            status.update(f"✅ {len(self._models)} {pinfo['label']} models "
                          f"ready.")
        else:
            try:
                catalog = await aget_model_catalog()
                self._models = [(m["label"], m["id"]) for m in catalog]
                self._vision_ids = {m["id"] for m in catalog
                                    if m.get("vision")}
                selector.set_options(self._models)
                preferred = self.cfg.default_model
                ids = [mid for _, mid in self._models]
                selector.value = preferred if preferred in ids else \
                    (ids[0] if ids else FALLBACK_MODELS[0][1])
                status.update(f"✅ {len(self._models)} free models loaded.")
            except Exception as e:
                status.update(f"⚠️  Model load failed: {e}")
                selector.set_options(FALLBACK_MODELS)
                selector.value = FALLBACK_MODELS[0][1]
        # main screen stays clean like ChatGPT — history lives in /history
        self._start_scheduler()

    def _start_scheduler(self) -> None:
        if self.scheduler._task is None or self.scheduler._task.done():
            self.scheduler.start()

    # =======================================================================
    #  Transcript helpers
    # =======================================================================
    def _render_transcript(self) -> None:
        markdown = self.query_one("#ai-response", Markdown)
        if not self.visible_transcript:
            markdown.update(WELCOME)
            return
        markdown.update("\n\n---\n\n".join(self.visible_transcript))

    def _append_turn(self, block: str) -> None:
        self.visible_transcript.append(block)
        if len(self.visible_transcript) > self.MAX_VISIBLE_BLOCKS:
            self.visible_transcript = \
                self.visible_transcript[-self.MAX_VISIBLE_BLOCKS:]
        self._render_transcript()

    def _update_last_turn(self, block: str) -> None:
        if self.visible_transcript:
            self.visible_transcript[-1] = block
        else:
            self.visible_transcript = [block]
        self._render_transcript()

    def _reactor(self, state: str) -> None:
        try:
            self.query_one("#reactor", ReactorWidget).set_state(state)
        except Exception:  # noqa: BLE001 — UI not ready yet
            pass

    def _set_status(self, text: str) -> None:
        try:
            self.query_one("#status-label", Static).update(text)
        except Exception:
            pass

    def _update_voice_bar(self) -> None:
        if self.is_speaking:
            rec_icon = "🗣️ Speaking…"
        elif self.is_recording:
            rec_icon = "🔴 Recording…"
        else:
            rec_icon = "🎙 F5=Record"
        tts_icon = "🔊 TTS ON" if self.tts_on else "🔊 F6=TTS off"
        agt_icon = "🤖 Agent ON" if self.agent_mode else "🤖 F7=Agent off"
        try:
            self.query_one("#voice-bar", Static).update(
                f"{rec_icon}  {tts_icon}  {agt_icon}")
        except Exception:
            pass

    # =======================================================================
    #  Input entry point
    # =======================================================================
    async def on_input_submitted(self, event: Input.Submitted) -> None:
        user_prompt = event.value.strip()
        if not user_prompt:
            return
        self.query_one("#prompt-input", Input).value = ""
        await self._submit_prompt(user_prompt)

    async def _submit_prompt(self, user_prompt: str) -> None:
        if self.llm is None and not user_prompt.startswith("/"):
            self._set_status("🔑 Add your OpenRouter API key first.")
            self.push_screen(ApiKeyScreen())
            return

        if user_prompt.startswith("/"):
            await self._dispatch_slash(user_prompt)
            return

        local_action = match_local_action(user_prompt)
        if local_action and not self.agent_mode:
            self.run_local_action(user_prompt, local_action)
            return

        prompt_text, image_paths = await self._build_prompt(user_prompt)

        selector = self.query_one("#model-selector", Select)
        selected = str(selector.value)
        if not selected or selected == Select.BLANK:
            self._set_status("⚠️  Select a model first!")
            return

        selected = self._maybe_switch_to_vision(selected, image_paths)

        if self.agent_mode:
            self._agent_worker(prompt_text, user_prompt, selected)
        else:
            self._chat_worker(prompt_text, user_prompt, selected, image_paths)

    # =======================================================================
    #  Normal chat (streaming, saved to SQL, memories recalled)
    # =======================================================================
    def _failover_candidates(self, primary: str) -> list[str]:
        return [mid for _label, mid in self._models if mid != primary][:3]

    def _maybe_switch_to_vision(self, selected: str, image_paths: list) -> str:
        """README promise, implemented: if the user attaches images and the
        selected model can't see, auto-switch to a vision-capable model."""
        if not image_paths or not self._vision_ids:
            return selected
        if selected in self._vision_ids:
            return selected
        vision_model = next((mid for _label, mid in self._models
                             if mid in self._vision_ids), None)
        if vision_model:
            self._set_status(f"🖼️  Image attached → switched to vision model "
                             f"{vision_model.split('/')[-1]}")
            return vision_model
        return selected

    async def _rescue_with_free_providers(self, messages: list):
        """FREE-first promise: if the current provider is exhausted
        (rate-limit, outage), transparently retry with another FREE provider
        the user already has a key for. Returns (reply, note_md) or None."""
        for pname in PROVIDER_ORDER:
            if pname == self.provider:
                continue
            pinfo = provider_info(pname)
            key = _sanitize_key(os.environ.get(pinfo["key_env"], ""))
            if not key or _is_placeholder_key(key):
                continue
            old_label = provider_info(self.provider)["label"]
            self._set_status(f"🔁 {old_label} unavailable — trying "
                             f"{pinfo['label']}…")
            try:
                self.set_api_key(key, pname)   # sticky switch, persisted
            except Exception:  # noqa: BLE001
                continue
            self.load_models_async()
            target_model = first_model_id(pname) or "openrouter/free"
            try:
                reply = ""
                async for piece in stream_with_failover(
                    self.llm, messages, target_model,
                    [],
                    temperature=float(self.cfg.temperature),
                    max_tokens=self.cfg.max_reply_tokens,
                ):
                    reply += piece
                if reply.strip():
                    note = (f"🔁 *{old_label} was exhausted — auto-switched "
                            f"to **{pinfo['label']}** (free).*\n\n")
                    return reply, note
            except Exception:  # noqa: BLE001 — try the next provider
                continue
        return None

    @work(exclusive=True, group="llm")
    async def _chat_worker(self, full_prompt: str, display_prompt: str,
                           model_id: str, image_paths: list) -> None:
        name = self.cfg.assistant_name
        self._reactor("thinking")
        self._set_status(f"⏳ {model_id.split('/')[-1]} thinking…")
        self._append_turn(f"### 💬 You:\n{display_prompt}\n\n"
                          f"### 🤖 {name}:\n…")

        # 1) persist the user message --------------------------------------
        if self.session_id is None:
            self.session_id = self.db.create_session(
                model=model_id, title=title_from_message(display_prompt))
        db_text = full_prompt + "".join(
            f"\n[image attached: {Path(p).name}]" for p in image_paths)
        self.db.add_message(self.session_id, "user", db_text,
                            tokens_est=estimate_tokens(db_text))

        # 2) build prompt with memories + summary ---------------------------
        memories_block = self.memory.recall_block(full_prompt)
        system = build_system_prompt(self.cfg, memories_block,
                                     self.session_summary)
        user_content: object = full_prompt
        if image_paths:
            parts = [text_part(full_prompt)]
            for p in image_paths[:4]:
                try:
                    parts.append(image_part(p))
                except Exception:
                    parts.append(text_part(f"[unreadable image: {p}]"))
            user_content = parts
        messages = [{"role": "system", "content": system}] + \
            self.chat_history + [{"role": "user", "content": user_content}]

        # 3) stream the reply with automatic model failover + cross-provider
        #    rescue (if this FREE provider is exhausted, transparently try the
        #    next free provider the user has a key for)
        reply_text = ""
        rescue_note = ""
        last_render = 0.0
        stream_prefix = (f"### 💬 You:\n{display_prompt}\n\n"
                         f"### 🤖 {name}:\n")
        try:
            async for piece in stream_with_failover(
                self.llm, messages, model_id,
                self._failover_candidates(model_id),
                on_model_switch=lambda m: self._set_status(
                    f"🔁 Failover → {m.split('/')[-1]}"),
                temperature=float(self.cfg.temperature),
                max_tokens=self.cfg.max_reply_tokens,
            ):
                if reply_text:
                    self._reactor("responding")
                reply_text += piece
                now = time.monotonic()
                if now - last_render > 0.12:      # live token streaming
                    self._update_last_turn(stream_prefix + rescue_note +
                                           reply_text + " ▌")
                    last_render = now
            if not reply_text.strip():
                raise LLMError("empty reply")
        except LLMAuthError as auth_err:
            penv = provider_info(self.provider)["key_env"]
            raw_key = os.environ.get(penv, "")
            self._update_last_turn(
                f"### 💬 You:\n{display_prompt}\n\n"
                f"❌ **{provider_info(self.provider)['label']} rejected the "
                f"key** (401)\n\n"
                f"**Provider's own reason:** {auth_err}\n\n"
                f"Key in use: `{_mask_key(raw_key)}` · {len(raw_key)} "
                f"characters\n\n"
                f"**Fix, in order:**\n"
                f"1. `/keytest` — re-tests the saved key with a REAL chat "
                f"call and shows the exact result\n"
                f"2. Create a fresh key at "
                f"{provider_info(self.provider)['keys_url']} → use their "
                f"**copy button** → `/key` → paste\n"
                f"3. Still rejected for every new key? Check your OpenRouter "
                f"account: email must be verified, key not disabled — "
                f"openrouter.ai/settings/keys\n"
                f"4. Or switch FREE instantly: `/provider gemini` · "
                f"`/provider groq`")
            self.push_screen(ApiKeyScreen())
            self._reactor("idle")
            return
        except Exception as primary_err:  # noqa: BLE001
            rescued = await self._rescue_with_free_providers(messages)
            if rescued is None:
                pinfo = provider_info(self.provider)
                other = [provider_info(p)["label"] for p in PROVIDER_ORDER
                         if p != self.provider]
                err = (f"### 💬 You:\n{display_prompt}\n\n"
                       f"⚠️ **{pinfo['label']} couldn't answer right now.**\n\n"
                       f"```\n{primary_err}\n```\n"
                       f"I already auto-tried your other free models.\n\n"
                       f"**Your options:**\n"
                       f"- wait a minute (free pools recover fast) and "
                       f"resend\n"
                       f"- add a second FREE provider for automatic backup:\n"
                       f"  · `/provider gemini` — key: "
                       f"aistudio.google.com/apikey\n"
                       f"  · `/provider groq` — key: console.groq.com/keys\n"
                       f"- or pick a quieter model in the dropdown")
                self._update_last_turn(err)
                self.db.add_message(self.session_id, "assistant",
                                    str(primary_err))
                self._set_status("⚠️ All models busy — see options above.")
                self._reactor("idle")
                return
            reply_text, rescue_note = rescued

        # 4) render + persist -----------------------------------------------
        self._update_last_turn(f"### 💬 You:\n{display_prompt}\n\n"
                               f"{rescue_note}"
                               f"### 🤖 {name}:\n{reply_text}")
        self.db.add_message(self.session_id, "assistant", reply_text,
                            model=model_id,
                            tokens_est=estimate_tokens(reply_text))
        self.db.touch_session(self.session_id, model=model_id)
        self.chat_history.append({"role": "user", "content": full_prompt})
        self.chat_history.append({"role": "assistant", "content": reply_text})
        self.sub_title = f"session #{self.session_id} · " \
                         f"{self.db.count_messages(self.session_id)} msgs"
        self._set_status("✅ Done — saved to SQL.")
        self._reactor("idle")

        # 5) background brains: title, memory, compaction, voice -------------
        if self.db.get_session(self.session_id)["title"] == "New chat" and \
                not self._titled_session:
            self._titled_session = True
            self._autotitle_worker(display_prompt)
        if self.memory.should_extract(display_prompt):
            self._extract_worker(display_prompt, reply_text)
        self._compact_worker()
        if self.tts_on:
            self.speak_response(_md_to_speech(reply_text))

    @work(group="meta", exclusive=False)
    async def _autotitle_worker(self, first_message: str) -> None:
        try:
            title, _model = await chat_with_failover(
                self.llm,
                [{"role": "user", "content":
                    TITLE_PROMPT.format(message=first_message[:500])}],
                str(self.query_one("#model-selector", Select).value),
                self._failover_candidates(str(
                    self.query_one("#model-selector", Select).value)),
                temperature=0.3, max_tokens=20)
            title = re.sub(r"[\"'`\n]", "", title).strip()[:60]
            if title and self.session_id:
                self.db.set_session_title(self.session_id, title)
                self.sub_title = f"session #{self.session_id} · {title}"
        except Exception:
            if self.session_id:
                self.db.set_session_title(
                    self.session_id, title_from_message(first_message))

    @work(group="memory", exclusive=False)
    async def _extract_worker(self, user_text: str, reply_text: str) -> None:
        try:
            saved = await self.memory.extract_from_exchange(user_text,
                                                            reply_text)
            if saved:
                self._set_status(f"🧠 Learned {len(saved)} new memory "
                                 f"item(s) — /memory to view")
        except Exception:
            pass

    @work(group="compact", exclusive=False)
    async def _compact_worker(self) -> None:
        """ChatGPT-style context compaction — talk forever, never overflow."""
        try:
            total = sum(
                estimate_tokens(m["content"] if isinstance(m["content"], str)
                                else json.dumps(m["content"]))
                for m in self.chat_history)
            if total < int(self.cfg.context_token_limit) or \
                    len(self.chat_history) < 12:
                return
            half = len(self.chat_history) // 2
            old = self.chat_history[:half]
            convo = "\n\n".join(
                f"{m['role']}: {_clip_md(m['content'], 1200)}"
                for m in old if isinstance(m.get("content"), str))
            summary, _ = await chat_with_failover(
                self.llm,
                [{"role": "user",
                  "content": COMPACTION_PROMPT.format(conversation=convo)}],
                str(self.query_one("#model-selector", Select).value),
                self._failover_candidates(str(
                    self.query_one("#model-selector", Select).value)),
                temperature=0.2, max_tokens=500)
            self.session_summary = (self.session_summary + "\n" +
                                    summary).strip()
            if self.session_id:
                self.db.set_session_summary(self.session_id,
                                            self.session_summary)
            self.chat_history = self.chat_history[half:]
            self._set_status("🧹 Compacted older messages into summary — "
                             "you can keep chatting forever.")
        except Exception:
            pass

    # =======================================================================
    #  Autonomous agent mode
    # =======================================================================
    @work(exclusive=True, group="agent")
    async def _agent_worker(self, goal: str, display_prompt: str,
                            model_id: str) -> None:
        name = self.cfg.assistant_name
        if self.agent is None:
            self._append_turn("❌ Agent unavailable (no API key).")
            return
        self.agent.cancel.clear()
        if self.session_id is None:
            self.session_id = self.db.create_session(
                model=model_id,
                title=title_from_message(display_prompt))
        self.db.add_message(self.session_id, "user",
                            f"[AGENT] {display_prompt}")
        self._reactor("thinking")
        self._append_turn(f"### 💬 You:\n{display_prompt}\n\n"
                          f"### 🤖 {name} — autonomous run:\n")
        prefix = self.visible_transcript[-1]
        parts: list[str] = []
        step_no = 0

        def render(extra: str = "") -> None:
            body = prefix + "\n".join(parts) + extra
            self._update_last_turn(body)

        try:
            async for ev in self.agent.run(goal, self.chat_history, model_id,
                                           self._failover_candidates(model_id)):
                etype = ev["type"]
                if etype == "step":
                    step_no = ev["step"]
                    parts.append(
                        f"\n\n**— Step {ev['step']}/{ev['max']} —**")
                    self._set_status(f"🤖 Step {ev['step']}/{ev['max']}…")
                elif etype == "thought":
                    if ev.get("text"):
                        parts.append(f"\n🧠 *{_clip_md(ev['text'], 200)}*")
                elif etype == "tool":
                    args_s = ", ".join(
                        f"{k}={_clip_md(json.dumps(v), 80)}"
                        for k, v in list(ev["args"].items())[:3])
                    parts.append(f"\n⚙️  `{ev['name']}({args_s})`")
                elif etype == "result":
                    mark = "✅" if ev["ok"] else "⚠️"
                    self._reactor("thinking")
                    parts.append(
                        f"\n{mark} {_clip_md(ev['preview'], 400)}")
                elif etype == "note":
                    parts.append(f"\nℹ️ *{ev['text']}*")
                elif etype == "final":
                    parts.append(f"\n\n---\n\n{ev['text']}")
                    render()
                    final_text = str(ev["text"])
                    self.db.add_message(
                        self.session_id, "assistant",
                        f"[AGENT result after {ev.get('steps', step_no)} "
                        f"step(s)]\n{final_text}", model=model_id)
                    self.db.touch_session(self.session_id, model=model_id)
                    self.chat_history.append(
                        {"role": "user", "content": f"[AGENT] {goal}"})
                    self.chat_history.append(
                        {"role": "assistant", "content": final_text})
                    self._set_status(
                        f"🏁 Agent finished in {ev.get('steps', step_no)} "
                        f"step(s) — saved to SQL.")
                    if self.tts_on:
                        self.speak_response(_md_to_speech(final_text))
                    return
                render()
        except Exception as e:  # noqa: BLE001
            parts.append(f"\n\n❌ Agent crashed: {e}")
        render(" done.")
        self._set_status("❌ Agent stopped.")

    async def _confirm_tool(self, kind: str, detail: str) -> bool:
        """Gate for risky tool executions (from agent or manual commands)."""
        if kind.startswith("shell") and not self.cfg.agent_confirm_dangerous:
            return True
        try:
            return bool(await self.push_screen_wait(
                ConfirmCommandScreen(detail, kind)))
        except Exception:
            return False

    # =======================================================================
    #  Reminders
    # =======================================================================
    async def _on_reminder_fired(self, reminder: dict) -> None:
        when = reminder.get("remind_at", "")
        missed = False
        try:
            missed = datetime.fromisoformat(when) < \
                (datetime.now().astimezone() - __import__("datetime")
                 .timedelta(minutes=1))
        except Exception:
            pass
        tag = " (missed while Term-AI was closed)" if missed else ""
        self._append_turn(
            f"### ⏰ Reminder{tag}\n\n**{reminder['message']}**\n\n"
            f"*set for {when}* — type `/reminders` to see pending ones.")
        send_desktop_notification(f"⏰ {self.cfg.assistant_name} reminder",
                                  reminder["message"])
        if self.tts_on:
            self.speak_response(f"Reminder! {reminder['message']}")

    # =======================================================================
    #  Slash commands
    # =======================================================================
    async def _dispatch_slash(self, text: str) -> None:
        parts = text.split(maxsplit=2)
        verb = parts[0].lower()
        rest = parts[1] if len(parts) > 1 else ""
        rest2 = parts[2] if len(parts) > 2 else ""
        handler = {
            "/help": lambda: self._cmd_help(),
            "/tools": lambda: self._cmd_tools(),
            "/new": lambda: self.action_new_chat(),
            "/clear": lambda: self.action_clear(),
            "/sessions": lambda: self.action_show_history(),
            "/history": lambda: self.action_show_history(),
            "/screen": lambda: self._cmd_screen(" ".join(
                text.split(maxsplit=1)[1:])),
            "/resume": lambda: self._cmd_resume(rest),
            "/search": lambda: self._cmd_search(rest),
            "/memory": lambda: self._cmd_memory(),
            "/remember": lambda: self._cmd_remember(text),
            "/forget": lambda: self._cmd_forget(rest),
            "/remind": lambda: self._cmd_remind(text),
            "/reminders": lambda: self._cmd_reminders(),
            "/delete": lambda: self._cmd_delete(text),
            "/note": lambda: self._cmd_note(text),
            "/notes": lambda: self._cmd_notes(rest),
            "/todo": lambda: self._cmd_todo(text),
            "/todos": lambda: self._cmd_todos(),
            "/done": lambda: self._cmd_done(rest),
            "/export": lambda: self._cmd_export(rest or "md"),
            "/status": lambda: self._cmd_status(),
            "/doctor": lambda: self._cmd_doctor(),
            "/config": lambda: self._cmd_config(),
            "/models": lambda: self.load_models_async(),
            "/model": lambda: self._cmd_model(rest),
            "/provider": lambda: self._cmd_provider(rest),
            "/key": lambda: self.push_screen(ApiKeyScreen()),
            "/keytest": lambda: self._cmd_keytest(),
            "/name": lambda: self._cmd_name(rest),
            "/shell": lambda: self._cmd_manual_tool(text),
            "/read": lambda: self._cmd_manual_tool(text),
            "/write": lambda: self._cmd_manual_tool(text),
            "/fetch": lambda: self._cmd_manual_tool(text),
        }.get(verb)
        if handler is None:
            self._append_turn(
                f"❓ Unknown command `{verb}` — type `/help` to see everything "
                f"I can do.")
            return
        result = handler()
        if asyncio.iscoroutine(result):
            await result

    def _cmd_help(self) -> None:
        self._append_turn(
            "### 📖 Term-AI command reference\n\n"
            "**Chats (all stored in SQL)**\n"
            "| Command | Action |\n|---|---|\n"
            "| `/new` or Ctrl+N | Start a fresh chat |\n"
            "| `/sessions` | List every past chat |\n"
            "| `/resume <id>` | Continue an old chat |\n"
            "| `/search <text>` | Search ALL your chat history |\n"
            "| `/export md\\|json` | Export current chat to a file |\n"
            "| `/clear` or Ctrl+L | Clear the screen (history stays saved) |\n\n"
            "**Memory — I learn you like ChatGPT**\n"
            "| `/memory` | Everything I remember about you |\n"
            "| `/remember <fact>` | Instantly save a memory |\n"
            "| `/forget <id\\|all>` | Delete memories |\n\n"
            "**Productivity**\n"
            "| `/remind <when> <what>` | Reminder (e.g. `/remind 10m stretch`) |\n"
            "| `/reminders` | Pending reminders |\n"
            "| `/note <title> :: <text>` | Save a note |\n"
            "| `/delete history` · `/delete session <id>` · `/delete all` | "
            "Delete SQL history (with confirmation) |\n"
            "| `/notes [query]` | Search notes |\n"
            "| `/todo <task>` · `/todos` · `/done <id>` | To-do list |\n\n"
            "**Power**\n"
            "| **F7** then a goal | 🤖 Autonomous agent — I plan & execute |\n"
            "| `/tools` | All 25+ tools I can run |\n"
            "| `/shell <cmd>` · `/read <p>` · `/write <p> <t>` · `/fetch <url>` | "
            "Direct tools |\n"
            "| `/model <id>` · `/models` | Switch/refresh models |\n"
            "| `/provider` · `/provider gemini` / `groq` | Switch FREE AI provider |\n"
            "| `/key` | Paste/replace the API key |\n"
            "| `/keytest` | Full key diagnosis — shows the provider's own reason |\n"
            "| `/name <newname>` | Rename me |\n"
            "| `/config` · `/status` · `/doctor` | Settings & health |\n"
        )

    def _cmd_tools(self) -> None:
        rows = "\n".join(
            f"| `{t.name}` | {t.category} | {t.description} |"
            for t in sorted(self.toolbox.tools.values(),
                            key=lambda x: (x.category, x.name)))
        self._append_turn(
            f"### 🧰 My tools ({len(self.toolbox.tools)}) — used automatically "
            f"in Agent mode (F7)\n\n| Tool | Area | What it does |\n"
            f"|---|---|---|\n{rows}")

    def action_new_chat(self) -> None:
        self.session_id = None
        self.session_summary = ""
        self.chat_history = []
        self._titled_session = False
        self.visible_transcript = []
        self._render_transcript()
        self._set_status("🆕 New chat started — history is saved in SQL.")
        self.sub_title = "new chat"

    def action_clear(self) -> None:
        self.visible_transcript = []
        self._render_transcript()
        self._set_status("🧹 Screen cleared (SQL history kept).")

    def action_show_history(self) -> None:
        """Open the history section (also: /history, /sessions, Ctrl+O)."""
        sessions = self.db.list_sessions(100)
        self.push_screen(HistoryScreen(sessions),
                         callback=self._resume_from_history)

    def _resume_from_history(self, sid) -> None:
        if sid and isinstance(sid, int) and sid > 0:
            if not self._restore_session_view(sid):
                self._append_turn(f"❌ No session #{sid}.")

    def _cmd_resume(self, id_text: str) -> None:
        try:
            sid = int(id_text)
        except ValueError:
            self._append_turn("Usage: `/resume <session id>` — see `/sessions`.")
            return
        if not self._restore_session_view(sid):
            self._append_turn(f"❌ No session #{sid}.")

    def _restore_session_view(self, sid: int) -> bool:
        session = self.db.get_session(sid)
        if session is None:
            return False
        msgs = self.db.get_messages(sid, 60)
        self.session_id = sid
        self.session_summary = session.get("summary") or ""
        self._titled_session = True
        self.chat_history = [
            {"role": m["role"] if m["role"] in ("user", "assistant")
             else "assistant", "content": m["content"]}
            for m in msgs if m["role"] in ("user", "assistant")]
        name = self.cfg.assistant_name
        blocks = []
        for m in msgs:
            if m["role"] == "user":
                blocks.append(f"### 💬 You:\n{_clip_md(m['content'], 600)}")
            elif m["role"] == "assistant":
                blocks.append(f"### 🤖 {name}:\n{_clip_md(m['content'], 600)}")
        self.visible_transcript = [
            f"*↩️ Resumed session #{sid} — “{session['title']}” "
            f"({len(msgs)} recent messages loaded, full history in SQL)*"
        ] + blocks[-self.MAX_VISIBLE_BLOCKS:]
        self._render_transcript()
        self.sub_title = f"session #{sid} · {session['title']}"
        self._set_status(f"↩️ Resumed session #{sid}.")
        return True

    def _cmd_search(self, query: str) -> None:
        if not query.strip():
            self._append_turn("Usage: `/search <text>`.")
            return
        hits = self.db.search_messages(query.strip(), 25)
        if not hits:
            self._append_turn(f"No messages matching “{query}”.")
            return
        lines = []
        for h in hits:
            idx = h["content"].lower().find(query.lower())
            start = max(0, idx - 60)
            snippet = h["content"][start:start + 140].replace("\n", " ")
            lines.append(
                f"- `#{h['session_id']} · {h['session_title'][:28]}` "
                f"**{h['role']}**: …{snippet}…")
        self._append_turn(
            f"### 🔎 {len(hits)} hit(s) for “{query}” across ALL chats\n\n" +
            "\n".join(lines) + "\n\nOpen a chat: `/resume <id>`.")

    def _cmd_memory(self) -> None:
        memories = self.db.list_memories(100)
        if not memories:
            self._append_turn(
                "🧠 I don't have long-term memories yet. Chat with me — I "
                "learn your name, preferences and projects automatically. "
                "Or tell me: `/remember I like chai over coffee`.")
            return
        rows = "\n".join(
            f"| #{m['id']} | {'★' * max(1, round(m['importance'] * 5))} | "
            f"{m['category']} | {m['content'][:80]} |"
            for m in memories)
        self._append_turn(
            f"### 🧠 What I remember about you ({len(memories)})\n\n"
            f"| ID | Importance | Type | Memory |\n|---|---|---|---|\n" + rows +
            "\n\nRemove with `/forget <id>` or `/forget all`.")

    def _cmd_remember(self, text: str) -> None:
        parts_ = text.split(maxsplit=1)
        fact = parts_[1] if len(parts_) > 1 else ""
        if not fact:
            self._append_turn("Usage: `/remember I prefer dark mode`.")
            return
        self._append_turn(self.memory.remember_direct(fact))

    def _cmd_forget(self, id_text: str) -> None:
        if id_text.lower() in ("all", "*"):
            n = self.db.clear_memories()
            self._append_turn(f"🗑️ Forgot all {n} memories.")
            return
        try:
            mid = int(id_text)
        except ValueError:
            self._append_turn("Usage: `/forget <id>` or `/forget all`.")
            return
        ok = self.db.delete_memory(mid)
        self._append_turn(f"🗑️ Memory #{mid} deleted."
                          if ok else f"❌ No memory #{mid}.")

    def _cmd_remind(self, text: str) -> None:
        body = text[len("/remind"):].strip()
        if not body:
            self._append_turn(
                "Usage: `/remind <when> <what>`\nExamples:\n"
                "- `/remind 10m stretch`\n- `/remind 1h30m check the oven`\n"
                "- `/remind 18:30 call mom`\n- `/remind tomorrow 9am standup`\n"
                "- `/remind friday 5pm submit report`")
            return
        tokens = body.split()
        when_dt = None
        split_at = 0
        for take in range(1, min(5, len(tokens) - 1) + 1):
            candidate = " ".join(tokens[:take])
            when_dt = parse_when(candidate)
            if when_dt is not None:
                split_at = take
                break
        message = " ".join(tokens[split_at:]).strip()
        if when_dt is None or not message:
            self._append_turn(
                f"❌ Couldn't parse “{body}”. Try `/remind 10m stretch` or "
                f"`/remind tomorrow 9am standup`.")
            return
        rid = self.db.add_reminder(message, when_dt)
        self._append_turn(
            f"⏰ Reminder #{rid} set for **"
            f"{when_dt.strftime('%a %d %b %Y, %I:%M %p %Z')}** → "
            f"**{message}**\n\nI'll pop a desktop notification and show it "
            f"here.")

    def _cmd_reminders(self) -> None:
        pending = self.db.pending_reminders()
        if not pending:
            self._append_turn("No pending reminders. Set one: "
                              "`/remind 30m drink water`")
            return
        rows = "\n".join(
            f"| #{r['id']} | {r['remind_at'][:16].replace('T', ' ')} | "
            f"{r['message'][:60]} |" for r in pending)
        self._append_turn("### ⏰ Pending reminders\n\n| ID | When (UTC) | "
                          "What |\n|---|---|---|\n" + rows)

    # ------------------------------------------------------------------ delete
    def _cmd_delete(self, text: str) -> None:
        """`/delete history|session <id>|memories|notes|todos|reminders|all`
        — everything is confirmed with a modal before anything is removed."""
        parts = text.split(maxsplit=2)
        target = parts[1].lower() if len(parts) > 1 else ""
        arg = parts[2].strip() if len(parts) > 2 else ""
        stats = self.db.stats()

        if target == "history":
            self._confirm_delete(
                f"delete ALL chat history?\n\n"
                f"⚠️  {stats['sessions']} session(s) and {stats['messages']} "
                f"message(s) will be PERMANENTLY removed from SQL.\n"
                f"(memories, notes, to-dos and reminders are kept)",
                self._do_delete_all_history)
        elif target == "session":
            if not arg.isdigit():
                self._append_turn("Usage: `/delete session <id>` — "
                                  "see `/sessions`.")
                return
            sid = int(arg)
            session = self.db.get_session(sid)
            if session is None:
                self._append_turn(f"❌ No session #{sid}.")
                return
            self._confirm_delete(
                f"delete session #{sid} — “{session['title']}” "
                f"({self.db.count_messages(sid)} messages)?",
                lambda: self._do_delete_session(sid))
        elif target == "memories":
            self._confirm_delete(
                f"forget ALL {stats['memories']} long-term memory item(s) "
                f"about you?", self._do_delete_memories)
        elif target == "notes":
            self._confirm_delete(f"delete ALL {stats['notes']} note(s)?",
                                 self._do_delete_notes)
        elif target == "todos":
            self._confirm_delete("delete ALL to-dos (open and done)?",
                                 self._do_delete_todos)
        elif target == "reminders":
            self._confirm_delete(
                f"delete ALL {stats['reminders_pending']} pending "
                f"reminder(s)?", self._do_delete_reminders)
        elif target == "all":
            self._confirm_delete(
                "nuke EVERYTHING?\n\n"
                f"⚠️  {stats['sessions']} session(s), {stats['messages']} "
                f"message(s), {stats['memories']} memories, "
                f"{stats['notes']} notes, {stats['reminders_pending']} "
                f"reminders, {stats['todos_open']} open to-do(s) — all "
                f"permanently removed.", self._do_delete_all)
        else:
            self._append_turn(
                "### 🗑️ Delete — choose what to remove\n\n"
                "| Command | Removes |\n|---|---|\n"
                "| `/delete history` | ALL chats & messages (kept: memories, "
                "notes, to-dos, reminders) |\n"
                "| `/delete session <id>` | One chat |\n"
                "| `/delete memories` | Everything I remember about you |\n"
                "| `/delete notes` | All notes |\n"
                "| `/delete todos` | All to-dos |\n"
                "| `/delete reminders` | All reminders |\n"
                "| `/delete all` | Everything above |\n\n"
                "Every delete asks for confirmation first — nothing goes "
                "without your ✅.")

    @work(exclusive=False, group="confirm")
    async def _confirm_delete(self, description: str, action) -> None:
        ok = await self.push_screen_wait(
            ConfirmCommandScreen(description, "DELETE — cannot be undone"))
        if ok:
            action()
        else:
            self._append_turn("🚫 Deleted nothing.")

    def _do_delete_all_history(self) -> None:
        removed = self.db.delete_all_history()
        self.session_id = None
        self.session_summary = ""
        self.chat_history = []
        self.visible_transcript = []
        self._render_transcript()
        self.sub_title = "history wiped"
        self._append_turn(
            f"🗑️ **Deleted all chat history** — {removed} session(s) removed "
            f"from SQL. Fresh start! (Your memories, notes and to-dos are "
            f"safe.)")

    def _do_delete_session(self, sid: int) -> None:
        self.db.delete_session(sid)
        if self.session_id == sid:
            self.session_id = None
            self.session_summary = ""
            self.chat_history = []
            self.visible_transcript = []
            self._render_transcript()
        self._append_turn(f"🗑️ Session #{sid} deleted from SQL.")

    def _do_delete_memories(self) -> None:
        n = self.db.clear_memories()
        self._append_turn(f"🗑️ Forgot everything — {n} memory item(s) "
                          f"deleted.")

    def _do_delete_notes(self) -> None:
        n = self.db.clear_notes()
        self._append_turn(f"🗑️ {n} note(s) deleted.")

    def _do_delete_todos(self) -> None:
        n = self.db.clear_todos()
        self._append_turn(f"🗑️ {n} to-do(s) deleted.")

    def _do_delete_reminders(self) -> None:
        n = self.db.clear_reminders()
        self._append_turn(f"🗑️ {n} reminder(s) deleted.")

    def _do_delete_all(self) -> None:
        self.db.delete_all_history()
        m = self.db.clear_memories()
        n = self.db.clear_notes()
        t = self.db.clear_todos()
        r = self.db.clear_reminders()
        self.session_id = None
        self.session_summary = ""
        self.chat_history = []
        self.visible_transcript = []
        self._render_transcript()
        self._append_turn(
            f"🗑️ **Everything wiped:** all chats, {m} memories, {n} notes, "
            f"{t} to-dos, {r} reminders. Term-AI is brand new again.")

    def _cmd_note(self, text: str) -> None:
        body = text[len("/note"):].strip()
        if not body:
            self._append_turn("Usage: `/note <title> :: <content>`")
            return
        title, _, content = body.partition("::")
        nid = self.db.add_note(title.strip() or "Untitled", content.strip())
        self._append_turn(f"📝 Note #{nid} saved: **{title.strip()}**")

    def _cmd_notes(self, query: str) -> None:
        notes = self.db.list_notes(query.strip() or None)
        if not notes:
            self._append_turn("No notes yet — `/note shopping :: milk, eggs`")
            return
        rows = "\n".join(
            f"| #{n['id']} | {n['title'][:36]} | "
            f"{(n['content'] or '')[:60]} |" for n in notes)
        self._append_turn("### 📝 Notes\n\n| ID | Title | Content |\n"
                          "|---|---|---|\n" + rows)

    def _cmd_todo(self, text: str) -> None:
        body = text[len("/todo"):].strip()
        if not body:
            self._cmd_todos()
            return
        priority = 2
        m = re.match(r"^!([123])\s+(.*)$", body)
        if m:
            priority = int(m[1])
            body = m[2]
        tid = self.db.add_todo(body, priority)
        self._append_turn(f"✅ To-do #{tid} added: **{body}** "
                          f"(priority {priority})")

    def _cmd_todos(self) -> None:
        todos = self.db.list_todos(include_done=True)
        if not todos:
            self._append_turn("🎉 Nothing to do! `/todo buy milk`")
            return
        marks = {1: "🔴", 2: "🟡", 3: "🟢"}
        rows = "\n".join(
            f"| {'✅' if t['done'] else '⬜'} #{t['id']} | "
            f"{marks.get(t['priority'], '⚪')} | {t['description'][:70]} |"
            for t in todos)
        self._append_turn("### ✅ To-dos\n\n| Status | Priority | Task |\n"
                          "|---|---|---|\n" + rows +
                          "\n\nComplete: `/done <id>`")

    def _cmd_done(self, id_text: str) -> None:
        try:
            tid = int(id_text)
        except ValueError:
            self._append_turn("Usage: `/done <todo id>` — see `/todos`.")
            return
        ok = self.db.complete_todo(tid)
        self._append_turn(f"🎉 To-do #{tid} done!" if ok
                          else f"❌ No open to-do #{tid}.")

    def _cmd_export(self, fmt: str) -> None:
        if self.session_id is None:
            self._append_turn("Nothing to export yet — send a message first.")
            return
        session = self.db.get_session(self.session_id)
        msgs = self.db.get_messages(self.session_id, 2000)
        export_dir().mkdir(parents=True, exist_ok=True)
        stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
        if fmt.lower() == "json":
            path = export_dir() / f"session-{self.session_id}-{stamp}.json"
            path.write_text(json.dumps({
                "session": session, "messages": msgs}, indent=2,
                ensure_ascii=False), encoding="utf-8")
        else:
            path = export_dir() / f"session-{self.session_id}-{stamp}.md"
            lines = [f"# {session['title']}",
                     f"*Exported {datetime.now().astimezone():%c} · "
                     f"Term-AI v3 · session #{self.session_id}*", ""]
            for m in msgs:
                who = "🧑 You" if m["role"] == "user" else \
                    f"🤖 {self.cfg.assistant_name}"
                lines += [f"## {who}  ({m['created_at'][:16]})", "",
                          m["content"], ""]
            path.write_text("\n".join(lines), encoding="utf-8")
        self._append_turn(f"📦 Exported **{len(msgs)}** messages → `{path}`")

    @work(group="status", exclusive=False)
    async def _cmd_status(self) -> None:
        stats = self.db.stats()
        session_line = f"#{self.session_id}" if self.session_id else "none"
        usage_line = ""
        try:
            info = await self.llm.validate_key()
            if info:
                usage_line = (f"\n- OpenRouter usage: {info['usage']} of "
                              f"{info['limit']}")
        except Exception:
            usage_line = "\n- OpenRouter key: ❌ invalid"
        self._append_turn(
            f"### 📊 Status\n\n"
            f"- Model: `{self.query_one('#model-selector', Select).value}`\n"
            f"- Session: {session_line} · "
            f"{self.db.count_messages(self.session_id) if self.session_id else 0}"
            f" msgs · context tokens ≈ "
            f"{sum(estimate_tokens(str(m['content'])) for m in self.chat_history)}"
            f"{usage_line}\n"
            f"- Memory: {stats['memories']} facts · {stats['reminders_pending']}"
            f" pending reminders · {stats['notes']} notes · "
            f"{stats['todos_open']} open to-dos\n"
            f"- Database: {stats['sessions']} sessions, {stats['messages']} "
            f"messages stored ({stats['db_size_kb']} KB) — everything "
            f"survives restarts")

    @work(group="doctor", exclusive=False)
    async def _cmd_doctor(self) -> None:
        checks: list[str] = []

        async def check(name: str, coro):
            try:
                detail = await coro
                checks.append(f"- ✅ {name}" + (f" — {detail}" if detail else ""))
            except Exception as e:
                checks.append(f"- ❌ {name} — {e}")

        pinfo = provider_info(self.provider)
        key = os.environ.get(pinfo["key_env"], "").strip()
        if not key:
            checks.append(f"- ❌ {pinfo['key_env']} not set — get a free key "
                          f"at {pinfo['keys_url']} (or run /key)")
        else:
            async def _keycheck():
                client = self.llm or OpenRouterClient(
                    key, base_url=_provider_base(self.provider))
                info = await client.validate_key()
                if info is None:
                    raise RuntimeError("could not reach the provider")
                if info.get("free_tier"):
                    return "free tier ok"
                return f"usage {info.get('usage', '?')}"
            await check(f"{pinfo['label']} API key", _keycheck())

        async def _net():
            import httpx as _hx
            r = await _hx.AsyncClient(timeout=10).get(
                "https://openrouter.ai/api/v1/models")
            r.raise_for_status()
            return f"{len(r.json().get('data', []))} models visible"
        await check("Network → OpenRouter", _net())
        checks.append(f"- ✅ SQL database — {self.db.stats()['messages']} "
                      f"messages at `{self.db.path}`")
        checks.append("- ✅ Whisper STT " if WHISPER_AVAILABLE else
                      "- ⚠️ Whisper STT missing (`pip install "
                      "faster-whisper sounddevice`)")
        checks.append("- ✅ edge-tts voice " if TTS_AVAILABLE else
                      "- ⚠️ TTS missing (`pip install edge-tts`)")
        import shutil as _sh
        cb = self.toolbox._clipboard_cmd(read=True)
        if cb:
            checks.append(f"- ✅ Clipboard ({cb[0]})")
        else:
            checks.append("- ⚠️ Clipboard — install xclip / wl-clipboard "
                          "(or use PowerShell on Windows)")
        checks.append(f"- ✅ {len(self.toolbox.tools)} tools registered · "
                      f"agent max steps {self.cfg.agent_max_steps}")
        self._append_turn("### 🩺 Doctor\n\n" + "\n".join(checks))

    def _cmd_config(self) -> None:
        rows = "\n".join(f"| `{k}` | `{v}` |" for k, v in
                         sorted(self.cfg.as_dict().items()))
        self._append_turn(
            f"### ⚙️ Config (`{self.cfg.path}`)\n\n| Key | Value |\n"
            f"|---|---|\n{rows}\n\n"
            f"Change live: `/name Jarvis`, `/model <id>`. Edit the file for "
            f"the rest.")

    def _cmd_model(self, model_id: str) -> None:
        if not model_id:
            self._append_turn("Usage: `/model <model id>` e.g. "
                              "`/model meta-llama/llama-3.3-70b-instruct:free`")
            return
        selector = self.query_one("#model-selector", Select)
        ids = [mid for _, mid in self._models]
        if model_id in ids:
            selector.value = model_id
            self.cfg.update("default_model", model_id)
            self._append_turn(f"🧭 Model set to `{model_id}` (saved as "
                              f"default).")
        else:
            selector.value = model_id  # allow any OpenRouter id
            self._append_turn(f"🧭 Model set to `{model_id}` (not in the free "
                              f"list — will use it anyway).")

    @work(group="keytest", exclusive=False)
    async def _cmd_keytest(self) -> None:
        """THE definitive key diagnostic: two checks —
        (1) authentication against the provider,
        (2) a REAL chat call through the exact same path chats use.
        If check 2 passes, chatting works. Period."""
        pinfo = provider_info(self.provider)
        key = _sanitize_key(os.environ.get(pinfo["key_env"], ""))
        self._append_turn("🔍 Running full key test…")
        if not key:
            self._update_last_turn(
                f"❌ No key saved for **{pinfo['label']}**. Free key: "
                f"{pinfo['keys_url']} → then `/key`.")
            return
        client = self.llm or OpenRouterClient(
            key, base_url=_provider_base(self.provider))
        # --- check 1: authentication -------------------------------------
        try:
            info = await client.validate_key()
        except LLMAuthError as auth_err:
            self._update_last_turn(
                f"### 🔍 Key test — ❌ REJECTED\n\n"
                f"**Provider's reason:** {auth_err}\n\n"
                f"Key `{_mask_key(key)}` · {len(key)} chars\n\n"
                f"→ fresh key from {pinfo['keys_url']} (copy button), "
                f"then `/key`\n"
                f"→ or FREE elsewhere: `/provider gemini` · `/provider groq`")
            return
        except Exception as e:  # noqa: BLE001
            self._update_last_turn(
                f"### 🔍 Key test — ⚠️ cannot reach {pinfo['label']}\n\n"
                f"```\n{e}\n```\n\nCheck internet, retry `/keytest`.")
            return
        auth_line = (f"✅ authentication OK"
                     + (f" — usage {info.get('usage', '?')} of "
                        f"{info.get('limit', '?')}" if info else ""))
        # --- check 2: REAL chat call, identical to normal chatting -------
        try:
            model = str(self.query_one("#model-selector", Select).value)
        except Exception:  # noqa: BLE001
            model = first_model_id(self.provider) or "openrouter/free"
        try:
            reply = await client.chat(
                [{"role": "user", "content": "Reply with just: OK"}],
                model, temperature=0.0, max_tokens=8, timeout=60)
            self._update_last_turn(
                f"### 🔍 Key test — ✅ FULLY WORKING\n\n"
                f"- {auth_line}\n"
                f"- real chat call via `{model}`: ✅ replied "
                f"“{reply.strip()[:40]}”\n\n"
                f"Chatting WILL work. If a message ever fails now, it's "
                f"rate-limiting (429), never the key.")
        except LLMAuthError as chat_auth_err:
            self._update_last_turn(
                f"### 🔍 Key test — ⚠️ odd state caught\n\n"
                f"- {auth_line}\n- but a real chat call got: "
                f"{chat_auth_err}\n\n"
                f"This is exactly the validation paradox — screenshot this "
                f"and also try `/model` → a different model, or `/provider "
                f"gemini`.")
        except Exception as chat_err:  # noqa: BLE001
            self._update_last_turn(
                f"### 🔍 Key test — ✅ KEY IS VALID\n\n"
                f"- {auth_line}\n"
                f"- real chat call via `{model}` failed — but NOT because "
                f"of the key:\n```\n{chat_err}\n```\n"
                f"That model is busy/unavailable (429). Switch model in the "
                f"dropdown or `/provider gemini` / `/provider groq`.")

    def _cmd_provider(self, name: str) -> None:
        name = (name or "").strip().lower()
        if not name:
            rows = "\n".join(
                f"| {'➜' if p == self.provider else ' '} `{p}` | "
                f"{provider_info(p)['label']} | "
                f"`{provider_info(p)['key_env']}` |"
                for p in PROVIDER_ORDER)
            key_state = "✅ set" if self.llm else "❌ missing"
            self._append_turn(
                f"### 🌐 Providers (current: **{self.provider}**, key "
                f"{key_state})\n\n| | Provider | Key variable |\n"
                f"|---|---|---|\n{rows}\n\n"
                f"Switch: `/provider gemini` or `/provider groq` — then "
                f"`/key` to paste that provider's free key.\n"
                f"Get keys: openrouter.ai/settings/keys · "
                f"aistudio.google.com/apikey · console.groq.com/keys")
            return
        if name not in PROVIDERS:
            self._append_turn(f"❌ Unknown provider `{name}`. Options: "
                              f"{', '.join(PROVIDER_ORDER)}")
            return
        pinfo = provider_info(name)
        key = _sanitize_key(os.environ.get(pinfo["key_env"], ""))
        if not key or _is_placeholder_key(key):
            self.provider = name
            self.cfg.update("provider", name)
            self.load_models_async()      # refresh dropdown for new provider
            self._append_turn(
                f"🌐 Switched to **{pinfo['label']}**.\n\n"
                f"1. Get your free key: {pinfo['keys_url']}\n"
                f"2. Paste it in the window that just opened — verified "
                f"instantly, no restart.")
            self.push_screen(ApiKeyScreen())
        else:
            self.set_api_key(key, name)
            self.load_models_async()      # refresh dropdown for new provider
            self._append_turn(
                f"🌐 Switched to **{pinfo['label']}** using your saved key "
                f"— ready to chat.")

    def _cmd_name(self, new_name: str) -> None:
        new_name = new_name.strip()
        if not new_name:
            self._append_turn(f"I'm currently called **{self.cfg.assistant_name}"
                              f"**. Rename me: `/name Jarvis`")
            return
        self.cfg.update("assistant_name", new_name)
        self.title = f"Term-AI v3 — {new_name}"
        self._append_turn(f"✨ From now on, call me **{new_name}**.")

    # ---- manual tool commands (/shell /read /write /fetch) ----------------
    @work(exclusive=False, group="tool")
    async def _cmd_manual_tool(self, command: str) -> None:
        if command.lower().startswith("/shell"):
            reason = danger_reason(command[6:].strip())
            if reason and self.cfg.agent_confirm_dangerous:
                ok = await self._confirm_tool("shell (dangerous)",
                                              command[6:] + f"\n⚠️ {reason}")
                if not ok:
                    self._append_turn("🚫 Declined.")
                    return
        self._set_status("⚙️ Running…")
        result = await self.toolbox.execute_manual(command)
        self._append_turn(f"### ⚙️ `{command.split(maxsplit=1)[0]}`\n\n{result}")
        self._set_status("✅ Done.")

    # =======================================================================
    #  Voice + attachments + misc (carried over & polished)
    # =======================================================================
    async def _build_prompt(self, user_prompt: str):
        """Returns (prompt_text, image_paths) applying the rich-input panel."""
        if not self.panel_open:
            return user_prompt, []
        panel_text = self.query_one("#paste-area", TextArea).text.strip()
        content_type = self.query_one("#content-type-selector",
                                      Select).value or "text"
        if not panel_text:
            return user_prompt, []
        if content_type == "filepath":
            paths = [ln.strip() for ln in panel_text.splitlines() if ln.strip()]
            results = [await self.toolbox.t_read_file(p) for p in paths]
            return f"{user_prompt}\n\n---\n" + "\n\n---\n\n".join(results), []
        if content_type == "image":
            paths = [ln.strip() for ln in panel_text.splitlines() if ln.strip()]
            return user_prompt, paths
        if content_type == "code":
            return f"{user_prompt}\n\n```\n{panel_text}\n```", []
        if content_type == "document":
            return f"{user_prompt}\n\n---\n**Document:**\n{panel_text}", []
        return f"{user_prompt}\n\n---\n{panel_text}", []

    def on_button_pressed(self, event: Button.Pressed) -> None:
        if event.button.id == "add-attachment-btn":
            self.choose_attachments()

    @work(exclusive=True)
    async def choose_attachments(self) -> None:
        self._set_status("📂 Opening file picker…")
        try:
            paths = await asyncio.to_thread(self._show_native_file_picker)
        except Exception as exc:
            self._set_status(f"❌ Could not open file picker: {exc}")
            return
        if not paths:
            self._set_status("No file selected.")
            return
        area = self.query_one("#paste-area", TextArea)
        selector = self.query_one("#content-type-selector", Select)
        attachment_status = self.query_one("#attachment-status", Static)
        area.text = "\n".join(paths)
        image_extensions = {".png", ".jpg", ".jpeg", ".gif", ".webp", ".bmp"}
        selector.value = "image" if all(
            Path(p).suffix.lower() in image_extensions for p in paths) \
            else "filepath"
        names = ", ".join(Path(p).name for p in paths[:2])
        extra = f" +{len(paths) - 2} more" if len(paths) > 2 else ""
        attachment_status.update(f"✅ {names}{extra}")
        self.panel_open = True
        self.query_one("#input-panel").display = True
        self._set_status(f"📎 Attached {len(paths)} file(s). Ask away + Enter.")

    @staticmethod
    def _show_native_file_picker() -> tuple[str, ...]:
        import tkinter as tk
        from tkinter import filedialog
        root = tk.Tk()
        root.withdraw()
        root.attributes("-topmost", True)
        try:
            selected = filedialog.askopenfilenames(
                title="Select files or images to attach",
                filetypes=[
                    ("Supported", "*.png *.jpg *.jpeg *.gif *.webp *.bmp "
                                  "*.txt *.md *.py *.js *.json *.csv "
                                  "*.pdf *.docx"),
                    ("Images", "*.png *.jpg *.jpeg *.gif *.webp *.bmp"),
                    ("All files", "*.*"),
                ])
            return tuple(str(Path(p)) for p in selected)
        finally:
            root.destroy()

    def action_toggle_panel(self) -> None:
        panel = self.query_one("#input-panel")
        self.panel_open = not self.panel_open
        panel.display = self.panel_open

    def action_toggle_agent(self) -> None:
        toggle = self.query_one("#agent-toggle", Switch)
        toggle.value = not toggle.value

    def action_stop_agent(self) -> None:
        if self.agent is not None:
            self.agent.stop()
        self._set_status("⏹ Agent stop requested…")

    def on_switch_changed(self, event: Switch.Changed) -> None:
        self.agent_mode = event.value
        self._update_voice_bar()
        if self.agent_mode:
            self._set_status("🤖 Agent ON — give me a goal and watch me work. "
                             "F9 stops me.")
        else:
            self._set_status("Ready.")

    # ---- voice ------------------------------------------------------------
    def action_record_voice(self) -> None:
        if not AUDIO_AVAILABLE:
            self._set_status("❌ pip install sounddevice numpy")
            return
        if self.is_speaking:
            self._set_status("🔊 Wait for me to finish speaking…")
            return
        if not self.is_recording:
            self._start_voice_recording()
        else:
            self._stop_voice_recording()

    def _start_voice_recording(self) -> None:
        if self.is_speaking:
            return
        if WHISPER_AVAILABLE and not self.voice.model_ready:
            self._set_status("⏳ Voice model still loading — try again in a "
                             "few seconds…")
            return
        if self.voice.start_recording():
            self.is_recording = True
            self._update_voice_bar()
            self._set_status("🔴 Recording… press F5 again to stop")

    def _stop_voice_recording(self) -> None:
        audio = self.voice.stop_recording()
        self.is_recording = False
        self._update_voice_bar()
        if audio is None or len(audio) == 0:
            self._set_status("⚠️  No audio captured.")
            return
        duration = len(audio) / self.voice.SAMPLE_RATE
        self._set_status(f"⏳ Transcribing {duration:.1f}s…")
        self.transcribe_audio(audio)

    @work
    async def transcribe_audio(self, audio) -> None:
        try:
            text = await asyncio.wait_for(self.voice.transcribe(audio),
                                          timeout=30)
            if text:
                self._set_status(f"🎙 Heard: “{text}”")
                await self._submit_prompt(text)
            else:
                self._set_status("⚠️  Transcription empty — try again.")
        except asyncio.TimeoutError:
            self._set_status("❌ Transcription timed out.")
        except Exception as e:
            self._set_status(f"❌ Transcription error: {e}")

    def action_toggle_tts(self) -> None:
        if not TTS_AVAILABLE:
            self._set_status("❌ pip install edge-tts")
            return
        self.tts_on = self.voice.toggle_tts()
        self._update_voice_bar()
        self._set_status(f"🔊 TTS {'ON' if self.tts_on else 'OFF'}")

    def action_stop_tts(self) -> None:
        self.voice.stop_speaking()
        self.is_speaking = False
        self._update_voice_bar()
        self._set_status("🛑 TTS stopped.")

    @work(exclusive=False, group="speak")
    async def speak_response(self, text: str) -> None:
        self.is_speaking = True
        self._reactor("speaking")
        self._update_voice_bar()
        try:
            await self.voice.speak(text)
        finally:
            self.is_speaking = False
            self._reactor("idle")
            self._update_voice_bar()
            if (self.tts_on and self.cfg.tts_auto_listen and AUDIO_AVAILABLE
                    and not self.is_recording and WHISPER_AVAILABLE):
                self._start_voice_recording()

    # ---- quick local actions ----------------------------------------------
    @work(exclusive=False, group="tool")
    async def run_local_action(self, display_prompt: str, action) -> None:
        kind, target, service = action
        if kind == "music":
            self._set_status(f"🎵 Opening {service}: {target}…")
            from .config import get_config as _gc
            if service == "youtube":
                import webbrowser as _wb
                _wb.open(f"https://www.youtube.com/results?"
                         f"search_query={quote(target)}")
                result = f"🎵 Searching YouTube for **{target}**…"
            else:
                opened = webbrowser.open(f"spotify:search:{quote(target)}")
                if not opened:
                    webbrowser.open(
                        f"https://open.spotify.com/search/{quote(target)}")
                result = f"🎵 Opening Spotify for **{target}**…"
        else:
            self._set_status(f"🚀 Opening {target}…")
            result = await self.toolbox.t_open_app(target)
        self._append_turn(f"### 🗣️ You:\n{display_prompt}\n\n{result}")
        self._set_status("✅ Done.")

    # ---- copy ---------------------------------------------------------------
    def action_copy_output(self) -> None:
        if not self.visible_transcript:
            self._set_status("⚠️  Nothing to copy yet.")
            return
        last = self.visible_transcript[-1]
        reply = last.partition("\n\n")[2] if "\n\n" in last else last
        self.copy_to_clipboard(reply.strip())
        self._set_status("📋 Copied last reply to clipboard.")

    def action_show_help(self) -> None:
        self._cmd_help()

    def action_screen_look(self) -> None:
        self._cmd_screen("")

    @work(exclusive=True, group="screen")
    async def _cmd_screen(self, question: str) -> None:
        """🖥 See my screen: capture → auto vision model → answer."""
        question = (question or "").strip() or \
            "What's on my screen? Give a useful, concrete summary."
        self._set_status("📸 Capturing your screen…")
        try:
            from .screen import capture_screenshot
            path = await asyncio.to_thread(capture_screenshot)
        except Exception as e:  # noqa: BLE001
            self._append_turn(
                f"### 🖥️ Screen look\n\n❌ {e}")
            return
        selector = self.query_one("#model-selector", Select)
        selected = str(selector.value)
        if not selected or selected == Select.BLANK:
            self._set_status("⚠️  Select a model first!")
            return
        vision_selected = self._maybe_switch_to_vision(selected, [path])
        if vision_selected != selected:
            selector.value = vision_selected
            self._append_turn(
                f"*🖼️ switched to vision model "
                f"`{vision_selected.split('/')[-1]}` for this screenshot*\n")
        self._reactor("thinking")
        display = f"🖥️ *(looking at your screen)* {question}"
        if self.llm is None:
            self.push_screen(ApiKeyScreen())
            return
        self._chat_worker(question, display, vision_selected, [path])


def _md_to_speech(text: str) -> str:
    text = re.sub(r"```.*?```", " (code block) ", text, flags=re.DOTALL)
    text = re.sub(r"[`#*_>|]", "", text)
    text = re.sub(r"\[(.*?)\]\(.*?\)", r"\1", text)
    return " ".join(text.split())[:1200]


def _clip_md(text: str, limit: int) -> str:
    text = str(text)
    return text if len(text) <= limit else text[:limit] + " …"


def main():
    if len(sys.argv) > 1:
        from .cli import run_cli
        raise SystemExit(run_cli(sys.argv[1:]))
    app = AITerminalApp()
    app.run()


if __name__ == "__main__":
    main()
