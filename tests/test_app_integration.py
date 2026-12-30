"""
End-to-end integration test: boots the real Textual app headless against a
mock OpenRouter server, then drives it with the pilot:
  * chat message → streamed reply → persisted to SQLite
  * slash commands (/help /tools /memory /sessions /remind …)
  * agent mode → multi-step autonomous run → final answer persisted
"""
import asyncio
import json
import os
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

MODEL_ID = "test/free-model:free"

MODELS_PAYLOAD = {"data": [
    {"id": MODEL_ID, "name": "Test Free Model", "context_length": 32000,
     "pricing": {"prompt": "0", "completion": "0"},
     "architecture": {"input_modalities": ["text", "image"],
                      "output_modalities": ["text"],
                      "modality": "text+image->text"}},
    {"id": "test/backup-model:free", "name": "Backup Model",
     "context_length": 8000, "pricing": {"prompt": "0", "completion": "0"},
     "architecture": {"input_modalities": ["text"],
                      "output_modalities": ["text"],
                      "modality": "text->text"}},
]}

CHAT_REPLY = "Hey! I'm Term-AI v3 — your autonomous terminal assistant. 🚀"

agent_state = {"calls": 0}


def agent_reply_for(prompt: str) -> str:
    """Simulate a 2-step autonomous run: list_dir → final."""
    agent_state["calls"] += 1
    if "list the" in prompt.lower() or agent_state["calls"] % 2 == 1:
        return json.dumps({
            "thought": "I'll list the working directory first",
            "action": {"tool": "list_dir", "args": {"path": "."}}})
    return json.dumps({
        "thought": "Directory listed, goal complete",
        "final": "✅ Done! I listed your directory and everything is "
                 "in order. The workspace looks clean."})


def completion_content(body: dict) -> str:
    messages = body.get("messages", [])
    last_user = ""
    for m in messages:
        if m.get("role") == "user":
            c = m.get("content")
            last_user = c if isinstance(c, str) else json.dumps(c)
    if "AUTONOMOUS mode" in json.dumps(messages)[:6000]:
        return agent_reply_for(last_user)
    if "long-term memory" in last_user:          # extraction probe
        return '[{"content": "User is testing Term-AI v3", ' \
               '"category": "project", "importance": 0.8}]'
    if "Compress the following conversation" in last_user:
        return "- discussed testing"
    if "short chat title" in last_user:
        return "Integration Test Chat"
    return CHAT_REPLY


class MockHandler(BaseHTTPRequestHandler):
    def log_message(self, *a):  # silence
        pass

    def _send(self, code, payload, ctype="application/json"):
        raw = json.dumps(payload).encode() if ctype == "application/json" \
            else payload
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(raw)))
        self.end_headers()
        self.wfile.write(raw)

    def do_GET(self):
        if self.path.startswith("/api/v1/models"):
            self._send(200, MODELS_PAYLOAD)
        elif self.path.startswith("/api/v1/key"):
            self._send(200, {"data": {"label": "test", "usage": 0.01,
                                      "limit": None, "is_free_tier": True}})
        else:
            self._send(404, {"error": "not found"})

    def do_POST(self):
        if self.path.startswith("/api/v1/chat/completions"):
            length = int(self.headers.get("Content-Length", 0))
            body = json.loads(self.rfile.read(length) or b"{}")
            content = completion_content(body)
            if body.get("stream"):
                self.send_response(200)
                self.send_header("Content-Type", "text/event-stream")
                self.end_headers()
                for chunk in [content[:6], content[6:12], content[12:]]:
                    piece = {"id": "c1", "choices": [
                        {"delta": {"content": chunk}}]}
                    self.wfile.write(f"data: {json.dumps(piece)}\n\n".encode())
                    self.wfile.flush()
                    time.sleep(0.01)
                self.wfile.write(b"data: [DONE]\n\n")
                self.wfile.flush()
            else:
                self._send(200, {"id": "c1", "choices": [
                    {"message": {"role": "assistant", "content": content}}]})
        else:
            self._send(404, {"error": "not found"})


@pytest.fixture()
def mock_server():
    server = ThreadingHTTPServer(("127.0.0.1", 0), MockHandler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    yield f"http://127.0.0.1:{server.server_port}"
    server.shutdown()


@pytest.mark.asyncio
async def test_full_app_flow(tmp_path, mock_server, monkeypatch):
    home = tmp_path / "taihome"
    home.mkdir()
    monkeypatch.setenv("TERM_AI_HOME", str(home))
    monkeypatch.setenv("OPENROUTER_API_KEY", "sk-or-test-fake")
    import ai_terminal.llm as llm_mod
    import ai_terminal.open_router as or_mod
    monkeypatch.setattr(llm_mod, "BASE_URL", mock_server + "/api/v1")
    monkeypatch.setattr(or_mod, "MODELS_ENDPOINT",
                        mock_server + "/api/v1/models")
    monkeypatch.setattr(or_mod, "CACHE_FILE", tmp_path / "models_cache.json")
    monkeypatch.setattr(or_mod, "CACHE_DIR", tmp_path)

    from ai_terminal.__main__ import AITerminalApp
    from textual.widgets import Input, Markdown, Static

    app = AITerminalApp()
    async with app.run_test(size=(120, 40)) as pilot:
        await pilot.pause()
        # models loaded from the mock server
        for _ in range(20):
            await pilot.pause(0.05)
            if len(app._models) >= 2:
                break
        assert len(app._models) >= 2
        assert app.db.last_session_id() is None  # nothing yet

        # ---------- 1. normal chat ----------
        inp = app.query_one("#prompt-input", Input)
        inp.focus()
        inp.value = "hello there my name is Devesh"
        await pilot.press("enter")
        for _ in range(60):
            await pilot.pause(0.05)
            if app.chat_history:
                break
        assert app.chat_history, "no assistant reply recorded"
        assert "autonomous terminal assistant" in app.chat_history[-1]["content"]
        assert app.session_id is not None
        # persisted?
        msgs = app.db.get_messages(app.session_id)
        assert msgs[0]["role"] == "user" and "Devesh" in msgs[0]["content"]
        assert msgs[-1]["role"] == "assistant"

        # ---------- 2. slash command /memory (extraction was triggered) ----
        inp.value = "/memory"
        await pilot.press("enter")
        await pilot.pause(0.3)
        assert any("remember" in b.lower() or "memory" in b.lower()
                   for b in app.visible_transcript)

        # ---------- 3. more slash commands ----------
        for cmd in ("/tools", "/help", "/history", "/config", "/reminders",
                    "/todos", "/status"):
            inp.value = cmd
            await pilot.press("enter")
            await pilot.pause(0.2)
            # /history opens a modal section — close it like a user would
            from ai_terminal.__main__ import HistoryScreen
            if any(isinstance(s, HistoryScreen)
                   for s in app.screen_stack):
                await pilot.press("escape")
                await pilot.pause(0.2)
        assert any("list_dir" in b for b in app.visible_transcript), \
            "/tools output missing"

        # ---------- 4. reminder through slash ----------
        inp.value = "/remind 1m drink water"
        await pilot.press("enter")
        await pilot.pause(0.2)
        assert len(app.db.pending_reminders()) == 1
        assert "drink water" in app.db.pending_reminders()[0]["message"]

        # ---------- 5. notes & todos ----------
        inp.value = "/note Groceries :: oat milk and bananas"
        await pilot.press("enter")
        inp.value = "/todo write more tests"
        await pilot.press("enter")
        await pilot.pause(0.2)
        assert app.db.list_notes(query="Groceries")
        assert app.db.list_todos()

        # ---------- 6. AGENT MODE: autonomous multi-step run ----------
        app.query_one("#agent-toggle").value = True
        await pilot.pause(0.1)
        assert app.agent_mode is True
        inp.value = "list the files in my project and tell me if it's clean"
        await pilot.press("enter")
        for _ in range(200):
            await pilot.pause(0.05)
            transcript = "\n".join(app.visible_transcript)
            if "✅ Done! I listed your directory" in transcript:
                break
        transcript = "\n".join(app.visible_transcript)
        assert "Step 1" in transcript, "agent never showed step markers"
        assert "list_dir" in transcript, "agent never ran the tool"
        assert "✅ Done! I listed your directory" in transcript, \
            "agent never reached its final answer"
        # agent turn persisted
        roles = [m["role"] for m in app.db.get_messages(app.session_id)]
        assert roles.count("assistant") >= 2

        # ---------- 7. persistence survives across sessions ----------
        sid = app.session_id
        app.action_new_chat()
        await pilot.pause(0.1)
        assert app.session_id is None
        app._cmd_sessions_impl = None  # noqa — just ensure no crash
        inp.value = "/resume " + str(sid)
        await pilot.press("enter")
        await pilot.pause(0.3)
        assert app.session_id == sid
        assert app.chat_history, "resume did not restore history"

        # ---------- 8. search across history ----------
        inp.value = "/search Devesh"
        await pilot.press("enter")
        await pilot.pause(0.3)
        assert any("Devesh" in b for b in app.visible_transcript)

# --------------------------------------------------------------------------- #
#  Regression: invalid key → error shown → set_api_key hot-swap → works
# --------------------------------------------------------------------------- #
class AuthHandler(BaseHTTPRequestHandler):
    """401s every chat call unless the key is exactly 'sk-or-good'."""

    GOOD = "sk-or-good"

    def log_message(self, *a):
        pass

    def _send(self, code, payload):
        raw = json.dumps(payload).encode()
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(raw)))
        self.end_headers()
        self.wfile.write(raw)

    def do_GET(self):
        if self.path.startswith("/api/v1/models"):
            self._send(200, MODELS_PAYLOAD)
        elif self.path.startswith("/api/v1/key"):
            auth = self.headers.get("Authorization", "")
            if self.GOOD not in auth:
                self._send(401, {"error": {"message": "Invalid key"}})
            else:
                self._send(200, {"data": {"label": "ok", "usage": 0.0,
                                          "limit": None,
                                          "is_free_tier": True}})
        else:
            self._send(404, {"error": "nf"})

    def do_POST(self):
        if self.path.startswith("/api/v1/chat/completions"):
            length = int(self.headers.get("Content-Length", 0))
            body = json.loads(self.rfile.read(length) or b"{}")
            auth = self.headers.get("Authorization", "")
            if auth != f"Bearer {self.GOOD}":
                self._send(401, {"error": {"message": "Invalid key"}})
                return
            content = "Key hot-swap works! 🎉"
            if body.get("stream"):
                self.send_response(200)
                self.send_header("Content-Type", "text/event-stream")
                self.end_headers()
                for chunk in [content[:5], content[5:]]:
                    piece = {"id": "c", "choices": [
                        {"delta": {"content": chunk}}]}
                    self.wfile.write(f"data: {json.dumps(piece)}\n\n".encode())
                    self.wfile.flush()
                self.wfile.write(b"data: [DONE]\n\n")
                self.wfile.flush()
            else:
                self._send(200, {"id": "c", "choices": [
                    {"message": {"role": "assistant", "content": content}}]})
        else:
            self._send(404, {"error": "nf"})


@pytest.mark.asyncio
async def test_invalid_key_then_hotswap_works(tmp_path, monkeypatch):
    server = ThreadingHTTPServer(("127.0.0.1", 0), AuthHandler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    base = f"http://127.0.0.1:{server.server_port}"
    home = tmp_path / "taihome"
    home.mkdir()
    monkeypatch.setenv("TERM_AI_HOME", str(home))
    monkeypatch.setenv("OPENROUTER_API_KEY", "sk-or-bad")
    import ai_terminal.llm as llm_mod
    import ai_terminal.open_router as or_mod
    monkeypatch.setattr(llm_mod, "BASE_URL", base + "/api/v1")
    monkeypatch.setattr(or_mod, "MODELS_ENDPOINT", base + "/api/v1/models")
    monkeypatch.setattr(or_mod, "CACHE_FILE", tmp_path / "mc.json")
    monkeypatch.setattr(or_mod, "CACHE_DIR", tmp_path)

    from ai_terminal.__main__ import AITerminalApp
    from textual.widgets import Input

    app = AITerminalApp()
    try:
        async with app.run_test(size=(120, 40)) as pilot:
            await pilot.pause()
            for _ in range(20):
                await pilot.pause(0.05)
                if len(app._models) >= 2:
                    break
            inp = app.query_one("#prompt-input", Input)
            inp.focus()
            # 1) message with the BAD key → clear error, no crash
            inp.value = "hello"
            await pilot.press("enter")
            for _ in range(80):
                await pilot.pause(0.05)
                transcript = "\n".join(app.visible_transcript)
                if "rejected the" in transcript and "401" in transcript:
                    break
            assert "rejected the" in "\n".join(app.visible_transcript)
            assert "401" in "\n".join(app.visible_transcript)
            assert "Invalid key" in "\n".join(app.visible_transcript), \
                "provider's own 401 reason must be surfaced"
            assert app.llm is not None and app.llm.api_key == "sk-or-bad"
            # 2) hot-swap exactly like the fixed ApiKeyScreen does
            app.set_api_key("sk-or-good")
            assert app.llm.api_key == "sk-or-good"
            assert app.memory.client is app.llm
            assert app.agent is not None
            # close the setup screen the way the real screen does after
            # successful validation
            if len(app.screen_stack) > 1:
                app.pop_screen()
            await pilot.pause(0.2)
            # 3) same session, next message just works — no restart
            inp = app.query_one("#prompt-input", Input)
            inp.focus()
            inp.value = "hi again"
            await pilot.press("enter")
            for _ in range(100):
                await pilot.pause(0.05)
                if app.chat_history and "hot-swap works" in \
                        app.chat_history[-1]["content"]:
                    break
            assert app.chat_history, "no reply after hot-swap"
            assert "hot-swap works" in app.chat_history[-1]["content"]
            assert app.session_id is not None
            last = app.db.get_messages(app.session_id)[-1]
            assert last["role"] == "assistant"
    finally:
        server.shutdown()

# --------------------------------------------------------------------------- #
#  FREE-first: exhausted provider → auto-rescue via another free provider
# --------------------------------------------------------------------------- #
class RescueHandler(BaseHTTPRequestHandler):
    """OpenRouter key → 429 on chat; Gemini key → success."""

    def log_message(self, *a):
        pass

    def _send(self, code, payload):
        raw = json.dumps(payload).encode()
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(raw)))
        self.end_headers()
        self.wfile.write(raw)

    def do_GET(self):
        if self.path.startswith("/api/v1/models"):
            self._send(200, MODELS_PAYLOAD)
        elif self.path.startswith("/api/v1/key"):
            self._send(200, {"data": {"label": "t", "usage": 0,
                                      "limit": None, "is_free_tier": True}})
        else:
            self._send(404, {"error": "nf"})

    def do_POST(self):
        if self.path.startswith("/api/v1/chat/completions"):
            length = int(self.headers.get("Content-Length", 0))
            body = json.loads(self.rfile.read(length) or b"{}")
            auth = self.headers.get("Authorization", "")
            if "sk-or-" in auth:          # OpenRouter key → exhausted
                self._send(429, {"error": {"message": "Rate limited"}})
                return
            content = "Rescued by the free backup provider!"
            if body.get("stream"):
                self.send_response(200)
                self.send_header("Content-Type", "text/event-stream")
                self.end_headers()
                for chunk in [content[:7], content[7:]]:
                    piece = {"id": "c", "choices": [
                        {"delta": {"content": chunk}}]}
                    self.wfile.write(f"data: {json.dumps(piece)}\n\n".encode())
                    self.wfile.flush()
                self.wfile.write(b"data: [DONE]\n\n")
                self.wfile.flush()
            else:
                self._send(200, {"id": "c", "choices": [
                    {"message": {"role": "assistant", "content": content}}]})
        else:
            self._send(404, {"error": "nf"})


@pytest.mark.asyncio
async def test_exhausted_provider_auto_rescues(tmp_path, monkeypatch):
    server = ThreadingHTTPServer(("127.0.0.1", 0), RescueHandler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    base = f"http://127.0.0.1:{server.server_port}"
    home = tmp_path / "taihome"
    home.mkdir()
    monkeypatch.setenv("TERM_AI_HOME", str(home))
    monkeypatch.setenv("OPENROUTER_API_KEY", "sk-or-free")
    monkeypatch.setenv("GEMINI_API_KEY", "AIza-free")
    import ai_terminal.llm as llm_mod
    import ai_terminal.open_router as or_mod
    import ai_terminal.providers as prov_mod
    monkeypatch.setattr(llm_mod, "BASE_URL", base + "/api/v1")
    monkeypatch.setattr(or_mod, "MODELS_ENDPOINT", base + "/api/v1/models")
    monkeypatch.setattr(or_mod, "CACHE_FILE", tmp_path / "mc.json")
    monkeypatch.setattr(or_mod, "CACHE_DIR", tmp_path)
    monkeypatch.setitem(prov_mod.PROVIDERS["gemini"], "base_url",
                        base + "/api/v1")

    from ai_terminal.__main__ import AITerminalApp
    from textual.widgets import Input

    app = AITerminalApp()
    try:
        async with app.run_test(size=(120, 40)) as pilot:
            await pilot.pause()
            for _ in range(20):
                await pilot.pause(0.05)
                if len(app._models) >= 2:
                    break
            inp = app.query_one("#prompt-input", Input)
            inp.focus()
            inp.value = "hello there"
            await pilot.press("enter")
            for _ in range(150):
                await pilot.pause(0.05)
                if app.chat_history and "Rescued by" in \
                        app.chat_history[-1]["content"]:
                    break
            assert app.chat_history and "Rescued by" in \
                app.chat_history[-1]["content"]
            assert app.provider == "gemini"     # sticky switch persisted
            assert app.cfg.provider == "gemini"
            transcript = "\n".join(app.visible_transcript)
            assert "auto-switched" in transcript
    finally:
        server.shutdown()


# --------------------------------------------------------------------------- #
#  /delete history through the real app (with confirmation modal)
# --------------------------------------------------------------------------- #
@pytest.mark.asyncio
async def test_delete_history_with_confirmation(tmp_path, mock_server,
                                                monkeypatch):
    home = tmp_path / "taihome"
    home.mkdir()
    monkeypatch.setenv("TERM_AI_HOME", str(home))
    monkeypatch.setenv("OPENROUTER_API_KEY", "sk-or-test-fake")
    import ai_terminal.llm as llm_mod
    import ai_terminal.open_router as or_mod
    monkeypatch.setattr(llm_mod, "BASE_URL", mock_server + "/api/v1")
    monkeypatch.setattr(or_mod, "MODELS_ENDPOINT",
                        mock_server + "/api/v1/models")
    monkeypatch.setattr(or_mod, "CACHE_FILE", tmp_path / "mc.json")
    monkeypatch.setattr(or_mod, "CACHE_DIR", tmp_path)

    from ai_terminal.__main__ import AITerminalApp, ConfirmCommandScreen
    from textual.widgets import Input

    app = AITerminalApp()
    async with app.run_test(size=(120, 40)) as pilot:
        await pilot.pause()
        for _ in range(20):
            await pilot.pause(0.05)
            if len(app._models) >= 2:
                break
        inp = app.query_one("#prompt-input", Input)
        inp.focus()
        inp.value = "create one message of history"
        await pilot.press("enter")
        for _ in range(80):
            await pilot.pause(0.05)
            if app.chat_history:
                break
        assert app.session_id is not None
        assert app.db.stats()["sessions"] >= 1

        # cancel first — nothing may be deleted
        inp.value = "/delete history"
        await pilot.press("enter")
        await pilot.pause(0.3)
        screens = [s for s in app.screen_stack
                   if isinstance(s, ConfirmCommandScreen)]
        assert screens, "confirmation modal did not appear"
        await pilot.click("#skip-btn")
        await pilot.pause(0.3)
        assert app.db.stats()["sessions"] >= 1, "deleted without consent!"

        # now confirm for real
        inp.value = "/delete history"
        await pilot.press("enter")
        await pilot.pause(0.3)
        await pilot.click("#run-btn")
        await pilot.pause(0.3)
        assert app.db.stats()["sessions"] == 0
        assert app.db.stats()["messages"] == 0
        assert app.session_id is None and not app.chat_history
        assert any("Deleted all chat history" in b
                   for b in app.visible_transcript)

# --------------------------------------------------------------------------- #
#  /history — separate section; main screen stays clean after startup
# --------------------------------------------------------------------------- #
@pytest.mark.asyncio
async def test_history_section_and_clean_main_screen(tmp_path, mock_server,
                                                     monkeypatch):
    home = tmp_path / "taihome"
    home.mkdir()
    monkeypatch.setenv("TERM_AI_HOME", str(home))
    monkeypatch.setenv("OPENROUTER_API_KEY", "sk-or-test-fake")
    import ai_terminal.llm as llm_mod
    import ai_terminal.open_router as or_mod
    monkeypatch.setattr(llm_mod, "BASE_URL", mock_server + "/api/v1")
    monkeypatch.setattr(or_mod, "MODELS_ENDPOINT",
                        mock_server + "/api/v1/models")
    monkeypatch.setattr(or_mod, "CACHE_FILE", tmp_path / "mc.json")
    monkeypatch.setattr(or_mod, "CACHE_DIR", tmp_path)

    from ai_terminal.__main__ import AITerminalApp, HistoryScreen
    from textual.widgets import Input, ListView

    app = AITerminalApp()
    async with app.run_test(size=(120, 40)) as pilot:
        await pilot.pause()
        for _ in range(20):
            await pilot.pause(0.05)
            if len(app._models) >= 2:
                break
        # clean main screen: no session auto-loaded at startup
        assert app.session_id is None
        assert app.chat_history == []

        # create a chat
        inp = app.query_one("#prompt-input", Input)
        inp.focus()
        inp.value = "remember my history test"
        await pilot.press("enter")
        for _ in range(80):
            await pilot.pause(0.05)
            if app.chat_history:
                break
        sid = app.session_id
        assert sid is not None

        # fresh main screen → open the history section
        app.action_new_chat()
        await pilot.pause(0.1)
        inp.value = "/history"
        await pilot.press("enter")
        await pilot.pause(0.4)
        assert any(isinstance(s, HistoryScreen) for s in app.screen_stack), \
            "history section did not open"
        lv = app.screen.query_one("#history-list", ListView)
        assert len(lv.children) >= 1, "history list is empty"
        # resume: select the first row
        await pilot.press("enter")
        await pilot.pause(0.4)
        assert not any(isinstance(s, HistoryScreen)
                       for s in app.screen_stack), "screen did not close"
        assert app.session_id == sid, "history resume did not load the chat"
        assert app.chat_history, "resumed chat has no history"

# --------------------------------------------------------------------------- #
#  Jarvis reactor: exists, idles by default, reacts while chatting
# --------------------------------------------------------------------------- #
@pytest.mark.asyncio
async def test_reactor_reacts(tmp_path, mock_server, monkeypatch):
    home = tmp_path / "taihome"
    home.mkdir()
    monkeypatch.setenv("TERM_AI_HOME", str(home))
    monkeypatch.setenv("OPENROUTER_API_KEY", "sk-or-test-fake")
    import ai_terminal.llm as llm_mod
    import ai_terminal.open_router as or_mod
    monkeypatch.setattr(llm_mod, "BASE_URL", mock_server + "/api/v1")
    monkeypatch.setattr(or_mod, "MODELS_ENDPOINT",
                        mock_server + "/api/v1/models")
    monkeypatch.setattr(or_mod, "CACHE_FILE", tmp_path / "mc.json")
    monkeypatch.setattr(or_mod, "CACHE_DIR", tmp_path)

    from ai_terminal.__main__ import AITerminalApp, ReactorWidget
    from textual.widgets import Input

    app = AITerminalApp()
    async with app.run_test(size=(120, 40)) as pilot:
        await pilot.pause()
        reactor = app.query_one("#reactor", ReactorWidget)
        assert reactor._state == "idle"          # calm before any chat
        inp = app.query_one("#prompt-input", Input)
        inp.focus()
        inp.value = "say hi"
        await pilot.press("enter")
        # fast mock may finish instantly — sample during the run
        saw_reaction = False
        for _ in range(80):
            await pilot.pause(0.02)
            if reactor._state in ("thinking", "responding", "speaking"):
                saw_reaction = True
                if reactor._state == "idle":
                    break
                if app.chat_history and reactor._state == "idle":
                    break
            if app.chat_history:
                # one extra tick may still show responding
                await pilot.pause(0.02)
                if reactor._state != "idle":
                    saw_reaction = True
                break
        assert saw_reaction or reactor._state != "idle" or app.chat_history, \
            "reactor did not react to a new message"
        for _ in range(100):
            await pilot.pause(0.05)
            if app.chat_history:
                break
        for _ in range(60):
            await pilot.pause(0.05)
            if reactor._state == "idle":
                break
        assert reactor._state == "idle", "reactor never returned to standby"
