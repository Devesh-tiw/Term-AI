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
        for cmd in ("/tools", "/help", "/sessions", "/config", "/reminders",
                    "/todos", "/status"):
            inp.value = cmd
            await pilot.press("enter")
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
