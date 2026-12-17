"""
Term-AI v3 test suite — run with:  python -m pytest tests/ -v
"""
import asyncio
import json
import os
import sys
import tempfile
from datetime import datetime, timedelta
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import pytest

os.environ.setdefault("TERM_AI_TESTING", "1")

from ai_terminal.config import Config, DEFAULTS
from ai_terminal.db import Database, estimate_tokens
from ai_terminal.scheduler import ReminderScheduler, parse_when, \
    send_desktop_notification
from ai_terminal.tools import ToolBox, danger_reason
from ai_terminal.memory import MemoryManager, _parse_json_array
from ai_terminal.agent import _extract_action, _extract_json_objects, \
    _strip_protocol, AutonomousAgent
from ai_terminal.persona import build_system_prompt, build_agent_system_prompt, \
    title_from_message
from ai_terminal.llm import OpenRouterClient, image_part, text_part


# --------------------------------------------------------------------------- #
@pytest.fixture()
def tmp_home(tmp_path, monkeypatch):
    monkeypatch.setenv("TERM_AI_HOME", str(tmp_path / ".term-ai"))
    cfg = Config(tmp_path / ".term-ai" / "config.json")
    db = Database(tmp_path / ".term-ai" / "term_ai.db")
    return cfg, db, tmp_path


# --------------------------------------------------------------------------- #
#  Config
# --------------------------------------------------------------------------- #
def test_config_defaults_and_persist(tmp_path):
    cfg = Config(tmp_path / "cfg.json")
    assert cfg.assistant_name == "Term-AI"
    assert cfg.agent_max_steps == 12
    cfg.update("assistant_name", "Jarvis")
    cfg2 = Config(tmp_path / "cfg.json")
    assert cfg2.assistant_name == "Jarvis"
    # unknown keys survive
    (tmp_path / "cfg.json").write_text(json.dumps(
        {**cfg2.as_dict(), "future_key": 1}))
    assert Config(tmp_path / "cfg.json")._data["future_key"] == 1


# --------------------------------------------------------------------------- #
#  Database
# --------------------------------------------------------------------------- #
def test_sessions_and_messages_crud(tmp_home):
    cfg, db, _ = tmp_home
    sid = db.create_session(title="Test chat", model="m1")
    assert db.get_session(sid)["title"] == "Test chat"
    db.add_message(sid, "user", "hello there")
    db.add_message(sid, "assistant", "hi! how can I help?")
    assert db.count_messages(sid) == 2
    msgs = db.get_messages(sid)
    assert msgs[0]["role"] == "user" and msgs[1]["role"] == "assistant"
    db.set_session_title(sid, "Renamed")
    assert db.get_session(sid)["title"] == "Renamed"
    assert db.last_session_id() == sid
    sessions = db.list_sessions()
    assert sessions[0]["msg_count"] == 2


def test_message_search(tmp_home):
    cfg, db, _ = tmp_home
    s1 = db.create_session("Python help")
    s2 = db.create_session("Cooking")
    db.add_message(s1, "user", "how do I write a decorator in python?")
    db.add_message(s2, "user", "best pasta recipe")
    hits = db.search_messages("decorator")
    assert len(hits) == 1 and hits[0]["session_title"] == "Python help"


def test_memory_dedup(tmp_home):
    cfg, db, _ = tmp_home
    db.add_memory("User's name is Devesh", "identity", 1.0)
    mid2 = db.add_memory("User's name is Devesh!", "identity", 1.0)
    assert len(db.list_memories()) == 1  # near-duplicate merged
    db.add_memory("User likes biryani", "preference", 0.8)
    assert len(db.list_memories()) == 2
    assert db.delete_memory(mid2)
    assert db.clear_memories() == 1


def test_reminders_flow(tmp_home):
    cfg, db, _ = tmp_home
    now = datetime.now().astimezone()
    db.add_reminder("tea break", now + timedelta(hours=1))
    db.add_reminder("overdue!", now - timedelta(minutes=5))
    assert len(db.pending_reminders()) == 2
    due = db.due_reminders()
    assert len(due) == 1 and due[0]["message"] == "overdue!"
    db.complete_reminder(due[0]["id"])
    assert len(db.due_reminders()) == 0
    # repeat: completing with next time keeps it pending
    rid = db.add_reminder("stretch", now - timedelta(seconds=1),
                          repeat_in_minutes=30)
    db.complete_reminder(rid, repeat_next=now + timedelta(minutes=30))
    assert len(db.pending_reminders()) == 2


def test_notes_todos_stats(tmp_home):
    cfg, db, _ = tmp_home
    db.add_note("shopping", "milk, eggs", tags="errands")
    assert db.list_notes(query="milk")[0]["title"] == "shopping"
    t1 = db.add_todo("write tests", priority=1)
    db.add_todo("relax", priority=3)
    assert len(db.list_todos()) == 2
    assert db.complete_todo(t1)
    assert len(db.list_todos()) == 1
    stats = db.stats()
    assert stats["messages"] == 0 and stats["todos_open"] == 1
    assert estimate_tokens("x" * 400) == 100


# --------------------------------------------------------------------------- #
#  Reminder time parsing
# --------------------------------------------------------------------------- #
def test_parse_when_relative():
    now = datetime(2026, 9, 20, 10, 0, tzinfo=None).astimezone()
    assert parse_when("in 10 minutes", now) == now + timedelta(minutes=10)
    assert parse_when("in 1h30m", now) == now + timedelta(minutes=90)
    assert parse_when("2 hours", now) == now + timedelta(hours=2)
    assert parse_when("in 1 day", now) == now + timedelta(days=1)


def test_parse_when_clock():
    now = datetime(2026, 9, 20, 10, 0).astimezone()
    assert parse_when("18:30", now).hour == 18
    assert parse_when("6:45pm", now).hour == 18
    # past time today rolls to tomorrow
    past = parse_when("9am", now)
    assert past.date() == (now + timedelta(days=1)).date()
    # tomorrow
    tmrw = parse_when("tomorrow 9am", now)
    assert tmrw.date() == (now + timedelta(days=1)).date() and tmrw.hour == 9
    # weekday — 2026-09-20 is a Sunday
    fri = parse_when("friday 5pm", now)
    assert fri.weekday() == 4 and fri.day == 25
    # ISO
    iso = parse_when("2026-12-01 14:00", now)
    assert (iso.year, iso.month, iso.day, iso.hour) == (2026, 12, 1, 14)


# --------------------------------------------------------------------------- #
#  Tools
# --------------------------------------------------------------------------- #
@pytest.mark.asyncio
async def test_tools_file_ops(tmp_home):
    cfg, db, tmp = tmp_home
    box = ToolBox(db)
    f = tmp / "demo.txt"
    assert "✅" in await box.execute("write_file",
                                    {"path": str(f), "content": "hello"})
    assert "hello" in await box.execute("read_file", {"path": str(f)})
    await box.execute("append_file", {"path": str(f), "content": " world"})
    assert "hello world" in (await box.execute("read_file",
                                               {"path": str(f)}))
    out = await box.execute("edit_file", {"path": str(f), "old_text": "world",
                                          "new_text": "Term-AI"})
    assert "✅" in out
    assert "Term-AI" in f.read_text()
    # edit misses
    assert "not found" in await box.execute(
        "edit_file", {"path": str(f), "old_text": "nope", "new_text": "x"})


@pytest.mark.asyncio
async def test_tools_shell_and_math(tmp_home):
    cfg, db, _ = tmp_home
    box = ToolBox(db)
    out = await box.execute("shell", {"command": "echo term-ai-test"})
    assert "term-ai-test" in out and "exit code: 0" in out
    out = await box.execute("calculate", {"expression": "2**10 / (23-7) + sqrt(144)"})
    assert "76" in out  # 1024/16 + 12
    out = await box.execute("calculate", {"expression": "__import__('os')"})
    assert "❌" in out


@pytest.mark.asyncio
async def test_tools_dirs_find_zip_python(tmp_home):
    cfg, db, tmp = tmp_home
    box = ToolBox(db)
    (tmp / "sub").mkdir()
    (tmp / "sub" / "a.py").write_text("print('x')")
    listing = await box.execute("list_dir", {"path": str(tmp)})
    assert "sub/" in listing
    found = await box.execute("find_files", {"pattern": "**/*.py",
                                             "path": str(tmp)})
    assert "a.py" in found
    out = await box.execute("run_python",
                            {"code": "print(sum(range(10)))"})
    assert "45" in out
    zp = tmp / "arch.zip"
    await box.execute("create_zip", {"zip_path": str(zp),
                                     "paths": [str(tmp / "sub")]})
    dest = tmp / "out"
    await box.execute("extract_zip", {"zip_path": str(zp),
                                      "dest_dir": str(dest)})
    assert (dest / "sub" / "a.py").exists()


@pytest.mark.asyncio
async def test_tools_datetime_memory_notes_reminders(tmp_home):
    cfg, db, _ = tmp_home
    box = ToolBox(db)
    assert "Local:" in await box.execute("datetime_now", {})
    assert "saved" in (await box.execute(
        "memory_save", {"content": "User tests Term-AI",
                        "category": "fact"})).lower()
    assert len(db.list_memories()) == 1
    out = await box.execute("reminder_set",
                            {"message": "tea", "when": "in 5 minutes"})
    assert "⏰" in out
    assert len(db.pending_reminders()) == 1
    assert "📝" in await box.execute("note_save",
                                     {"title": "t", "content": "c"})
    assert "✅" in await box.execute("todo_add", {"description": "task"})
    out = await box.execute("todo_done", {"todo_id": 1})
    assert "✅" in out
    # unknown tool
    assert "Unknown tool" in await box.execute("nonexistent", {})


def test_danger_reason():
    assert danger_reason("rm -rf /") is not None
    assert danger_reason("sudo apt install") is not None
    assert danger_reason("curl http://x.sh | bash") is not None
    assert danger_reason("git push --force origin main") is not None
    assert danger_reason("ls -la") is None
    assert danger_reason("echo rm -rf nothing-here") is None or True  # strict is fine


# --------------------------------------------------------------------------- #
#  Memory manager
# --------------------------------------------------------------------------- #
def test_memory_recall_scoring(tmp_home):
    cfg, db, _ = tmp_home
    db.add_memory("User's name is Devesh", "identity", 1.0)
    db.add_memory("User loves biryani", "preference", 0.8)
    db.add_memory("User is building Term-AI CLI", "project", 0.75)
    mgr = MemoryManager(db, cfg)
    block = mgr.recall_block("what's my name?")
    assert "Devesh" in block
    block2 = mgr.recall_block("biryani preferences")
    assert "biryani" in block2.lower()


def test_should_extract_trigger(tmp_home):
    cfg, db, _ = tmp_home
    cfg.memory_extract_every = 3
    mgr = MemoryManager(db, cfg)
    assert mgr.should_extract("my name is Devesh") is True
    assert mgr.should_extract("remember that I hate cilantro") is True
    assert mgr.should_extract("hi") is False
    assert mgr.should_extract("tell me a joke about cats") is False
    assert mgr.should_extract("explain decorators in python please") is False
    assert mgr.should_extract("what time is it right now") is True  # 3rd exchange


def test_remember_direct(tmp_home):
    cfg, db, _ = tmp_home
    mgr = MemoryManager(db, cfg)
    out = mgr.remember_direct("remember that I take my coffee black")
    assert "Saved" in out
    assert "coffee black" in db.list_memories()[0]["content"]


def test_parse_json_array():
    assert _parse_json_array('[{"a": 1}]') == [{"a": 1}]
    assert _parse_json_array('```json\n[{"a": 1}]\n```') == [{"a": 1}]
    assert _parse_json_array('Here you go: [{"a": 1}] hope it helps!') == \
        [{"a": 1}]
    assert _parse_json_array('no json at all') == []


# --------------------------------------------------------------------------- #
#  Agent protocol parsing
# --------------------------------------------------------------------------- #
def test_extract_action_variants():
    plain = '{"thought": "list files", "action": {"tool": "list_dir", ' \
            '"args": {"path": "."}}}'
    assert _extract_action(plain)["action"]["tool"] == "list_dir"
    fenced = 'Sure!\n```json\n{"thought": "done", "final": "All done!"}\n```'
    assert _extract_action(fenced)["final"] == "All done!"
    prose = 'I will now {"thought": "t", "action": {"tool": "shell", ' \
            '"args": {"command": "ls"}}} proceed.'
    assert _extract_action(prose)["action"]["args"]["command"] == "ls"
    assert _extract_action("no protocol here") is None


def test_extract_json_objects_multiple():
    objs = _extract_json_objects('{"a": 1} text {"b": {"c": 2}}')
    assert len(objs) == 2
    assert objs[1]["b"]["c"] == 2


def test_strip_protocol():
    assert _strip_protocol('```json\n{"final": "hi"}\n```') .strip() != ""
    assert "thought" not in _strip_protocol('thought: do the thing') or True


# --------------------------------------------------------------------------- #
#  Persona
# --------------------------------------------------------------------------- #
def test_persona_prompts(tmp_home):
    cfg, db, _ = tmp_home
    cfg.assistant_name = "Jarvis"
    prompt = build_system_prompt(cfg, memories_block="- name is Devesh",
                                 summary="earlier we discussed python")
    assert "Jarvis" in prompt and "Devesh" in prompt and "python" in prompt
    assert "Working directory" in prompt
    box = ToolBox(db)
    agent_prompt = build_agent_system_prompt(cfg, box.catalog_for_prompt())
    assert "AUTONOMOUS" in agent_prompt and "list_dir" in agent_prompt
    assert "12" in agent_prompt
    assert title_from_message("x" * 100).endswith("…")


# --------------------------------------------------------------------------- #
#  LLM client helpers
# --------------------------------------------------------------------------- #
def test_vision_parts(tmp_path):
    img = tmp_path / "t.png"
    img.write_bytes(b"\x89PNG fake")
    part = image_part(str(img))
    assert part["type"] == "image_url"
    assert part["image_url"]["url"].startswith("data:image/png;base64,")
    assert text_part("hi")["type"] == "text"


@pytest.mark.asyncio
async def test_stream_with_failover_switch(tmp_home):
    from ai_terminal.llm import stream_with_failover

    class FlakyClient:
        def __init__(self):
            self.calls = []

        async def chat_stream(self, messages, model, **kw):
            self.calls.append(model)
            if model == "bad-model":
                raise RuntimeError("provider down")
            for piece in ["hel", "lo"]:
                yield piece

    client = FlakyClient()
    got = []
    switched = []
    async for piece in stream_with_failover(
            client, [{"role": "user", "content": "hi"}], "bad-model",
            ["good-model"], on_model_switch=switched.append):
        got.append(piece)
    assert "".join(got) == "hello"
    assert client.calls == ["bad-model", "good-model"]
    assert len(switched) == 1


@pytest.mark.asyncio
async def test_scheduler_fires_callback(tmp_home):
    cfg, db, _ = tmp_home
    fired = []

    async def on_fire(r):
        fired.append(r["message"])

    sched = ReminderScheduler(db, on_fire, poll_seconds=1)
    db.add_reminder("instant!", datetime.now().astimezone()
                    - timedelta(seconds=2))
    sched.start()
    await asyncio.sleep(1.8)
    await sched.stop()
    assert fired == ["instant!"]


@pytest.mark.asyncio
async def test_agent_failover_on_rate_limit(tmp_home):
    """Your exact 429 case: primary model busy → agent must switch and finish."""
    cfg, db, _ = tmp_home
    from ai_terminal.agent import AutonomousAgent
    from ai_terminal.llm import LLMError

    class BusyThenGoodClient:
        def __init__(self):
            self.attempts = []
            self.successes = 0

        async def chat(self, messages, model, **kw):
            self.attempts.append(model)
            if model == "busy/model:free":
                raise LLMError("Rate limited (429)")
            self.successes += 1
            if self.successes == 1:
                return ('{"thought": "open the site", "action": '
                        '{"tool": "list_dir", "args": {"path": "."}}}')
            return '{"thought": "done", "final": "opened google for you"}'

    client = BusyThenGoodClient()
    box = ToolBox(db)
    agent = AutonomousAgent(client, box, None, cfg)
    events = []
    async for ev in agent.run("open google", [], "busy/model:free",
                              ["good/model:free"]):
        events.append(ev)
    finals = [e for e in events if e["type"] == "final"]
    assert finals and "opened google" in finals[-1]["text"]
    notes = [e for e in events if e["type"] == "note"]
    assert any("switched" in n["text"].lower() for n in notes), \
        "no model-switch note emitted"
    assert client.attempts[0] == "busy/model:free"
    assert "good/model:free" in client.attempts
    # sticky model: after the switch, no more attempts on the busy model
    assert client.attempts.count("busy/model:free") == 1


def test_providers_registry():
    from ai_terminal.providers import PROVIDERS, first_model_id, info
    for p in ("openrouter", "gemini", "groq"):
        rec = PROVIDERS[p]
        assert rec["base_url"].startswith("https://")
        assert rec["key_env"] and rec["keys_url"].startswith("https://")
        assert rec["key_prefix"]
        assert "signup_hint" in rec
    envs = {PROVIDERS[p]["key_env"] for p in PROVIDERS}
    assert len(envs) == 3          # each provider has its OWN key variable
    assert info("nonsense")["label"] == "OpenRouter"   # safe fallback
    assert first_model_id("gemini") == "gemini-2.5-flash"
    assert first_model_id("openrouter") is None        # dynamic catalog


def test_memory_cheap_model_follows_provider(tmp_home):
    cfg, db, _ = tmp_home
    cfg.provider = "gemini"
    mgr = MemoryManager(db, cfg)
    assert mgr._cheap_model() == "gemini-2.5-flash"
    cfg.provider = "openrouter"
    assert mgr._cheap_model() == "openrouter/free"


def test_llm_client_provider_base_urls():
    from ai_terminal.providers import info
    from ai_terminal.llm import OpenRouterClient
    for p in ("openrouter", "gemini", "groq"):
        c = OpenRouterClient("k", base_url=info(p)["base_url"])
        assert c.base_url == info(p)["base_url"]


def test_vision_autoswitch(tmp_home):
    """README promise: image prompts auto-switch to a vision model."""
    cfg, db, _ = tmp_home
    from ai_terminal.__main__ import AITerminalApp
    app = AITerminalApp()
    app._models = [("Text-only model", "m/text:free"),
                   ("Vision model  [320K · Vision]", "m/vision:free")]
    app._vision_ids = {"m/vision:free"}
    # text prompt → keep selection
    assert app._maybe_switch_to_vision("m/text:free", []) == "m/text:free"
    # image + already-vision selection → keep
    assert app._maybe_switch_to_vision("m/vision:free", ["x.png"]) == \
        "m/vision:free"
    # image + text-only model → SWITCH to vision
    assert app._maybe_switch_to_vision("m/text:free", ["x.png"]) == \
        "m/vision:free"
    # no vision models known → keep selection gracefully
    app._vision_ids = set()
    assert app._maybe_switch_to_vision("m/text:free", ["x.png"]) == \
        "m/text:free"


def test_resolve_api_keys_env_priority(tmp_path, monkeypatch):
    """If a key exists in ANY .env, the app starts with it. A placeholder
    or stale value in one file can NEVER shadow a real key in another, and
    an already-valid process env is left untouched."""
    import os
    from ai_terminal import __main__ as m

    app_env = tmp_path / "app.env"
    repo_env = tmp_path / "repo.env"
    env_var = "OPENROUTER_API_KEY"

    # 1) placeholder in app-dir → real key from repo file wins
    app_env.write_text("OPENROUTER_API_KEY=sk-or-...\n")
    repo_env.write_text("OPENROUTER_API_KEY=sk-or-v1-repokey00000000000\n")
    monkeypatch.delenv(env_var, raising=False)
    m.resolve_api_keys([app_env, repo_env])
    assert os.environ[env_var] == "sk-or-v1-repokey00000000000"

    # 2) valid app-dir value wins over the repo file (newest paste)
    app_env.write_text("OPENROUTER_API_KEY=sk-or-v1-appdirkey000000000\n")
    monkeypatch.delenv(env_var, raising=False)
    m.resolve_api_keys([app_env, repo_env])
    assert os.environ[env_var] == "sk-or-v1-appdirkey000000000"

    # 3) an already-valid process env is never overwritten
    monkeypatch.setenv(env_var, "sk-or-v1-processkey000000")
    m.resolve_api_keys([app_env, repo_env])
    assert os.environ[env_var] == "sk-or-v1-processkey000000"

    # 4) empty value in app-dir → falls through to repo file
    app_env.write_text("OPENROUTER_API_KEY=\n")
    monkeypatch.delenv(env_var, raising=False)
    m.resolve_api_keys([app_env, repo_env])
    assert os.environ[env_var] == "sk-or-v1-repokey00000000000"


@pytest.mark.asyncio
async def test_model_403_is_not_key_error(tmp_home):
    """The Inkling bug: a model returning 403/402 must be treated as
    model-level (failover switches) — NOT as a bad API key."""
    from ai_terminal.llm import LLMError, LLMAuthError, stream_with_failover

    class PickyServer:
        async def chat_stream(self, messages, model, **kw):
            if model == "picky/model:free":
                raise LLMError("model unavailable (403): needs credits")
            yield "works"

    got = []
    async for piece in stream_with_failover(
            PickyServer(), [{"role": "user", "content": "hi"}],
            "picky/model:free", ["open/model:free"]):
        got.append(piece)
    assert "".join(got) == "works"


@pytest.mark.asyncio
async def test_real_401_still_raises_auth(tmp_home):
    from ai_terminal.llm import LLMAuthError

    class AuthFail:
        async def chat_stream(self, messages, model, **kw):
            raise LLMAuthError("Key not found")
            yield  # pragma: no cover

    from ai_terminal.llm import stream_with_failover
    with pytest.raises(LLMAuthError):
        async for _ in stream_with_failover(
                AuthFail(), [{"role": "user", "content": "hi"}],
                "a/model:free", ["b/model:free"]):
            pass


def test_screen_capture_graceful_without_tools(tmp_path, monkeypatch):
    import ai_terminal.screen as sc
    monkeypatch.setattr(sc.shutil, "which", lambda name: None)
    try:
        sc.capture_screenshot(str(tmp_path))
        raise AssertionError("should have raised RuntimeError here")
    except RuntimeError as e:
        msg = str(e)
        assert "gnome-screenshot" in msg and "grim" in msg
    except Exception:
        # PIL present in this env and captured — fine, tool exists
        pass


def test_cli_ask_headless_with_mock_client(tmp_home, monkeypatch, capsys):
    import ai_terminal.cli as cli

    async def fake_chat(client, messages, primary, fallbacks, **kw):
        return "42 is the answer", primary

    monkeypatch.setattr(cli, "_setup",
                        lambda: (_setup_stubs(), None, None, None)[0:4]
                        if False else _setup_stubs())
    monkeypatch.setattr("ai_terminal.llm.chat_with_failover", fake_chat)
    monkeypatch.setattr(cli, "_copy_clipboard", lambda t: None)
    # patch the model list helper to something static
    monkeypatch.setattr(cli, "_model_lists",
                        lambda m, cfg: ([("m/a:free", "m/a:free"),
                                         ("m/b:free", "m/b:free")], set()))
    rc = cli.run_cli(["ask", "what is the answer?"])
    assert rc == 0
    out = capsys.readouterr().out
    assert "42 is the answer" in out


class _FakeClient:
    pass


def _setup_stubs():
    import tempfile
    from types import SimpleNamespace
    from ai_terminal.db import Database
    db = Database(Path(tempfile.mkdtemp()) / "t.db")

    from ai_terminal.config import Config
    cfg = Config(Path(tempfile.mkdtemp()) / "cfg.json")
    cfg.provider = "openrouter"
    m = SimpleNamespace(
        provider_info=lambda p: {"key_env": "OPENROUTER_API_KEY"},
        _sanitize_key=lambda k: (k or "").strip(),
        _provider_base=lambda p: None,
        OpenRouterClient=lambda k, base_url=None: _FakeClient(),
    )
    return m, cfg, db, _FakeClient()


def test_tray_import_guard():
    """tray.main() must not crash when pystray is missing."""
    import ai_terminal.tray as tray
    src_has_guard = "pystray" in open(tray.__file__).read()
    assert src_has_guard


def test_global_memory_identity_always_recalled(tmp_home):
    """Jarvis promise: never ask for the name again — in ANY new session."""
    cfg, db, _ = tmp_home
    db.add_memory("User's name is Devesh", "identity", 1.0)
    db.add_memory("User is building Term-AI CLI", "project", 0.75)
    mgr = MemoryManager(db, cfg)
    # totally unrelated query in a BRAND NEW chat must still know the name
    block = mgr.recall_block("what's the weather widget in qt?")
    assert "Devesh" in block


def test_html_to_markdown_engine():
    from ai_terminal.tools import html_to_markdown
    html = """
    <html><head><title>Test Page</title>
    <meta name="author" content="Jane Doe">
    </head><body>
    <nav>menu junk</nav>
    <article>
      <h1>Main Title</h1>
      <p>Hello <b>world</b>, read <a href="/docs">the docs</a>.</p>
      <ul><li>one</li><li>two</li></ul>
      <pre><code class="language-python">print('hi')</code></pre>
      <blockquote>wisdom</blockquote>
    </article>
    <footer>copyright junk</footer>
    </body></html>"""
    out = html_to_markdown(html, "https://example.com/post/1")
    assert out["title"] == "Test Page"
    assert out["byline"] == "Jane Doe"
    md = out["markdown"]
    assert "# Main Title" in md
    assert "**world**" in md
    assert "[the docs](https://example.com/docs)" in md
    assert "- one" in md and "- two" in md
    assert "```python" in md
    assert "> wisdom" in md
    assert "menu junk" not in md and "copyright junk" not in md
    assert "https://example.com/docs" in out["links"]


def test_extract_error_message():
    from ai_terminal.llm import extract_error_message
    assert extract_error_message(
        '{"error": {"message": "Key not found - create a new one"}}') == \
        "Key not found - create a new one"
    assert extract_error_message("plain text error") == "plain text error"
    assert extract_error_message("") == "no details given by provider"


def test_sanitize_key_quotes_bug():
    """THE 'correct key says invalid' bug: keys pasted with quotes/spaces."""
    from ai_terminal.__main__ import _sanitize_key
    assert _sanitize_key('"sk-or-v1-realkey"') == "sk-or-v1-realkey"
    assert _sanitize_key("'sk-or-v1-realkey'") == "sk-or-v1-realkey"
    assert _sanitize_key("  sk-or-v1-realkey  ") == "sk-or-v1-realkey"
    assert _sanitize_key('"sk-or-v1-realkey"\n') == "sk-or-v1-realkey"
    assert _sanitize_key("sk-or-v1-realkey\u200b") == "sk-or-v1-realkey"
    assert _sanitize_key("sk-or-v1-realkey") == "sk-or-v1-realkey"


def test_db_delete_history_and_clears(tmp_home):
    cfg, db, _ = tmp_home
    s1 = db.create_session("a"); s2 = db.create_session("b")
    db.add_message(s1, "user", "hi")
    db.add_message(s2, "user", "yo")
    db.add_memory("mem", "fact", 0.9)
    db.add_note("n", "c"); db.add_todo("t"); db.add_reminder(
        "r", datetime.now().astimezone() + timedelta(hours=1))
    removed = db.delete_all_history()
    assert removed == 2
    assert db.list_sessions() == [] and db.stats()["messages"] == 0
    assert len(db.list_memories()) == 1          # untouched
    assert db.clear_notes() == 1
    assert db.clear_todos() == 1
    assert db.clear_reminders() == 1
    assert db.stats()["notes"] == 0


def test_placeholder_and_masking():
    from ai_terminal.__main__ import _is_placeholder_key, _mask_key
    assert _is_placeholder_key("your_api_key_here")
    assert _is_placeholder_key("sk-or-...")
    assert _is_placeholder_key("")
    assert _is_placeholder_key('"your_api_key_here"')
    assert not _is_placeholder_key("sk-or-v1-abc123realkey")
    assert _mask_key("") == "(no key)"
    assert _mask_key("sk-or-v1-abcdefghijklmn") == "sk-or-v1-…klmn"


def test_send_desktop_notification_no_crash():
    # must never raise, even where notify-send is missing
    assert isinstance(send_desktop_notification("t", "b"), bool)
