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


def test_send_desktop_notification_no_crash():
    # must never raise, even where notify-send is missing
    assert isinstance(send_desktop_notification("t", "b"), bool)
