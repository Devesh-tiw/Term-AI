# Contributing to Term-AI

First of all — **thank you!** Every star, issue, and pull request makes
Term-AI better. This guide gets you from clone to merged PR smoothly.

## 🚀 Quick setup (dev environment)

```bash
# 1. Clone your fork
git clone https://github.com/<your-username>/Term-AI.git
cd Term-AI

# 2. Install in editable mode with dev tools
pip install -e ".[dev]"

# 3. Optional extras (voice / tray)
pip install -e ".[voice,tray]"

# 4. Run the app
ai-agent

# 5. Run the test suite — must be green before any PR
python -m pytest tests/ -v
```

## 🧪 Project layout (know before you edit)

```
ai_terminal/
├── __main__.py     # Textual TUI + slash commands + workers
├── agent.py        # autonomous ReAct loop (JSON protocol)
├── tools.py        # 26+ tool registry + scraping engine
├── db.py           # SQLite persistence (sessions/messages/memories/…)
├── memory.py       # long-term memory extraction & recall
├── llm.py          # native OpenRouter-compatible client (SSE, failover)
├── providers.py    # multi-provider registry (OpenRouter/Gemini/Groq)
├── scheduler.py    # reminders + time parsing + desktop notifications
├── screen.py       # screen capture
├── persona.py      # system prompts
├── config.py       # ~/.term-ai/config.json settings
├── cli.py          # headless: ai-agent ask / look
└── tray.py         # taskbar tray icon
```

## 📝 Ground rules

1. **Tests required** — new features/bugfixes need at least one test.
   `python -m pytest tests/ -q` must pass (currently 48 tests).
2. **Python 3.10+ compatible** — no 3.11+-only syntax (no `Self` typing etc.).
3. **No new heavy dependencies** — we're deliberately lean. Ask first.
4. **User data stays local** — never add code that phones home or sends
   telemetry. Privacy is a core feature.
5. **Security-sensitive tools** (shell, file writes) must keep their
   confirmation gates. Don't weaken safety checks.
6. Keep responses/messages **emoji-light in code**, fine in UI strings.

## 🐛 Reporting bugs

Use the bug report template. Include: OS + Python version, how you ran
Term-AI (TUI/CLI/tray), what you expected vs what happened, and a screenshot
or traceback. **Never paste API keys** in issues!

## 💡 Suggesting features

Open a discussion/issue describing the *problem* you're facing, not just the
solution. Screenshots/mockups of the desired terminal output are magic.

## 🔀 Pull request process

1. Fork → branch from `main`: `git checkout -b feat/my-feature`
2. Make changes **with tests**
3. `python -m pytest tests/ -q` → all green
4. Commit with clear messages (`feat: add X`, `fix: handle Y`)
5. Open the PR using the template; link the issue if one exists
6. A maintainer will review — small PRs merge faster than big ones

## 🧭 Good first issues

Look for issues labelled `good first issue` — tools, small UX improvements,
and docs are great entry points.

Thanks again for contributing! ⭐
