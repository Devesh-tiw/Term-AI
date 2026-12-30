<div align="center">

# Term-AI v3

### Your Autonomous AI Assistant for the Terminal

**ChatGPT-like conversation that remembers you forever (SQL), plus a real autonomous
agent that plans → uses tools → self-corrects → finishes your work. Reminders,
notes, to-dos, web search, voice in & out — all in one installable CLI.**

[![PyPI](https://img.shields.io/pypi/v/multi-model-term-ai?logo=pypi&logoColor=white)](https://pypi.org/project/multi-model-term-ai/)
![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white)
![Textual](https://img.shields.io/badge/UI-Textual-7B42BC)
![SQLite](https://img.shields.io/badge/Memory-SQLite-003B57?logo=sqlite&logoColor=white)
![OpenRouter](https://img.shields.io/badge/Models-OpenRouter-6467F2)
![Tests](https://img.shields.io/badge/Tests-48%20passing-2EA043)

[Demo](#demo) · [What's new in v3](#whats-new-in-v3) · [Features](#features) · [Install](#installation) · [Agent mode](#-agent-mode) · [Commands](#-every-command) · [Architecture](#architecture)

</div>

---

## Overview

Term-AI is a terminal-native AI assistant that behaves like ChatGPT but can
actually **do** things on your machine. Launch it with one global command:

```bash
ai-agent        # or: term-ai
```

Everything you say and everything I reply is **stored in a local SQL database** —
close the terminal, reboot, come back next month: your full history, long-term
memories, notes, to-dos and reminders are all still there.

---

## Demo

<div align="center">

<!-- v2.1 demo (replace with the new v3 recording!) -->
https://github.com/user-attachments/assets/963743da-e99f-45b9-a973-7f7fde73c385

<img src="asset/newupdated.png" alt="Term-AI terminal interface" width="850" />

*v3 recording tips: record the arc-reactor switching STANDBY → PROCESSING →
RESPONDING, an F7 agent run, F10 screen-look, and the /history section.
On GNOME: Ctrl+Alt+Shift+R (WebM). Then drag the file into this README on
GitHub and swap the URL above.*

</div>

---

## What's new in v3

v2 was a chat box with a few slash commands. v3 is an **assistant**:

| | v2.1 | v3.0 |
|---|---|---|
| Chat history | ❌ gone on exit | ✅ **every message in SQLite** — `/resume`, `/search`, `/export` |
| Memory of *you* | ❌ none | ✅ **long-term memory** learned automatically, recalled in every future chat |
| Agent | grep'd `/shell` lines from replies | ✅ **true autonomous loop**: plan → tool → observe → self-correct → finish |
| Tools | 4 | ✅ **25+** (web search, files, code exec, system, clipboard, music, zip…) |
| Reminders | ❌ | ✅ natural language (`/remind 10m stretch`) + desktop popup + voice |
| Notes / To-dos | ❌ | ✅ stored in SQL, searchable |
| Replies | one blob after wait | ✅ **live token streaming** |
| Model failures | crash | ✅ **automatic failover** to next free model |
| Long chats | overflow the context | ✅ **auto-compaction** — chat forever |
| Persona | generic | ✅ warm ChatGPT-style personality, learns your name, mirrors your language (incl. Hindi/Hinglish) |

---

## Features

### ⚡ J.A.R.V.I.S-style HUD
An amber **arc-reactor** sits at the top of the app and reacts to everything:
`S T A N D B Y` (slow pulse) → `P R O C E S S I N G` (spinning) while thinking
→ `R E S P O N D I N G` (heartbeat) while streaming → `S P E A K I N G` during
voice. The whole UI wears the amber-on-black HUD theme from the demo.

### 🧠 Talks like ChatGPT, remembers like a friend
- Warm, natural conversation — no corporate helpdesk tone.
- **Global memory across ALL chats**: learn your name/preferences/projects
  once — every new chat already knows them. Core facts (importance ≥ 0.85)
  are injected into **every** session automatically; you never re-introduce
  yourself.
- `/memory` shows everything it knows; `/forget` removes; "remember that …"
  saves instantly.
- Replies in whatever language you write in — English, Hindi, Hinglish, code.

### 💾 SQL chat memory (SQLite, zero-config)
- Every message of every session stored in `~/.term-ai/term_ai.db` (WAL mode).
- Sessions are **auto-titled** ("Integration Test Chat"), listable, resumable.
- `/search` full-text search across **all** your history.
- `/export md|json` — take your data anywhere.

### 🤖 Agent mode (F7) — fully autonomous
Give it a goal like *"organise my downloads folder by file type"* or
*"find all TODO comments in this repo and write them to a report"* — it:

1. **Plans** the steps,
2. **Executes one tool per step** (shell, files, web, Python, …),
3. **Reads the real output**, adapts when something fails,
4. **Verifies** its own work before claiming success,
5. Finishes with a human summary of what was done.

Safety: risky shell commands (`sudo`, `rm -rf`, disk ops, force-push…)
are detected and **always require your confirmation** — even mid-autonomous-run.
Step budget (default 12) is configurable. `F9` stops the agent anytime.

### 🧰 25+ real tools
`shell` · `read_file` · `write_file` · `append_file` · `edit_file` · `list_dir`
· `find_files` · `run_python` · `create_zip` · `extract_zip` · `web_search`
(keyless DuckDuckGo) · `fetch_url` · `open_url` · `open_app` · `play_music`
(Spotify/YouTube) · `clipboard_read/write` · `notification` · `sysinfo`
· `list_processes` · `datetime_now` · `calculate` · `memory_save`
· `reminder_set` · `note_save/search` · `todo_add/list/done`

### 👑 King of web scraping
- `fetch_url` runs a **readability-grade engine**: strips nav/ads/cookie
  banners/modals/comments, finds the real article, and returns clean
  **Markdown** — headings, links, lists, code blocks with language hints,
  block-quotes, even tables.
- Extracts **metadata**: title, author, publish date.
- Returns the **top outbound links** so agents can crawl onward.
- Browser-grade headers + Googlebot fallback + patient retries.
- `web_search` never gives up: HTML endpoint → retry → **lite endpoint**
  fallback, clean numbered results with snippets.

### ⏰ Reminders that actually remind you
```bash
/remind 10m stretch
/remind 1h30m check the oven
/remind 18:30 call mom
/remind tomorrow 9am standup
/remind friday 5pm submit report
```
Fires **inside the app** with a desktop notification + transcript entry +
voice announcement. Survives restarts — missed reminders are delivered on launch.
Repeating reminders supported.

### 📝 Notes & ✅ To-dos
```bash
/note Project idea :: build a TUI dashboard
/notes idea          # search
/todo !1 fix the login bug      # !1 = high priority
/done 3
```

### 💬 Sessions
- `Ctrl+N` new chat · `/sessions` list · `/resume <id>` continue · `/search`.
- Context **auto-compaction**: old turns are summarised so the conversation
  never overflows the model's window.

### 🖥️ I can SEE your screen
```bash
/screen                    # I look at your screen and summarise it
/screen what error is showing?
F10                        # same thing, one keypress
ai-agent look "read this error"   # straight from your shell
```
Captures a screenshot (gnome-screenshot/spectacle/grim/scrot on Linux,
native APIs on Windows/macOS), **auto-switches to a vision model**, answers,
and the screenshot is saved in `~/.term-ai/exports/`.

### 📌 Lives on your taskbar
```bash
term-ai-tray        # or: ai-agent tray   (pip install ".[tray]")
```
A 🤖 icon sits in your system tray / menu bar — always on:
- **Open Term-AI** → the assistant in a new terminal window
- **Quick Ask…** → popup question → answer arrives as a desktop
  notification, already copied to your clipboard
- **Look at my screen…** → screenshot + vision answer, same flow

### 💬 Quick answers without opening the app
```bash
ai-agent ask "how do I invert a dict in python?"
```
Prints the answer **and copies it to your clipboard** — perfect with the
tray icon, no copy-paste struggles.

### 🕘 History in its own section
The main screen stays **clean like ChatGPT** — nothing auto-loads. Press
**Ctrl+O** (or `/history`) to open the chat-history section: browse every
saved chat, click to resume, Esc to come back.

### 🧠 Smarter model handling
- **401 = your key** (asks for the key) · **402/403 = that model needs
  credits or a higher tier → silently switches to another free model**
  (no more being kicked to the key screen when you pick a picky model!)
- 429 (busy) → auto-failover across free models, waits and retries if all
  are busy, and auto-rescues via another FREE provider you have a key for.

### 🆓 Three FREE providers — never get blocked

| Provider | Free key from | Free limits | Models |
|---|---|---|---|
| **OpenRouter** (default) | [openrouter.ai/settings/keys](https://openrouter.ai/settings/keys) | ~50 req/day (1000/day after one-time $10 credit) | every free model, live catalog |
| **Google Gemini** | [aistudio.google.com/apikey](https://aistudio.google.com/apikey) | generous daily free tier, vision | Gemini 2.5 Flash & more |
| **Groq** | [console.groq.com/keys](https://console.groq.com/keys) | free & ultra-fast | Llama 3.3 70B, GPT-OSS 120B |

```bash
/provider            # see all three + which key is set
/provider gemini     # switch (past key is verified live — no restart)
/provider groq
/key                 # paste or replace the key anytime
```

**FREE-first auto-rescue:** if your current provider is exhausted (429) and you
have a key for another one, Term-AI **automatically switches and answers** —
you'll see `🔁 auto-switched to Google Gemini (free)` above the reply.

**Key handling that respects you:** if a key already exists in any `.env`,
Term-AI starts silently with it — **it never asks for a key again** (status
bar shows the loaded key; `/key` to change, `/keytest` to diagnose). Keys
pasted with quotes (`"sk-or-…"`) or stray spaces are cleaned automatically,
the setup screen verifies every key live before accepting it, and error
messages show **the provider's own 401 reason** (e.g. "Key not found",
"account unverified") instead of a generic "invalid".

### 🗑️ Your data, your call

```bash
/delete history      # wipe ALL chats & messages (memories/notes kept)
/delete session 3    # delete one chat
/delete memories | notes | todos | reminders
/delete all          # full reset
```
Every delete shows a confirmation — nothing is removed without your ✅.

### 🧭 Multi-model, zero-friction
- Live discovery of **every free OpenRouter model**, filtered to real
  text-chat models, tagged with context size and vision support.
- **Automatic failover**: model rate-limits or dies mid-request → silently
  tries the next free model.
- Image prompts **auto-switch to a vision model**.
- `/model <id>` or `/models` to switch; your pick is remembered.

### 🎙 End-to-end voice
- `F5` talk → Whisper transcribes → sends. `F6` responses spoken with
  natural Azure voices (configurable, e.g. `en-IN-NeerjaNeural`).
- Optional hands-free mode (auto re-listen after each reply).

### 🩸 Health & transparency
- `/doctor` — key validity, network, DB, voice deps, clipboard, tool count.
- `/status` — session stats, context usage, OpenRouter spend.
- `/config` — all settings; lives in `~/.term-ai/config.json`.
- `/name Jarvis` — rename your assistant. It sticks.

---

## Installation

```bash
# from PyPI
pip install multi-model-term-ai

# with voice (STT + TTS)
pip install "multi-model-term-ai[voice]"

# with the taskbar tray icon (screen-seeing uses Pillow too)
pip install "multi-model-term-ai[tray]"

# run
ai-agent
```

First launch walks you through getting a **free** OpenRouter key (one time only).
From source:

```bash
git clone https://github.com/Devesh-tiw/Term-AI
cd Term-AI
pip install -e ".[voice]"
ai-agent
```

---

## 🤖 Agent mode examples

Press `F7` (or flip the Agent switch), then just say:

- *clean up my ~/Downloads folder — group files by type into subfolders*
- *scan this project for TODO/FIXME comments and write TODO_REPORT.md*
- *find the 5 largest files on my home folder and tell me what they are*
- *search the web for the latest Python 3.13 release notes and summarise*
- *back up my notes folder into a zip with today's date*

Watch it plan, run tools, hit problems, adapt, and report back. Say no when
it asks about anything risky — it listens.

---

## ⌨️ Every command

| | |
|---|---|
| *(just type)* | Chat naturally — memories auto-recalled & learned |
| `/help` | Full command reference |
| `/new` · `/sessions` · `/resume <id>` · `/search <q>` · `/export md\|json` | Sessions & history |
| `/memory` · `/remember <fact>` · `/forget <id\|all>` | Long-term memory |
| `/remind <when> <what>` · `/reminders` | Reminders |
| `/note <title> :: <text>` · `/notes [q]` | Notes |
| `/delete history` · `/delete session <id>` · `/delete all` | Delete SQL history (confirmed) |
| `/history` / **Ctrl+O** | Open the chat-history section |
| `/screen` / **F10** | I look at your screen and answer |
| `/todo <task>` · `/todos` · `/done <id>` | To-dos |
| `/tools` | The full tool registry |
| `/shell <cmd>` · `/read <p>` · `/write <p> <t>` · `/fetch <url>` | Direct tools |
| `/model <id>` · `/models` · `/provider` · `/key` | Model & provider control |
| `/name <name>` · `/config` · `/status` · `/doctor` | Assistant settings & health |

**Keys:** `F5` record · `F6` TTS · `F7` agent · `F8` stop TTS · `F9` stop agent · `F10` see screen
· `Ctrl+N` new chat · `Ctrl+O` history · `Ctrl+P` input panel · `Ctrl+Y` copy · `Ctrl+L` clear view · `Ctrl+H` help

---

## Architecture

```
ai_terminal/
├── __main__.py     # Textual TUI — streaming chat, agent UI, 25+ slash commands
├── config.py       # ~/.term-ai/config.json — persona, agent budget, voice…
├── db.py           # SQLite persistence: sessions · messages · memories ·
│                   #   reminders · notes · todos (WAL, migrations-ready)
├── memory.py       # long-term memory: trigger heuristics → LLM extraction →
│                   #   dedup → recall scoring (keyword + importance + recency)
├── agent.py        # autonomous ReAct loop: JSON protocol, step budget,
│                   #   self-correction, salvage mode for weak models
├── tools.py        # 25+ tool registry + dangerous-command safety gate
├── scheduler.py    # reminder poller, natural-language time parser,
│                   #   desktop notifications (Linux/macOS/Windows)
├── llm.py          # native OpenRouter client: SSE streaming, key validation,
│                   #   vision data-URIs, automatic model failover
├── open_router.py  # live free-model discovery (catalog + 6h cache)
├── persona.py      # system prompts: chat persona, agent protocol,
│                   #   memory extraction, compaction, titling
├── providers.py    # the 3 FREE providers (OpenRouter/Gemini/Groq):
│                   #   base URLs, key env-vars, model lists
├── screen.py       # screenshot capture (Linux/Windows/macOS)
├── cli.py          # ai-agent ask / ai-agent look (headless)
└── tray.py         # taskbar icon: Quick Ask + screen look
tests/
├── conftest.py             # singleton reset between tests
├── test_core.py            # 40 unit tests
└── test_app_integration.py # 5 full-app tests (headless TUI)
```

v3 replaced the LangChain binding with a lean native OpenRouter client —
same routing, faster installs, and it unlocks streaming + failover + vision
that the old stack couldn't do cleanly.

### Your data

```
~/.term-ai/
├── term_ai.db      # all chats, memories, reminders, notes, todos
├── config.json     # settings
└── exports/        # /export output
```

100% local. Nothing leaves your machine except the prompts you send to
OpenRouter.

---

## Releasing a new version to PyPI

A plain `git push` does **not** publish. The workflow
`.github/workflows/publish.yaml` triggers on a GitHub **Release**:

```bash
# 1. commit & push your code
git add -A && git commit -m "Term-AI v3.0" && git push

# 2. tag the release
git tag v3.0.0
git push origin v3.0.0

# 3. create the Release
#    → GitHub repo → Releases → Draft a new release
#    → choose tag v3.0.0 → title "Term-AI v3.0" → Publish
```

The Release triggers the workflow: build → publish via **Trusted
Publishing** (no API token needed — already configured when v2.1.0 was
published). Check the Actions tab; when green, `pip install
multi-model-term-ai` gets the new version. One-time checks if publishing
fails: GitHub → Settings → Environments → `pypi` exists; PyPI → project
settings → trusted publisher = this repo + workflow.

⚠️ PyPI never allows re-uploading the same version number — bump
`version` in `pyproject.toml` (and `ai_terminal/__init__.py`) before the
next release.

## Testing

```bash
pip install -e ".[dev]"
pytest tests/ -v
```

48 tests: DB CRUD, search & deletion, memory scoring/dedup/triggers, reminder
parsing, dangerous-command detection, agent protocol parsing, agent model
failover (429 → switch → sticky), LLM streaming failover, key sanitizing
(the pasted-quotes bug), provider registry, vision auto-switch, scheduler,
plus full **headless app integration tests** that drive the real TUI through
chat, agent runs, key hot-swap, cross-provider rescue, and `/delete` flows
against a mock provider server.

---

## Roadmap

- [ ] Local embeddings for semantic memory recall
- [ ] MCP (Model Context Protocol) tool plugins
- [ ] Cron-style scheduled agent tasks ("every morning at 9, summarise my calendar")
- [ ] Optional Postgres backend for multi-machine sync
- [ ] Image *generation* tools

---

## Support & Community

If Term-AI makes your terminal smarter:

- ⭐ **Star the repo** — it helps others discover it
- 🐛 **Report bugs / ideas** — Issues & Discussions are open
- 💻 **Contribute** — see [CONTRIBUTING.md](CONTRIBUTING.md) (good first issues available!)
- 💛 **Sponsor** — hit the **Sponsor** button (FUNDING.yml)

By the [Code of Conduct](CODE_OF_CONDUCT.md) — be kind, build cool things.

## Author

**Devesh Tiwari** — [GitHub](https://github.com/Devesh-tiw)

## License

MIT
