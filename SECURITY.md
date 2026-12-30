# Security Policy

## 🔒 Supported versions

| Version | Supported |
|---------|-----------|
| 3.0.x   | ✅ yes    |
| 2.1.x   | ⚠️ best-effort |
| < 2.1   | ❌ no     |

## 📬 Reporting a vulnerability

**Please do NOT open a public issue for security problems.**

Report privately via:
1. GitHub → **Security** tab → "Report a vulnerability" (private disclosure), or
2. Email: **devesh.ai.projects@gmail.com** (replace with your preferred contact)

Include: what's vulnerable, how to reproduce, and the impact. You'll get an
acknowledgement within **72 hours**, and a fix or mitigation plan as soon as
possible. Credit in the release notes unless you prefer to stay anonymous.

## 🛡️ Scope & design notes

Term-AI is a terminal AI assistant with real system capabilities — this is
what it can and cannot do, security-wise:

**In scope for reports:**
- Bypass of the dangerous-command confirmation gate (e.g. `sudo`, `rm -rf`
  detection in `tools.py`)
- Tool execution without user consent when consent is expected
- Path-traversal or unsafe extraction in zip handling
- Prompt-injection that could cause the agent to run destructive commands
- Any code that sends user data (chats, memory, screenshots) to a network
  endpoint other than the configured LLM provider

**Explicitly out of scope:**
- The LLM provider's own security (OpenRouter/Gemini/Groq — report to them)
- Attacks requiring local access to `~/.term-ai/` (that directory is
  user-private by OS permissions by design)
- Feature requests (use Issues for those)

## 🏠 Data handling promise

* All chats, memories, notes, todos and reminders are stored **locally only**
  in `~/.term-ai/term_ai.db` (SQLite).
* Nothing is uploaded anywhere except the prompts you send to the AI provider
  you configured.
* Screenshots taken by the screen-look feature are saved locally and only
  sent to the vision model when you explicitly trigger it.
