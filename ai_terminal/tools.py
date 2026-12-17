"""
Term-AI tool registry — everything the assistant can actually DO.

Each tool is an async handler with a JSON-style signature used both for the
LLM prompt and for argument validation. Dangerous shell commands are gated
behind a confirmation callback supplied by the UI.
"""
from __future__ import annotations

import ast
import asyncio
import math
import os
import platform
import re
import shutil
import subprocess
import sys
import zipfile
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Awaitable, Callable
from urllib.parse import quote
from urllib.parse import urlparse, parse_qs, unquote

import httpx
from bs4 import BeautifulSoup

try:
    from .db import Database
except ImportError:  # pragma: no cover
    from ai_terminal.db import Database  # type: ignore

ConfirmCB = Callable[[str, str], Awaitable[bool]]

MAX_TOOL_OUTPUT = 6_000  # chars fed back to the model per tool result


# --------------------------------------------------------------------------- #
#  Web-scraping engine — readability-style extraction, HTML → Markdown
# --------------------------------------------------------------------------- #
_JUNK_TAGS = [
    "script", "style", "noscript", "iframe", "svg", "form", "button",
    "select", "textarea", "ins", "nav", "footer", "aside", "header",
]
_JUNK_SELECTORS = [
    "[role=\"banner\"]", "[role=\"navigation\"]", "[role=\"complementary\"]",
    "[aria-hidden=\"true\"]", ".advert", ".ads", ".advertisement",
    ".social-share", ".related", ".sidebar", "#comments", ".cookie",
    ".newsletter", ".popup", ".modal",
]


def _absolute_url(href: str, base_url: str) -> str:
    if not href:
        return ""
    try:
        from urllib.parse import urljoin
        return urljoin(base_url or "", href.strip())
    except Exception:  # noqa: BLE001
        return href


def _md_escape_cell(text: str) -> str:
    return " ".join((text or "").split()).replace("|", "\\|")


def _convert_element(el, base_url: str, out: list, depth: int = 0) -> None:
    """Recursive DOM → Markdown converter for the main content."""
    if depth > 25 or el is None:
        return
    name = getattr(el, "name", None)
    if name is None:                                   # NavigableString
        text = str(el).strip()
        if text:
            out.append(text)
        return
    if name in ("script", "style"):
        return

    if name in ("h1", "h2", "h3", "h4", "h5", "h6"):
        level = int(name[1])
        text = " ".join(el.get_text().split())
        if text:
            out.append("#" * level + " " + text)
    elif name == "p":
        text = _inline_md(el, base_url).strip()
        if text:
            out.append(text)
    elif name in ("ul", "ol"):
        for i, li in enumerate(el.find_all("li", recursive=False), 1):
            bullet = "-" if name == "ul" else f"{i}."
            text = _inline_md(li, base_url).strip()
            if text:
                out.append(f"{bullet} {text}")
    elif name == "pre":
        code = el.get_text()
        if code.strip():
            lang = ""
            code_el = el.find("code")
            if code_el and code_el.get("class"):
                lang = (code_el["class"][0] or "").replace(
                    "language-", "").replace("lang-", "")
            out.append(f"```{lang}\n{code.rstrip()}\n```")
    elif name == "blockquote":
        inner = []
        for child in el.children:
            _convert_element(child, base_url, inner, depth + 1)
        body = " ".join(inner).strip()
        if body:
            out.append("\n".join("> " + ln for ln in body.splitlines()))
    elif name == "table":
        rows = el.find_all("tr")
        for r_i, tr in enumerate(rows[:40]):
            cells = [_md_escape_cell(td.get_text()) for td in
                     tr.find_all(["td", "th"])[:12]]
            if cells:
                out.append("| " + " | ".join(cells) + " |")
            if r_i == 0 and len(rows) > 1:
                out.append("|" + "---|" * len(cells))
    elif name == "hr":
        out.append("---")
    elif name == "br":
        pass
    else:                                              # div, section, article…
        for child in el.children:
            _convert_element(child, base_url, out, depth + 1)


def _inline_md(el, base_url: str) -> str:
    """Inline content → markdown with links/bold/italic preserved."""
    parts: list[str] = []
    for node in el.descendants:
        pass
    # walk children preserving order
    def walk(node):
        for child in node.children:
            cname = getattr(child, "name", None)
            if cname is None:
                text = str(child).strip()
                if text:
                    parts.append(" ".join(text.split()))
            elif cname in ("strong", "b"):
                t = " ".join(child.get_text().split())
                if t:
                    parts.append(f"**{t}**")
            elif cname in ("em", "i"):
                t = " ".join(child.get_text().split())
                if t:
                    parts.append(f"*{t}*")
            elif cname == "code":
                t = " ".join(child.get_text().split())
                if t:
                    parts.append(f"`{t}`")
            elif cname == "a":
                t = " ".join(child.get_text().split()) or "link"
                href = _absolute_url(child.get("href", ""), base_url)
                if href.startswith("http"):
                    parts.append(f"[{t}]({href})")
                else:
                    parts.append(t)
            elif cname == "br":
                parts.append(" ")
            elif cname in ("script", "style"):
                continue
            elif cname in ("ul", "ol"):
                for li in child.find_all("li", recursive=False):
                    t = " ".join(li.get_text().split())
                    if t:
                        parts.append(f"- {t}")
            else:
                walk(child)
    walk(el)
    return " ".join(parts)


def _pick_main_content(soup):
    """Readability heuristic: <article>/<main> first, else the container
    with the most paragraph text."""
    for sel in ("article", "main", "[role=\"main\"]", "#content",
                ".post-content", ".article-body", ".entry-content"):
        node = soup.select_one(sel)
        if node and len(node.get_text().split()) > 120:
            return node
    best, best_score = None, 0
    for candidate in soup.find_all(["div", "section", "body"]):
        score = sum(len(p.get_text().split())
                    for p in candidate.find_all("p"))
        if score > best_score:
            best, best_score = candidate, score
    return best if best is not None else soup.body or soup


def html_to_markdown(html: str, base_url: str = "") -> dict:
    """Full page → {title, byline, published, markdown, links}."""
    soup = BeautifulSoup(html, "html.parser")
    for tag in soup(_JUNK_TAGS):
        tag.decompose()
    for sel in _JUNK_SELECTORS:
        for tag in soup.select(sel):
            tag.decompose()

    title = ""
    if soup.title and soup.title.get_text(strip=True):
        title = soup.title.get_text(strip=True)
    og = soup.find("meta", attrs={"property": "og:title"})
    if not title and og:
        title = og.get("content", "")

    byline = ""
    for sel in ("[rel=\"author\"]", ".author", ".byline",
                "meta[name=\"author\"]"):
        node = soup.select_one(sel)
        if node:
            byline = node.get("content") if node.name == "meta" else \
                node.get_text(strip=True)
            if byline:
                break
    published = ""
    for sel in ("meta[property=\"article:published_time\"]",
                "meta[name=\"date\"]", "time[datetime]"):
        node = soup.select_one(sel)
        if node:
            published = node.get("content") or node.get("datetime") or ""
            if published:
                break

    main = _pick_main_content(soup)
    md_parts: list[str] = []
    _convert_element(main, base_url, md_parts)
    markdown = "\n\n".join(p for p in md_parts if p and p.strip())
    markdown = re.sub(r"\n{3,}", "\n\n", markdown)

    links: list[str] = []
    seen: set[str] = set()
    for a in soup.find_all("a", href=True):
        url = _absolute_url(a["href"], base_url)
        if url.startswith("http") and url not in seen:
            seen.add(url)
            links.append(url)
    return {"title": title, "byline": byline.strip(), "published": published,
            "markdown": markdown, "links": links}



def _cap(text: str, limit: int = MAX_TOOL_OUTPUT) -> str:
    if len(text) <= limit:
        return text
    return text[:limit] + f"\n… [output truncated, {len(text) - limit:,} more chars]"


# --------------------------------------------------------------------------- #
#  Safety
# --------------------------------------------------------------------------- #
_DANGER_PATTERNS: list[tuple[str, str]] = [
    (r"\brm\s+(-[a-zA-Z]*[rf][a-zA-Z]*\s+)*(/|~|\$HOME)\b", "deletes everything under / or home"),
    (r"\brm\s+-[a-zA-Z]*r[a-zA-Z]*f", "recursive force delete"),
    (r"\bsudo\b", "runs with superuser rights"),
    (r"\bmkfs(\.\w+)?\b", "formats a filesystem"),
    (r"\bdd\b\s+.*\bof=", "raw disk write (dd)"),
    (r"\b(shutdown|reboot|halt|poweroff)\b", "shuts down / reboots the machine"),
    (r":\(\)\s*\{.*\};\s*:", "fork bomb"),
    (r"\bchmod\s+-R\s+777\s+/(usr|etc|var|bin|sbin)?\s*$", "mass permission change"),
    (r"\bdel\s+/[fsq]", "Windows force delete"),
    (r"\bformat\b\s+[a-zA-Z]:", "formats a Windows drive"),
    (r"\bgit\s+push\b.*--force", "force-pushes git history"),
    (r"\b(curl|wget)\b.*\|\s*(sudo\s+)?(ba)?sh\b", "pipes a downloaded script straight into a shell"),
    (r">\s*/dev/sd[a-z]", "overwrites a raw disk"),
    (r"\bReg\s+add\b.*\bHKLM\b", "writes to Windows system registry"),
]


def danger_reason(command: str) -> str | None:
    """Return a human reason if the shell command looks dangerous, else None."""
    for pattern, reason in _DANGER_PATTERNS:
        try:
            if __import__("re").search(pattern, command, __import__("re").IGNORECASE):
                return reason
        except Exception:
            continue
    return None


# --------------------------------------------------------------------------- #
#  Tool definition
# --------------------------------------------------------------------------- #
@dataclass
class Tool:
    name: str
    category: str
    description: str
    signature: str          # e.g. "shell(command: str, timeout_s: int = 45)"
    handler: Callable[..., Awaitable[str]]
    dangerous: bool = False  # always confirm before running
    args: dict = field(default_factory=dict)  # arg name -> description


# --------------------------------------------------------------------------- #
#  ToolBox
# --------------------------------------------------------------------------- #
class ToolBox:
    """Holds all tools; executes by name with confirmation gating."""

    def __init__(self, db: Database, confirm_cb: ConfirmCB | None = None):
        self.db = db
        self.confirm_cb = confirm_cb
        self.tools: dict[str, Tool] = {}
        self._register_all()

    # -- registration ------------------------------------------------------
    def _register(self, tool: Tool) -> None:
        self.tools[tool.name] = tool

    def _register_all(self) -> None:
        R = self._register
        # ---- system & files
        R(Tool("shell", "System", "Execute a shell command and get stdout/stderr.",
               "shell(command: str, timeout_s: int = 45)",
               self.t_shell, args={
                   "command": "the shell command to run",
                   "timeout_s": "max seconds to wait (max 180)"}))
        R(Tool("read_file", "Files", "Read a text file from disk.",
               "read_file(path: str)", self.t_read_file,
               args={"path": "file path"}))
        R(Tool("write_file", "Files", "Create or overwrite a file with content.",
               "write_file(path: str, content: str)", self.t_write_file,
               args={"path": "file path", "content": "full file content"}))
        R(Tool("append_file", "Files", "Append content to the end of a file.",
               "append_file(path: str, content: str)", self.t_append_file,
               args={"path": "file path", "content": "text to append"}))
        R(Tool("edit_file", "Files", "Replace an exact snippet inside a file.",
               "edit_file(path: str, old_text: str, new_text: str)",
               self.t_edit_file,
               args={"path": "file path", "old_text": "exact text to find",
                     "new_text": "replacement text"}))
        R(Tool("list_dir", "Files", "List a directory with sizes.",
               "list_dir(path: str = '.', show_hidden: bool = false)",
               self.t_list_dir, args={"path": "directory path"}))
        R(Tool("find_files", "Files",
               "Find files by glob pattern (recursive).",
               "find_files(pattern: str, path: str = '.')", self.t_find_files,
               args={"pattern": "glob e.g. '*.py' or '**/*.csv'",
                     "path": "base directory"}))
        R(Tool("run_python", "System",
               "Run a Python snippet and get its output.",
               "run_python(code: str, timeout_s: int = 20)", self.t_run_python,
               args={"code": "python source to execute"}))
        R(Tool("create_zip", "Files", "Zip files/folders into an archive.",
               "create_zip(zip_path: str, paths: list[str])", self.t_create_zip,
               args={"zip_path": "archive to create", "paths": "paths to include"}))
        R(Tool("extract_zip", "Files", "Extract a zip archive.",
               "extract_zip(zip_path: str, dest_dir: str = '.')",
               self.t_extract_zip,
               args={"zip_path": "archive", "dest_dir": "where to extract"}))
        # ---- web
        R(Tool("web_search", "Web",
               "Search the web (DuckDuckGo, no API key) and get top results.",
               "web_search(query: str, max_results: int = 5)", self.t_web_search,
               args={"query": "search query"}))
        R(Tool("fetch_url", "Web", "Fetch a web page and return clean text.",
               "fetch_url(url: str)", self.t_fetch_url, args={"url": "http(s) URL"}))
        # ---- desktop
        R(Tool("open_url", "Desktop", "Open a URL in the default browser.",
               "open_url(url: str)", self.t_open_url, args={"url": "URL"}))
        R(Tool("open_app", "Desktop", "Launch a desktop application by name.",
               "open_app(name: str)", self.t_open_app, args={"name": "app name"}))
        R(Tool("play_music", "Desktop",
               "Play a song/playlist on Spotify or YouTube.",
               "play_music(query: str)", self.t_play_music,
               args={"query": "song, artist or playlist"}))
        R(Tool("clipboard_read", "Desktop", "Read text from the clipboard.",
               "clipboard_read()", self.t_clipboard_read))
        R(Tool("clipboard_write", "Desktop", "Copy text to the clipboard.",
               "clipboard_write(text: str)", self.t_clipboard_write,
               args={"text": "text to copy"}))
        R(Tool("notification", "Desktop",
               "Show a desktop notification popup.",
               "notification(title: str, body: str = '')", self.t_notification,
               args={"title": "title", "body": "message body"}))
        # ---- info
        R(Tool("sysinfo", "System", "OS, CPU, memory and disk summary.",
               "sysinfo()", self.t_sysinfo))
        R(Tool("list_processes", "System",
               "Top processes by CPU/memory usage.",
               "list_processes(limit: int = 15)", self.t_list_processes))
        R(Tool("screenshot", "Desktop",
               "Capture a screenshot of the user's screen; returns the "
               "saved PNG path.",
               "screenshot()", self.t_screenshot))
        R(Tool("datetime_now", "Info",
               "Current local date, time, weekday and timezone.",
               "datetime_now()", self.t_datetime))
        R(Tool("calculate", "Info",
               "Evaluate a math expression safely.",
               "calculate(expression: str)", self.t_calculate,
               args={"expression": "e.g. 2**10 / (23-7) + sqrt(144)"}))
        # ---- assistant data (memory / notes / todos / reminders)
        R(Tool("memory_save", "Assistant",
               "Save a durable long-term memory about the user.",
               "memory_save(content: str, category: str = 'fact', "
               "importance: float = 0.7)", self.t_memory_save,
               args={"content": "atomic fact, third person"}))
        R(Tool("reminder_set", "Assistant",
               "Set a reminder that fires inside the app (with sound+popup).",
               "reminder_set(message: str, when: str)", self.t_reminder_set,
               args={"message": "what to remind",
                     "when": "e.g. 'in 10 minutes', '18:30', 'tomorrow 9am', "
                             "'friday 5pm', '2026-01-05 14:00'"}))
        R(Tool("note_save", "Assistant", "Save a note.",
               "note_save(title: str, content: str = '', tags: str = '')",
               self.t_note_save, args={"title": "note title",
                                       "content": "note body"}))
        R(Tool("note_search", "Assistant", "Search saved notes.",
               "note_search(query: str = '')", self.t_note_search,
               args={"query": "keyword (empty = list all)"}))
        R(Tool("todo_add", "Assistant", "Add a to-do item.",
               "todo_add(description: str, priority: int = 2)", self.t_todo_add,
               args={"description": "task", "priority": "1 high / 2 normal / 3 low"}))
        R(Tool("todo_list", "Assistant", "List open to-do items.",
               "todo_list()", self.t_todo_list))
        R(Tool("todo_done", "Assistant", "Mark a to-do as done by id.",
               "todo_done(todo_id: int)", self.t_todo_done,
               args={"todo_id": "id from todo_list"}))

    # -- catalogue for prompts ---------------------------------------------
    def catalog_for_prompt(self) -> str:
        lines = []
        for tool in self.tools.values():
            lines.append(f"- `{tool.signature}` — {tool.description}")
        return "\n".join(lines)

    def names(self) -> list[str]:
        return sorted(self.tools)

    # -- execution ----------------------------------------------------------
    async def execute(self, name: str, args: dict[str, Any]) -> str:
        tool = self.tools.get(name)
        if tool is None:
            close = min(self.tools,
                        key=lambda n: _sim(n, name), default=None)
            return f"❌ Unknown tool `{name}`. Closest: `{close}`."
        if tool.dangerous and self.confirm_cb:
            ok = await self.confirm_cb(name, str(args))
            if not ok:
                return "🚫 User declined this action."
        try:
            result = await tool.handler(**(args or {}))
        except TypeError as e:
            return f"❌ Bad arguments for `{name}`: {e}\nSignature: `{tool.signature}`"
        except Exception as e:  # noqa: BLE001 — report, don't crash the agent
            return f"❌ `{name}` failed: {type(e).__name__}: {e}"
        return _cap(str(result))

    async def execute_manual(self, command: str) -> str:
        """Run a user-typed /shell /read /write /fetch command line."""
        parts = command.split(maxsplit=2)
        verb = parts[0].lower()
        try:
            if verb == "/shell":
                cmd = " ".join(parts[1:]) if len(parts) > 1 else ""
                if not cmd:
                    return "❌ Usage: `/shell <command>`"
                return await self.t_shell(cmd)
            if verb == "/read":
                path = parts[1] if len(parts) > 1 else ""
                if not path:
                    return "❌ Usage: `/read <path>`"
                return await self.t_read_file(path)
            if verb == "/write":
                if len(parts) < 3:
                    return "❌ Usage: `/write <path> <text>`"
                return await self.t_write_file(parts[1], parts[2])
            if verb == "/fetch":
                url = parts[1] if len(parts) > 1 else ""
                if not url:
                    return "❌ Usage: `/fetch <url>`"
                return await self.t_fetch_url(url)
            return f"❌ Unknown: `{verb}`. Try `/shell` `/read` `/write` `/fetch`"
        except Exception as e:  # noqa: BLE001
            return f"❌ {type(e).__name__}: {e}"

    # ======================================================================
    #  Handlers — System & files
    # ======================================================================
    async def t_shell(self, command: str, timeout_s: int = 45) -> str:
        if not command or not command.strip():
            return "❌ Empty command."
        timeout_s = max(1, min(int(timeout_s or 45), 180))
        if self.confirm_cb:
            reason = danger_reason(command)
            if reason:
                ok = await self.confirm_cb("shell (dangerous)", f"{command}\n⚠️ {reason}")
                if not ok:
                    return "🚫 User declined this command."
        proc = await asyncio.create_subprocess_shell(
            command,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
        )
        try:
            stdout, stderr = await asyncio.wait_for(proc.communicate(), timeout_s)
        except asyncio.TimeoutError:
            proc.kill()
            return f"⏱ Command timed out after {timeout_s}s and was killed."
        out = stdout.decode(errors="replace").strip()
        err = stderr.decode(errors="replace").strip()
        parts = [f"exit code: {proc.returncode}"]
        if out:
            parts.append(f"stdout:\n{out}")
        if err:
            parts.append(f"stderr:\n{err}")
        if not out and not err:
            parts.append("(no output)")
        return "\n".join(parts)

    async def t_read_file(self, path: str, max_bytes: int = 120_000) -> str:
        p = Path(path).expanduser().resolve()
        if not p.exists():
            return f"❌ Not found: {p}"
        if p.is_dir():
            return await self.t_list_dir(str(p))
        raw = p.read_bytes()[:max_bytes]
        if b"\x00" in raw[:8192]:
            return f"⚠️ {p} is binary ({p.stat().st_size:,} bytes). Use shell for binaries."
        text = raw.decode(errors="replace")
        suffix = "" if p.stat().st_size <= max_bytes else (
            f"\n… [truncated at {max_bytes:,} bytes]")
        return f"File: {p} ({p.stat().st_size:,} bytes)\n```\n{text}{suffix}\n```"

    async def t_write_file(self, path: str, content: str = "") -> str:
        p = Path(path).expanduser().resolve()
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(content, encoding="utf-8")
        return f"✅ Written {len(content):,} chars → {p}"

    async def t_append_file(self, path: str, content: str = "") -> str:
        p = Path(path).expanduser().resolve()
        p.parent.mkdir(parents=True, exist_ok=True)
        with p.open("a", encoding="utf-8") as fh:
            fh.write(content)
        return f"✅ Appended {len(content):,} chars → {p}"

    async def t_edit_file(self, path: str, old_text: str, new_text: str) -> str:
        p = Path(path).expanduser().resolve()
        if not p.exists():
            return f"❌ Not found: {p}"
        text = p.read_text(encoding="utf-8", errors="replace")
        count = text.count(old_text)
        if count == 0:
            return "❌ old_text not found in file — nothing changed. " \
                   "Re-read the file and retry with the exact text."
        p.write_text(text.replace(old_text, new_text, 1), encoding="utf-8")
        return f"✅ Replaced first occurrence ({count} total match(es)) in {p}"

    async def t_list_dir(self, path: str = ".", show_hidden: bool = False) -> str:
        p = Path(path).expanduser().resolve()
        if not p.exists():
            return f"❌ Not found: {p}"
        if not p.is_dir():
            return f"❌ Not a directory: {p}"
        entries = sorted(
            p.iterdir(),
            key=lambda e: (e.is_file(), e.name.lower()),
        )
        lines = []
        for e in entries[:120]:
            if not show_hidden and e.name.startswith("."):
                continue
            try:
                if e.is_dir():
                    lines.append(f"📁 {e.name}/")
                else:
                    size = e.stat().st_size
                    human = f"{size / 1024:.1f}K" if size < 1_048_576 else \
                            f"{size / 1_048_576:.1f}M"
                    lines.append(f"📄 {e.name}  ({human})")
            except OSError:
                continue
        more = f"\n… +{len(entries) - 120} more" if len(entries) > 120 else ""
        return f"Directory: {p}\n" + ("\n".join(lines) or "(empty)") + more

    _SKIP_DIRS = {".git", "node_modules", "__pycache__", ".venv", "venv",
                  ".tox", ".mypy_cache", "dist", "build", ".next"}

    async def t_find_files(self, pattern: str, path: str = ".") -> str:
        base = Path(path).expanduser().resolve()
        if not base.exists():
            return f"❌ Not found: {base}"
        matches = []
        try:
            for m in base.glob(pattern if "*" in pattern or "?" in pattern
                               else f"**/*{pattern}*"):
                if any(part in self._SKIP_DIRS for part in m.parts):
                    continue
                matches.append(m)
                if len(matches) >= 60:
                    break
        except ValueError as e:
            return f"❌ Bad pattern: {e}"
        if not matches:
            return f"No matches for `{pattern}` under {base}"
        listing = "\n".join(str(m) for m in matches[:60])
        extra = f"\n… (showing first 60)" if len(matches) == 60 else ""
        return f"Found {len(matches)} match(es):\n{listing}{extra}"

    async def t_run_python(self, code: str, timeout_s: int = 20) -> str:
        timeout_s = max(1, min(int(timeout_s or 20), 120))
        proc = await asyncio.create_subprocess_exec(
            sys.executable, "-c", code,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
        )
        try:
            stdout, stderr = await asyncio.wait_for(proc.communicate(), timeout_s)
        except asyncio.TimeoutError:
            proc.kill()
            return f"⏱ Python timed out after {timeout_s}s."
        out = stdout.decode(errors="replace").strip()
        err = stderr.decode(errors="replace").strip()
        parts = [f"exit code: {proc.returncode}"]
        if out:
            parts.append(f"stdout:\n{out}")
        if err:
            parts.append(f"stderr:\n{err}")
        return _cap("\n".join(parts))

    async def t_create_zip(self, zip_path: str, paths: list[str]) -> str:
        zp = Path(zip_path).expanduser().resolve()
        zp.parent.mkdir(parents=True, exist_ok=True)
        added = 0
        with zipfile.ZipFile(zp, "w", zipfile.ZIP_DEFLATED) as zf:
            for raw in paths or []:
                p = Path(raw).expanduser()
                if p.is_dir():
                    for f in p.rglob("*"):
                        if f.is_file() and not any(
                                part in self._SKIP_DIRS for part in f.parts):
                            zf.write(f, f.relative_to(p.parent))
                            added += 1
                elif p.is_file():
                    zf.write(p, p.name)
                    added += 1
        return f"✅ {added} file(s) → {zp} ({zp.stat().st_size:,} bytes)"

    async def t_extract_zip(self, zip_path: str, dest_dir: str = ".") -> str:
        zp = Path(zip_path).expanduser().resolve()
        dest = Path(dest_dir).expanduser().resolve()
        dest.mkdir(parents=True, exist_ok=True)
        extracted = 0
        with zipfile.ZipFile(zp) as zf:
            for info in zf.infolist():
                target = (dest / info.filename).resolve()
                if not str(target).startswith(str(dest)):
                    return f"🚫 Blocked unsafe path in zip: {info.filename}"
            zf.extractall(dest)
            extracted = sum(1 for i in zf.infolist() if not i.is_dir())
        return f"✅ Extracted {extracted} item(s) → {dest}"

    # ======================================================================
    #  Handlers — Web
    # ======================================================================
    async def t_fetch_url(self, url: str) -> str:
        """Readability-grade page reader: junk-free Markdown, metadata and
        outbound links. The tool agents should use for any page."""
        url = (url or "").strip()
        if not url.startswith(("http://", "https://")):
            url = "https://" + url
        headers = {
            "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
                          "AppleWebKit/537.36 (KHTML, like Gecko) "
                          "Chrome/124.0 Safari/537.36",
            "Accept": "text/html,application/xhtml+xml,application/xml;q=0.9,*/*;q=0.8",
            "Accept-Language": "en-US,en;q=0.9",
        }
        last_err = None
        async with httpx.AsyncClient(follow_redirects=True, timeout=25) as client:
            for attempt in range(2):                     # patient retries
                try:
                    resp = await client.get(
                        url, headers=headers if attempt == 0 else
                        {"User-Agent": "Mozilla/5.0 (compatible; Googlebot/2.1)"})
                    resp.raise_for_status()
                    break
                except Exception as e:  # noqa: BLE001
                    last_err = e
                    await asyncio.sleep(1.2)
            else:
                return f"❌ Couldn't fetch after retry: {last_err}"
        ctype = resp.headers.get("content-type", "")
        if "html" not in ctype and "text" not in ctype and "xml" not in ctype \
                and "json" not in ctype:
            return (f"⚠️ Non-HTML content ({ctype.split(';')[0]}), "
                    f"{len(resp.content):,} bytes.")
        if "json" in ctype:
            return _cap(f"JSON from {url}:\n{resp.text}", MAX_TOOL_OUTPUT)

        parsed = html_to_markdown(resp.text, str(resp.url))
        md = parsed["markdown"] or "(no readable content found)"
        if len(md) > MAX_TOOL_OUTPUT:
            md = md[:MAX_TOOL_OUTPUT] + "\n… [truncated]"
        meta = [f"Title: {parsed['title'] or url}", f"URL: {resp.url}"]
        if parsed["byline"]:
            meta.append(f"By: {parsed['byline']}")
        if parsed["published"]:
            meta.append(f"Published: {parsed['published']}")
        top_links = "\n".join(f"- {u}" for u in parsed["links"][:15])
        return ("\n".join(meta) +
                f"\n\n---\n\n{md}" +
                (f"\n\n---\nOutbound links:\n{top_links}"
                 if top_links else ""))

    _SEARCH_UA = {"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
                                 "AppleWebKit/537.36 (KHTML, like Gecko) "
                                 "Chrome/124.0 Safari/537.36"}

    @staticmethod
    def _ddg_parse_html(soup: BeautifulSoup, max_results: int) -> list[str]:
        results = []
        for res in soup.select("div.result")[:max_results]:
            a = res.select_one("a.result__a")
            if not a:
                continue
            href = a.get("href", "")
            parsed = urlparse(href)
            if "uddg" in parse_qs(parsed.query):
                href = unquote(parse_qs(parsed.query)["uddg"][0])
            snippet = res.select_one(".result__snippet")
            results.append(
                f"{len(results) + 1}. **{a.get_text(strip=True)}**\n   {href}"
                + (f"\n   {snippet.get_text(' ', strip=True)}"
                   if snippet else ""))
        return results

    @staticmethod
    def _ddg_parse_lite(soup: BeautifulSoup, max_results: int) -> list[str]:
        results = []
        for a in soup.select("a.result-link")[:max_results]:
            href = a.get("href", "")
            parsed = urlparse(href)
            if "uddg" in parse_qs(parsed.query):
                href = unquote(parse_qs(parsed.query)["uddg"][0])
            results.append(f"{len(results) + 1}. **{a.get_text(strip=True)}**"
                           f"\n   {href}")
        # lite layout: snippets live in the following tds
        if results:
            snips = [td.get_text(" ", strip=True)
                     for td in soup.select("td.result-snippet")[:max_results]]
            out = []
            for i, r in enumerate(results):
                out.append(r + (f"\n   {snips[i]}" if i < len(snips) else ""))
            return out
        return results

    async def t_web_search(self, query: str, max_results: int = 5) -> str:
        """Multi-engine-grade search: DDG HTML endpoint with retry, then the
        lite endpoint as fallback. Never gives up on the first hiccup."""
        max_results = max(1, min(int(max_results or 5), 10))
        query = (query or "").strip()
        if not query:
            return "❌ Empty query."
        attempts = [
            ("https://html.duckduckgo.com/html/", self._ddg_parse_html),
            ("https://html.duckduckgo.com/html/", self._ddg_parse_html),
            ("https://lite.duckduckgo.com/lite/", self._ddg_parse_lite),
        ]
        results: list[str] = []
        async with httpx.AsyncClient(follow_redirects=True, timeout=20) as client:
            for endpoint, parser in attempts:
                try:
                    resp = await client.get(endpoint, params={"q": query},
                                            headers=self._SEARCH_UA)
                    resp.raise_for_status()
                    results = parser(BeautifulSoup(resp.text, "html.parser"),
                                     max_results)
                except Exception:  # noqa: BLE001 — try next strategy
                    await asyncio.sleep(1.0)
                    continue
                if results:
                    break
        if not results:
            return (f"No results for “{query}”. The search engine may be "
                    f"rate-limiting — retry in a minute, or try different "
                    f"keywords.")
        return f"Web results for “{query}”:\n\n" + "\n\n".join(results)

    # ======================================================================
    #  Handlers — Desktop
    # ======================================================================
    async def t_open_url(self, url: str) -> str:
        url = (url or "").strip()
        if not url:
            return "❌ No URL."
        if not url.startswith(("http://", "https://")):
            url = "https://" + url
        import webbrowser
        ok = webbrowser.open(url)
        return f"🌐 Opened {url}" if ok else f"❌ Could not open browser for {url}"

    async def t_open_app(self, name: str) -> str:
        name = (name or "").strip()
        if not name:
            return "❌ No app name."
        system = platform.system()
        try:
            if system == "Windows":
                subprocess.Popen(f'start "" "{name}"', shell=True)
            elif system == "Darwin":
                subprocess.Popen(["open", "-a", name])
            else:
                subprocess.Popen([name.lower().replace(" ", "-")])
            return f"🚀 Opening {name}…"
        except Exception as e:
            return f"❌ Couldn't open {name}: {e}"

    async def t_play_music(self, query: str) -> str:
        query = (query or "").strip()
        if not query:
            return "❌ No song/artist given."
        import webbrowser
        from .config import get_config
        service = get_config().music_service
        if service == "youtube":
            webbrowser.open(f"https://www.youtube.com/results?search_query={quote(query)}")
            return f"🎵 Searching YouTube for **{query}**…"
        opened = webbrowser.open(f"spotify:search:{quote(query)}")
        if not opened:
            webbrowser.open(f"https://open.spotify.com/search/{quote(query)}")
        return f"🎵 Opening Spotify for **{query}**…"

    @staticmethod
    def _clipboard_cmd(read: bool) -> list[str] | None:
        system = platform.system()
        if system == "Darwin":
            return ["pbpaste"] if read else ["pbcopy"]
        if system == "Windows":
            return (["powershell", "-c", "Get-Clipboard"] if read else
                    ["powershell", "-c", "$input | Set-Clipboard"])
        for cmd in ("wl-paste", "xclip -o -selection clipboard",
                    "xsel -bo") if read else \
                   ("wl-copy", "xclip -selection clipboard", "xsel -bi"):
            if shutil.which(cmd.split()[0]):
                return cmd.split()
        return None

    async def t_clipboard_read(self) -> str:
        cmd = self._clipboard_cmd(read=True)
        if not cmd:
            return "❌ No clipboard tool found. Install xclip (X11) or wl-clipboard (Wayland)."
        proc = await asyncio.create_subprocess_exec(
            *cmd, stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.DEVNULL,
            stdin=asyncio.subprocess.DEVNULL)
        out, _ = await asyncio.wait_for(proc.communicate(), 10)
        text = out.decode(errors="replace")
        return f"📋 Clipboard:\n{_cap(text, 3000)}" if text else "📋 Clipboard is empty."

    async def t_clipboard_write(self, text: str) -> str:
        cmd = self._clipboard_cmd(read=False)
        if not cmd:
            return "❌ No clipboard tool found. Install xclip or wl-clipboard."
        proc = await asyncio.create_subprocess_exec(
            *cmd, stdin=asyncio.subprocess.PIPE,
            stdout=asyncio.subprocess.DEVNULL, stderr=asyncio.subprocess.DEVNULL)
        proc.communicate((text or "").encode())
        preview = (text[:60] + "…") if len(text) > 60 else text
        return f"📋 Copied: “{preview}”"

    async def t_notification(self, title: str, body: str = "") -> str:
        from .scheduler import send_desktop_notification
        send_desktop_notification(title or "Term-AI", body or "")
        return f"🔔 Notification shown: {title}"

    # ======================================================================
    #  Handlers — Info
    # ======================================================================
    async def t_sysinfo(self) -> str:
        system = platform.system()
        mem_line = "?"
        try:
            if system == "Linux":
                info = {}
                for line in Path("/proc/meminfo").read_text().splitlines():
                    k, _, v = line.partition(":")
                    info[k.strip()] = int(v.strip().split()[0])  # kB
                total, avail = info.get("MemTotal", 0), info.get("MemAvailable", 0)
                used = total - avail
                mem_line = (f"{used // 1024}/{total // 1024} MB used "
                            f"({100 * used // max(total, 1)}%)")
            elif system == "Darwin":
                out = subprocess.run(["sysctl", "-n", "hw.memsize"],
                                     capture_output=True, text=True).stdout
                mem_line = f"{int(out) // 2**30} GB RAM"
            elif system == "Windows":
                import ctypes
                class Mem(ctypes.Structure):
                    _fields_ = [("dwLength", ctypes.c_ulong),
                                ("dwMemoryLoad", ctypes.c_ulong),
                                ("ullTotalPhys", ctypes.c_ulonglong),
                                ("ullAvailPhys", ctypes.c_ulonglong),
                                ("ullTotalPageFile", ctypes.c_ulonglong),
                                ("ullAvailPageFile", ctypes.c_ulonglong),
                                ("ullTotalVirtual", ctypes.c_ulonglong),
                                ("ullAvailVirtual", ctypes.c_ulonglong),
                                ("ullAvailExtendedVirtual", ctypes.c_ulonglong)]
                m = Mem(); m.dwLength = ctypes.sizeof(Mem)
                ctypes.windll.kernel32.GlobalMemoryStatusEx.__ctypes_from_outparam__  # noqa
                ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(m))
                mem_line = (f"{(m.ullTotalPhys - m.ullAvailPhys) // 2**20}/"
                            f"{m.ullTotalPhys // 2**20} MB used "
                            f"({m.dwMemoryLoad}%)")
        except Exception:
            pass
        disk = shutil.disk_usage(Path.home())
        return (
            f"OS: {system} {platform.release()} ({platform.machine()})\n"
            f"Host: {platform.node()}\n"
            f"Python: {platform.python_version()} at {sys.executable}\n"
            f"CPUs: {os.cpu_count()}\n"
            f"Memory: {mem_line}\n"
            f"Disk (home): {disk.used // 2**30}/{disk.total // 2**30} GB used\n"
            f"cwd: {Path.cwd()}\n"
            f"Now: {datetime.now().astimezone().strftime('%c %Z')}"
        )

    async def t_list_processes(self, limit: int = 15) -> str:
        limit = max(3, min(int(limit or 15), 40))
        system = platform.system()
        try:
            if system == "Windows":
                cmd = ("tasklist /fo csv /nh | sort /r /+55".replace(
                    " | sort /r /+55", ""))
                proc = await asyncio.create_subprocess_shell(
                    "tasklist /fo csv /nh",
                    stdout=asyncio.subprocess.PIPE,
                    stderr=asyncio.subprocess.PIPE)
                out, _ = await asyncio.wait_for(proc.communicate(), 20)
                rows = []
                for line in out.decode(errors="replace").splitlines()[::1]:
                    parts_ = [c.strip('"') for c in line.split('","')]
                    if len(parts_) >= 5:
                        rows.append(f"{parts_[0]:32s} pid={parts_[1]:>8s} "
                                    f"mem={parts_[4]}")
                return "\n".join(rows[:limit]) or "(no processes)"
            else:
                args = ["ps", "aux"] if system != "Darwin" else ["ps", "aux"]
                proc = await asyncio.create_subprocess_exec(
                    *args, stdout=asyncio.subprocess.PIPE,
                    stderr=asyncio.subprocess.PIPE)
                out, _ = await asyncio.wait_for(proc.communicate(), 20)
                lines = out.decode(errors="replace").splitlines()
                header, body = lines[0], lines[1:]
                body.sort(key=lambda l: l.split()[2] if len(l.split()) > 2 else "0",
                          reverse=True)
                return _cap(header + "\n" + "\n".join(body[:limit]), 4000)
        except Exception as e:
            return f"❌ Could not list processes: {e}"

    async def t_screenshot(self) -> str:
        from .screen import capture_screenshot
        path = capture_screenshot()
        return (f"📸 Screenshot saved: {path}\n"
                f"(The user can now ask a vision model about it via /screen.)")

    async def t_datetime(self) -> str:
        now = datetime.now().astimezone()
        utc = datetime.now(timezone.utc)
        return (
            f"Local: {now.strftime('%A, %d %B %Y, %I:%M:%S %p')} "
            f"({now.tzname()}, UTC{now.strftime('%z')})\n"
            f"UTC:   {utc.strftime('%Y-%m-%d %H:%M:%S')}\n"
            f"ISO:   {now.isoformat(timespec='seconds')}\n"
            f"Week:  ISO week {now.isocalendar()[1]}, day {now.isocalendar()[2]}\n"
            f"Unix:  {int(now.timestamp())}"
        )

    # ---- safe math --------------------------------------------------------
    _MATH_FUNCS = {
        "sqrt": math.sqrt, "sin": math.sin, "cos": math.cos, "tan": math.tan,
        "asin": math.asin, "acos": math.acos, "atan": math.atan,
        "log": math.log, "log2": math.log2, "log10": math.log10,
        "exp": math.exp, "floor": math.floor, "ceil": math.ceil,
        "factorial": math.factorial, "hypot": math.hypot, "gcd": math.gcd,
        "radians": math.radians, "degrees": math.degrees,
    }
    _MATH_CONSTS = {"pi": math.pi, "e": math.e, "tau": math.tau, "inf": math.inf}

    async def t_calculate(self, expression: str) -> str:
        expr = (expression or "").strip().strip('"')
        if not expr:
            return "❌ Empty expression."

        def _eval(node):
            if isinstance(node, ast.Expression):
                return _eval(node.body)
            if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
                return node.value
            if isinstance(node, (ast.BinOp,)):
                l, r = _eval(node.left), _eval(node.right)
                op = type(node.op)
                return {
                    ast.Add: lambda: l + r, ast.Sub: lambda: l - r,
                    ast.Mult: lambda: l * r, ast.Div: lambda: l / r,
                    ast.FloorDiv: lambda: l // r, ast.Mod: lambda: l % r,
                    ast.Pow: lambda: l ** r if abs(r) < 1000 else math.nan,
                }[op]()
            if isinstance(node, ast.UnaryOp):
                v = _eval(node.operand)
                return -v if isinstance(node.op, ast.USub) else \
                    (+v if isinstance(node.op, ast.UAdd) else v)
            if isinstance(node, ast.Name):
                if node.id in self._MATH_CONSTS:
                    return self._MATH_CONSTS[node.id]
                raise ValueError(f"unknown name: {node.id}")
            if isinstance(node, ast.Call) and isinstance(node.func, ast.Name):
                fname = node.func.id
                if fname not in self._MATH_FUNCS:
                    raise ValueError(f"unknown function: {fname}")
                return self._MATH_FUNCS[fname](*[_eval(a) for a in node.args])
            raise ValueError(f"unsupported: {type(node).__name__}")

        try:
            tree = ast.parse(expr, mode="eval")
            value = _eval(tree)
            if isinstance(value, float) and value.is_integer():
                value = int(value)
            fmt = f"{value:,}" if isinstance(value, int) else f"{value:,.6g}"
            return f"{expr} = **{fmt}**"
        except Exception as e:
            return f"❌ Could not evaluate: {e}"

    # ======================================================================
    #  Handlers — Assistant data
    # ======================================================================
    async def t_memory_save(self, content: str, category: str = "fact",
                            importance: float = 0.7) -> str:
        content = (content or "").strip()
        if not content:
            return "❌ Empty memory."
        mid = self.db.add_memory(content, category or "fact",
                                 max(0.0, min(float(importance or 0.7), 1.0)))
        return f"🧠 Memory #{mid} saved: “{content}”"

    async def t_reminder_set(self, message: str, when: str) -> str:
        from .scheduler import parse_when
        message = (message or "").strip()
        when = (when or "").strip()
        if not message or not when:
            return ("❌ Need both message and when. Example: "
                    "reminder_set(message='stretch', when='in 20 minutes')")
        dt = parse_when(when)
        if dt is None:
            return (f"❌ Couldn't understand time “{when}”. Try formats like "
                    f"'in 15 minutes', '18:45', 'tomorrow 9am', 'friday 5pm'.")
        rid = self.db.add_reminder(message, dt)
        return (f"⏰ Reminder #{rid} set for "
                f"**{dt.strftime('%a %d %b %Y, %I:%M %p %Z')}** → “{message}”")

    async def t_note_save(self, title: str, content: str = "",
                          tags: str = "") -> str:
        title = (title or "").strip() or "Untitled note"
        nid = self.db.add_note(title, content or "", tags or "")
        return f"📝 Note #{nid} saved: “{title}”"

    async def t_note_search(self, query: str = "") -> str:
        notes = self.db.list_notes(query=query or None)
        if not notes:
            return "No notes found."
        lines = [f"📝 {n['id']}: **{n['title']}**" +
                 (f"\n   {n['content'][:140]}" if n["content"] else "")
                 for n in notes[:20]]
        return "\n".join(lines)

    async def t_todo_add(self, description: str, priority: int = 2) -> str:
        description = (description or "").strip()
        if not description:
            return "❌ Empty task."
        tid = self.db.add_todo(description, max(1, min(int(priority or 2), 3)))
        return f"✅ To-do #{tid} added: “{description}”"

    async def t_todo_list(self) -> str:
        todos = self.db.list_todos()
        if not todos:
            return "🎉 No open to-dos."
        marks = {1: "🔴", 2: "🟡", 3: "🟢"}
        return "\n".join(
            f"{marks.get(t['priority'], '⚪')} #{t['id']} {t['description']}"
            for t in todos)

    async def t_todo_done(self, todo_id: int) -> str:
        ok = self.db.complete_todo(int(todo_id))
        return (f"✅ To-do #{todo_id} completed." if ok
                else f"❌ No open to-do with id {todo_id}.")


def _sim(a: str, b: str) -> float:
    from difflib import SequenceMatcher
    return SequenceMatcher(None, a.lower(), b.lower()).ratio()
