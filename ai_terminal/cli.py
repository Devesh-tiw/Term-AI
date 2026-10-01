"""
Term-AI headless commands — use the assistant WITHOUT opening the TUI.

    ai-agent ask "how do I invert a dict in python?"
    ai-agent look                      → describe my screen
    ai-agent look "what error is on my screen?"

Powers the taskbar tray's Quick Ask / Screen Look, and is handy in scripts.
The answer is printed AND copied to your clipboard (best-effort).
"""
from __future__ import annotations

import asyncio
import os
import sys


def _copy_clipboard(text: str) -> None:
    try:
        import platform
        import subprocess
        system = platform.system()
        if system == "Darwin":
            subprocess.run(["pbcopy"], input=text.encode(), timeout=5,
                           check=False)
        elif system == "Windows":
            subprocess.run(["clip"], input=text.encode(), timeout=5,
                           check=False)
        else:
            for cmd in (["wl-copy"], ["xclip", "-selection", "clipboard"],
                        ["xsel", "-bi"]):
                try:
                    subprocess.run(cmd, input=text.encode(), timeout=5,
                                   check=True)
                    return
                except Exception:  # noqa: BLE001
                    continue
    except Exception:  # noqa: BLE001
        pass


def _setup():
    """Bootstrap services exactly like the TUI does (env, db, client)."""
    from pathlib import Path
    from dotenv import load_dotenv
    from .config import app_dir
    load_dotenv(app_dir() / ".env", override=True)
    from . import __main__ as m           # runs resolve_api_keys()
    from .config import get_config
    from .db import Database
    cfg = get_config()
    db = Database()
    pinfo = m.provider_info(cfg.provider)
    key = m._sanitize_key(os.environ.get(pinfo["key_env"], ""))
    if not key:
        print("❌ No API key. Run `ai-agent` once and paste a key, or put "
              f"{pinfo['key_env']} in {app_dir() / '.env'}")
        raise SystemExit(1)
    client = m.OpenRouterClient(key, base_url=m._provider_base(cfg.provider))
    return m, cfg, db, client


def _model_lists(m, cfg):
    """(models, vision_ids) for the active provider."""
    if cfg.provider == "openrouter":
        try:
            import httpx
            from .open_router import _parse_catalog
            r = httpx.get("https://openrouter.ai/api/v1/models", timeout=15)
            catalog = _parse_catalog(r.json())
            return ([(c["id"], c["id"]) for c in catalog],
                    {c["id"] for c in catalog if c.get("vision")})
        except Exception:  # noqa: BLE001
            return [("openrouter/free", "openrouter/free")], set()
    from .providers import info
    pinfo = info(cfg.provider)
    return ([(mid, mid) for _l, mid, _v in pinfo["models"]],
            {mid for _l, mid, v in pinfo["models"] if v})


def _ask_headless(question: str) -> str:
    m, cfg, db, client = _setup()
    from .memory import MemoryManager
    from .persona import build_system_prompt
    memory = MemoryManager(db, cfg, client)
    system = build_system_prompt(cfg, memory.recall_block(question))
    models, _vision = _model_lists(m, cfg)
    primary = models[0][1]

    async def run():
        from .llm import chat_with_failover
        reply, _used = await chat_with_failover(
            client,
            [{"role": "system", "content": system},
             {"role": "user", "content": question}],
            primary, [mid for _x, mid in models[1:4]],
            temperature=float(cfg.temperature), timeout=90)
        return reply

    return asyncio.run(run())


def _look_headless(question: str) -> str:
    from .screen import capture_screenshot
    m, cfg, db, client = _setup()
    path = capture_screenshot()
    print(f"📸 Screenshot: {path}")
    from .llm import image_part, text_part, chat_with_failover
    from .persona import build_system_prompt
    from .memory import MemoryManager
    memory = MemoryManager(db, cfg, client)
    system = build_system_prompt(cfg, memory.recall_block(question))
    models, vision_ids = _model_lists(m, cfg)
    vision_model = next((mid for _x, mid in models if mid in vision_ids),
                        models[0][1])

    async def run():
        reply, _used = await chat_with_failover(
            client,
            [{"role": "system", "content": system},
             {"role": "user", "content": [
                 text_part(question or "Describe what you see on my screen "
                                     "and point out anything important."),
                 image_part(path)]}],
            vision_model, [mid for _x, mid in models[1:4]],
            temperature=float(cfg.temperature), timeout=120)
        return reply

    return asyncio.run(run())


USAGE = """Term-AI — your terminal assistant

  ai-agent                        open the full assistant (TUI)
  ai-agent ask "QUESTION"         quick ask, answer printed + copied
  ai-agent look ["QUESTION"]      I look at your screen and answer
  ai-agent tray                   taskbar assistant icon (needs [tray] extra)
"""


def run_cli(argv: list[str]) -> int:
    if not argv:
        print(USAGE)
        return 0
    cmd = argv[0].lower()
    if cmd in ("ask", "-a"):
        question = " ".join(argv[1:]).strip()
        if not question:
            print("Usage: ai-agent ask \"your question\"")
            return 1
        answer = _ask_headless(question).strip()
        print(answer)
        _copy_clipboard(answer)
        print("\n📋 (copied to clipboard)")
        return 0
    if cmd in ("look", "screen", "-l"):
        question = " ".join(argv[1:]).strip()
        answer = _look_headless(question).strip()
        print(answer)
        _copy_clipboard(answer)
        print("\n📋 (copied to clipboard)")
        return 0
    if cmd in ("tray",):
        from .tray import main as tray_main
        return tray_main()
    if cmd in ("help", "-h", "--help"):
        print(USAGE)
        return 0
    print(f"Unknown command: {argv[0]}\n")
    print(USAGE)
    return 1


if __name__ == "__main__":
    raise SystemExit(run_cli(sys.argv[1:]))
