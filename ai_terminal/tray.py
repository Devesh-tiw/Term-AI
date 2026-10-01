"""
Term-AI taskbar tray — your always-on desktop assistant icon.

Lives in the system tray / menu bar. Menu:
  • Open Term-AI        → opens the full assistant in a terminal window
  • Quick Ask…          → type a question in a popup → answer as a
                          desktop notification + clipboard
  • Look at my screen…  → screenshot + vision answer, same delivery
  • Quit

Optional extra:  pip install "multi-model-term-ai[tray]"
Launch:          term-ai-tray   (or: ai-agent tray)
"""
from __future__ import annotations

import shutil
import subprocess
import sys
import threading


def _open_in_terminal() -> None:
    """Launch the TUI in a new OS terminal window (best-effort)."""
    import platform
    system = platform.system()
    try:
        if system == "Windows":
            subprocess.Popen(["cmd", "/c", "start", "cmd", "/k", "ai-agent"],
                             shell=False)
            return
        if system == "Darwin":
            subprocess.Popen(["osascript", "-e",
                              'tell application "Terminal" to do script '
                              '"ai-agent"'])
            return
        # Linux: try terminals in order
        for term, fmt in (
            ("gnome-terminal", ["gnome-terminal", "--", "bash", "-c"]),
            ("konsole", ["konsole", "-e", "bash", "-c"]),
            ("xfce4-terminal", ["xfce4-terminal", "-x", "bash", "-c"]),
            ("x-terminal-emulator", ["x-terminal-emulator", "-e", "bash", "-c"]),
            ("alacritty", ["alacritty", "-e", "bash", "-c"]),
            ("kitty", ["kitty", "bash", "-c"]),
            ("xterm", ["xterm", "-e", "bash", "-c"]),
        ):
            if shutil.which(term):
                subprocess.Popen(fmt + ["ai-agent; exec bash"])
                return
        print("No terminal emulator found — run `ai-agent` manually.")
    except Exception as e:  # noqa: BLE001
        print(f"Could not open terminal: {e}")


def _notify(title: str, body: str) -> None:
    try:
        from .scheduler import send_desktop_notification
        send_desktop_notification(title, body)
    except Exception:  # noqa: BLE001
        pass


def _copy(text: str) -> None:
    try:
        from .cli import _copy_clipboard
        _copy_clipboard(text)
    except Exception:  # noqa: BLE001
        pass


def _quick_ask() -> None:
    """Popup input → headless ask → notification + clipboard."""

    def worker():
        try:
            import tkinter as tk
            from tkinter import simpledialog, messagebox
            root = tk.Tk()
            root.withdraw()
            root.attributes("-topmost", True)
            question = simpledialog.askstring(
                "Term-AI — Quick Ask", "What do you want to know?",
                parent=root)
            root.destroy()
            if not question or not question.strip():
                return
            _notify("Term-AI is thinking…", question[:120])
            from .cli import _ask_headless
            answer = _ask_headless(question.strip()).strip()
            _copy(answer)
            _notify(f"🤖 {question.strip()[:60]}", answer[:280] or "(empty)")
        except Exception as e:  # noqa: BLE001
            _notify("Term-AI error", str(e)[:280])

    threading.Thread(target=worker, daemon=True).start()


def _look_at_screen() -> None:
    """Popup input → screenshot + vision → notification + clipboard."""

    def worker():
        try:
            import tkinter as tk
            from tkinter import simpledialog
            root = tk.Tk()
            root.withdraw()
            root.attributes("-topmost", True)
            question = simpledialog.askstring(
                "Term-AI — Look at my screen",
                "What should I look for? (empty = describe the screen)",
                parent=root)
            root.destroy()
            _notify("Term-AI", "📸 Looking at your screen…")
            from .cli import _look_headless
            answer = _look_headless(
                (question or "").strip()).strip()
            _copy(answer)
            _notify("🤖 On your screen", answer[:280] or "(empty)")
        except Exception as e:  # noqa: BLE001
            _notify("Term-AI error", str(e)[:280])

    threading.Thread(target=worker, daemon=True).start()


def main() -> int:
    try:
        import pystray
        from PIL import Image, ImageDraw
    except ImportError:
        print("Tray needs two small extras:")
        print('  pip install "multi-model-term-ai[tray]"')
        print("Then run:  term-ai-tray")
        return 1

    # ---- draw a tiny robot icon (no asset files needed) ----------------
    img = Image.new("RGBA", (64, 64), (0, 0, 0, 0))
    d = ImageDraw.Draw(img)
    d.rounded_rectangle((10, 16, 54, 54), radius=12, fill=(94, 129, 244))
    d.rectangle((28, 6, 36, 16), fill=(94, 129, 244))
    d.ellipse((30, 2, 34, 6), fill=(255, 255, 255))
    d.ellipse((19, 27, 29, 37), fill=(255, 255, 255))
    d.ellipse((35, 27, 45, 37), fill=(255, 255, 255))
    d.ellipse((22, 30, 26, 34), fill=(20, 20, 30))
    d.ellipse((38, 30, 42, 34), fill=(20, 20, 30))
    d.rounded_rectangle((22, 42, 42, 47), radius=2, fill=(255, 255, 255))

    menu = pystray.Menu(
        pystray.MenuItem("Open Term-AI", lambda *_: _open_in_terminal(),
                         default=True),
        pystray.MenuItem("Quick Ask…", lambda *_: _quick_ask()),
        pystray.MenuItem("Look at my screen…", lambda *_: _look_at_screen()),
        pystray.Menu.SEPARATOR,
        pystray.MenuItem("Quit", lambda *_: icon.stop()),
    )
    icon = pystray.Icon("Term-AI", img, "Term-AI — your assistant", menu)

    print("Term-AI tray running — look for the 🤖 icon in your taskbar "
          "area. Ctrl+C to quit.")
    try:
        icon.run()
    except KeyboardInterrupt:
        pass
    return 0


if __name__ == "__main__":
    sys.exit(main())
