"""
Term-AI screen capture — lets the assistant SEE your screen.

`/screen what do you see?` (or F10, or `ai-agent look "..."`) grabs a
screenshot and sends it to a vision-capable model with your question.
"""
from __future__ import annotations

import shutil
import subprocess
from datetime import datetime
from pathlib import Path


def _app_dir() -> Path:
    from .config import app_dir
    return app_dir()


def capture_screenshot(dest_dir: str | None = None) -> str:
    """Capture the full screen to a PNG and return the path.

    Tries every native tool per-OS; never opens an interactive UI.
    Raises RuntimeError with human guidance if nothing works.
    """
    dest_root = Path(dest_dir) if dest_dir else _app_dir() / "exports"
    dest_root.mkdir(parents=True, exist_ok=True)
    dest = dest_root / f"screen-{datetime.now():%Y%m%d-%H%M%S}.png"

    import platform
    system = platform.system()

    if system == "Darwin":
        # -x = no sound
        if shutil.which("screencapture"):
            subprocess.run(["screencapture", "-x", str(dest)], check=True,
                           timeout=20)
            return str(dest)

    if system == "Windows":
        try:
            from PIL import ImageGrab          # Pillow (optional extra)
            img = ImageGrab.grab()
            img.save(dest)
            return str(dest)
        except ImportError:
            raise RuntimeError(
                "Install Pillow for screen capture: "
                "pip install \"multi-model-term-ai[tray]\"")

    # Linux / BSD — try the usual suspects in order
    candidates = [
        (["gnome-screenshot", "-f"], "gnome-screenshot"),
        (["spectacle", "-b", "-n", "-o"], "spectacle"),   # KDE
        (["grim"], "grim"),                                # Wayland/sway
        (["scrot"], "scrot"),
        (["maim"], "maim"),
    ]
    for base, binary in candidates:
        if shutil.which(binary):
            cmd = base + [str(dest)]
            try:
                subprocess.run(cmd, check=True, timeout=20,
                               stdout=subprocess.DEVNULL,
                               stderr=subprocess.DEVNULL)
                if dest.exists() and dest.stat().st_size > 0:
                    return str(dest)
            except (subprocess.SubprocessError, OSError):
                continue

    # Last resort on X11: ImageGrab with XDG portal fallbacks
    try:
        from PIL import ImageGrab
        img = ImageGrab.grab()
        img.save(dest)
        return str(dest)
    except Exception:  # noqa: BLE001
        pass

    raise RuntimeError(
        "No screen-capture tool found. Install one:\n"
        "  GNOME:  sudo apt install gnome-screenshot\n"
        "  KDE:    sudo apt install spectacle\n"
        "  X11:    sudo apt install scrot\n"
        "  Wayland: sudo apt install grim")


if __name__ == "__main__":
    print(capture_screenshot())
