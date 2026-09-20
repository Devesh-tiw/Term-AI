"""
Term-AI reminder scheduler.

Polls SQLite for due reminders, fires them into the TUI (transcript +
desktop notification + optional voice announcement), and supports repeat
intervals. Also provides the natural-language time parser used by both the
/remind slash command and the reminder_set agent tool.
"""
from __future__ import annotations

import asyncio
import logging
import platform
import re
import subprocess
from datetime import datetime, timedelta, timezone
from typing import TYPE_CHECKING, Awaitable, Callable

if TYPE_CHECKING:  # pragma: no cover
    from .db import Database

logger = logging.getLogger(__name__)

WEEKDAYS = {
    "monday": 0, "tuesday": 1, "wednesday": 2, "thursday": 3,
    "friday": 4, "saturday": 5, "sunday": 6,
    "mon": 0, "tue": 1, "tues": 1, "wed": 2, "thu": 3, "thur": 3,
    "thurs": 3, "fri": 4, "sat": 5, "sun": 6,
}


def parse_when(text: str, now: datetime | None = None) -> datetime | None:
    """
    Understands:
      in 10s / 15 m / 2 h / 1h30m / 90 minutes / 1 day
      18:45  |  6:45pm  |  6pm
      tomorrow 9am  |  tomorrow 14:30
      friday 5pm  |  next monday 8:00
      2026-01-05 14:00  |  05-01-2026 18:00 (ISO or d-m-y)
    Returns a localised datetime or None.
    """
    now = now or datetime.now().astimezone()
    text = text.strip().lower()

    m = re.match(
        r"^(\d{4})-(\d{1,2})-(\d{1,2})(?:[ T]+(\d{1,2}):(\d{2}))?$", text)
    if m:
        y, mo, d = int(m[1]), int(m[2]), int(m[3])
        hh, mm = int(m[4] or 9), int(m[5] or 0)
        return _combine(now, y, mo, d, hh, mm)

    dm = re.match(r"^(\d{1,2})-(\d{1,2})-(\d{4})(?:[ T]+(\d{1,2}):(\d{2}))?$",
                  text)
    if dm:
        d, mo, y = int(dm[1]), int(dm[2]), int(dm[3])
        hh, mm = int(dm[4] or 9), int(dm[5] or 0)
        return _combine(now, y, mo, d, hh, mm)

    rel = re.match(
        r"^(?:in\s+)?((?:\d+\s*(?:h|hr|hrs|hour|hours|m|min|mins|minute|minutes"
        r"|s|sec|secs|second|seconds|d|day|days)\s*)+)$", text)
    if rel:
        seconds = 0
        for amount, unit in re.findall(
                r"(\d+)\s*(h|hr|hrs|hour|hours|m|min|mins|minute|minutes|s|sec"
                r"|secs|second|seconds|d|day|days)", rel[1]):
            n = int(amount)
            u = unit[0]
            seconds += {"h": 3600, "m": 60, "s": 1, "d": 86400}[u] * n
        if seconds > 0:
            return now + timedelta(seconds=seconds)

    m_clock = re.search(r"\b(\d{1,2}):(\d{2})\b", text)
    m_ampm = re.search(r"\b(\d{1,2})(?::(\d{2}))?\s*(am|pm)\b", text)

    base = now.replace(second=0, microsecond=0)
    weekday = _weekday_in(text)
    if "tomorrow" in text:
        base = base + timedelta(days=1)
    elif weekday is not None:
        days_ahead = (weekday - base.weekday()) % 7
        if days_ahead == 0:
            days_ahead = 7          # "friday" on a friday → next friday
        base = base + timedelta(days=days_ahead)

    def _past_fix(candidate: datetime) -> datetime:
        """If the computed time already passed, roll forward sensibly."""
        if candidate > now:
            return candidate
        if "tomorrow" in text:
            return candidate + timedelta(days=1)
        if weekday is not None:
            return candidate + timedelta(days=7)
        return candidate + timedelta(days=1)

    if m_ampm:
        hh = int(m_ampm[1]) % 12
        if m_ampm[3] == "pm":
            hh += 12
        mm = int(m_ampm[2] or 0)
        return _past_fix(base.replace(hour=hh % 24, minute=mm))
    if m_clock:
        hh, mm = int(m_clock[1]), int(m_clock[2])
        if 0 <= hh <= 23 and 0 <= mm <= 59:
            return _past_fix(base.replace(hour=hh, minute=mm))
    return None


def _weekday_in(text: str) -> int | None:
    if "tomorrow" in text or "today" in text:
        return None
    for name, idx in WEEKDAYS.items():
        if re.search(rf"\b{name}\b", text):
            return idx
    return None


def _combine(now: datetime, y: int, mo: int, d: int, hh: int, mm: int
             ) -> datetime | None:
    try:
        return now.replace(year=y, month=mo, day=d, hour=hh, minute=mm,
                           second=0, microsecond=0)
    except ValueError:
        return None


def send_desktop_notification(title: str, body: str) -> bool:
    """Best-effort native notification. Never raises."""
    system = platform.system()
    try:
        if system == "Linux":
            if re.search(r"wayland", _env("XDG_SESSION_TYPE", ""), re.I) and \
                    _which("notify-send") is None:
                pass
            if _which("notify-send"):
                subprocess.Popen(
                    ["notify-send", "-a", "Term-AI", title, body or " "],
                    stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
                return True
        elif system == "Darwin":
            script = (f'display notification "{_esc(body)}" with title '
                      f'"{_esc(title)}" sound name "Glass"')
            subprocess.Popen(["osascript", "-e", script],
                             stdout=subprocess.DEVNULL,
                             stderr=subprocess.DEVNULL)
            return True
        elif system == "Windows":
            ps = (
                "[Windows.UI.Notifications.ToastNotificationManager, Windows.UI"
                ", ContentType = WindowsRuntime] | Out-Null; "
                "$t = [Windows.UI.Notifications.ToastNotificationManager]::"
                "GetTemplateContent([Windows.UI.Notifications.ToastTemplateType]::"
                "ToastText02); "
                "$t.GetElementsByTagName('text').Item(0).AppendChild("
                "$t.CreateTextNode('" + _esc(title) + "')) | Out-Null; "
                "$t.GetElementsByTagName('text').Item(1).AppendChild("
                "$t.CreateTextNode('" + _esc(body) + "')) | Out-Null; "
                "[Windows.UI.Notifications.ToastNotificationManager]::"
                "CreateToastNotifier('Term-AI').Show("
                "[Windows.UI.Notifications.ToastNotification]::new($t))"
            )
            subprocess.Popen(["powershell", "-c", ps],
                             stdout=subprocess.DEVNULL,
                             stderr=subprocess.DEVNULL)
            return True
    except Exception as e:  # noqa: BLE001
        logger.debug("notification failed: %s", e)
    return False


def _esc(text: str) -> str:
    return (text or "").replace('"', "'").replace("`", "'")[:180]


def _which(cmd: str) -> str | None:
    import shutil
    return shutil.which(cmd)


def _env(key: str, default: str) -> str:
    import os
    return os.environ.get(key, default)


class ReminderScheduler:
    """Background poller that fires due reminders via an async callback."""

    def __init__(self, db: "Database",
                 on_fire: Callable[[dict], Awaitable[None]],
                 poll_seconds: float = 15):
        self.db = db
        self.on_fire = on_fire
        self.poll_seconds = max(5, poll_seconds)
        self._task: asyncio.Task | None = None
        self._running = False

    def start(self) -> None:
        """Spawn the poller as a background task (call from a running loop)."""
        if self._running:
            return
        self._running = True
        self._task = asyncio.get_event_loop().create_task(self._loop())

    async def stop(self) -> None:
        self._running = False
        if self._task:
            self._task.cancel()
            try:
                await self._task
            except (asyncio.CancelledError, Exception):
                pass
            self._task = None

    async def _loop(self) -> None:
        while self._running:
            try:
                for reminder in self.db.due_reminders():
                    try:
                        await self.on_fire(reminder)
                    except Exception as e:  # noqa: BLE001
                        logger.warning("reminder fire failed: %s", e)
                    repeat_in = reminder.get("repeat_in")
                    if repeat_in:
                        self.db.complete_reminder(
                            reminder["id"],
                            repeat_next=datetime.now(timezone.utc)
                            + timedelta(minutes=float(repeat_in)),
                        )
                    else:
                        self.db.complete_reminder(reminder["id"])
            except Exception as e:  # noqa: BLE001
                logger.warning("scheduler tick failed: %s", e)
            await asyncio.sleep(self.poll_seconds)
