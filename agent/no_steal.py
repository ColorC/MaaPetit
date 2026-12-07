"""Strict non-intrusive background control policy for MaaPetit (gamedex fork).

By default, MaaPetit runs in strict no-steal mode:
- Never calls SetForegroundWindow / BringWindowToTop / ShowWindow / AttachThreadInput.
- Never moves the OS cursor (SetCursorPos), clips the cursor (ClipCursor), or arms WH_MOUSE_LL.
- Never injects global SendInput / mouse_event / keybd_event when the game is unfocused.
- Uses pure window-scoped messages (WM_ACTIVATE / WM_SETFOCUS / WM_MOUSEMOVE / WM_LBUTTON* / WM_KEY*).

Set ``MAAPETIT_ALLOW_FOCUS_STEAL=1`` only when explicitly opting back into foreground/borrowed-cursor mode.
Set ``MAAPETIT_FAIL_ON_FOREGROUND_REQUIRED=1`` (default in headless automation) to fail fast with
``ForegroundRequiredError`` instead of blocking indefinitely when a foreground-only task is invoked.
"""
from __future__ import annotations

import os

from navigation.models import NavigationError

_TRUTHY = frozenset({"1", "true", "yes", "on"})


class ForegroundRequiredError(NavigationError):
    """Raised when a task requires OS foreground focus under strict no-steal fail-fast policy."""


def _env_flag(name: str, *, default: bool = False) -> bool:
    raw = os.environ.get(name)
    if raw is None:
        return default
    return raw.strip().lower() in _TRUTHY


def is_strict_no_steal() -> bool:
    """Return True unless the caller explicitly opted into focus/cursor stealing."""
    return not _env_flag("MAAPETIT_ALLOW_FOCUS_STEAL", default=False)


def fail_on_foreground_required() -> bool:
    """Return True when foreground-only waits should abort cleanly instead of blocking."""
    return _env_flag("MAAPETIT_FAIL_ON_FOREGROUND_REQUIRED", default=False)
