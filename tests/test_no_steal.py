"""Regression tests for strict no-steal (zero focus / zero cursor steal) mode."""
from __future__ import annotations

import json
import os
from types import SimpleNamespace
import unittest
from unittest.mock import MagicMock, patch

try:
    from tests._support import ROOT, ensure_paths
except ImportError:
    from _support import ROOT, ensure_paths

ensure_paths()

import headless  # noqa: E402
import mouse_guard  # noqa: E402
import no_steal  # noqa: E402
import start_game  # noqa: E402
from navigation.controller import ForegroundInput  # noqa: E402
from task_control import ForegroundSession  # noqa: E402


class _FakeJob:
    def __init__(self, succeeded: bool = True):
        self.succeeded = succeeded

    def wait(self):
        return self


class TestNoStealDefaults(unittest.TestCase):
    def test_interface_and_runtime_defaults_avoid_seize_and_auto_update(self) -> None:
        iface = json.loads((ROOT / "interface.json").read_text(encoding="utf-8"))
        win32 = iface["controller"][0]["win32"]
        self.assertEqual(win32["mouse"], "PostMessage")
        self.assertEqual(win32["keyboard"], "PostMessage")
        self.assertNotIn("Seize", (win32["mouse"], win32["keyboard"]))
        self.assertNotIn("CursorPos", win32["mouse"])
        self.assertEqual(win32["screencap"], "FramePool")
        self.assertEqual(win32["screencap_fallbacks"][0], "PrintWindow")
        self.assertIs(iface["auto_update_ui"], False)
        self.assertIs(iface["auto_update_maafw"], False)
        self.assertNotIn("telemetry", iface)

        runtime_opt = json.loads((ROOT / "options" / "Runtime.json").read_text(encoding="utf-8"))
        self.assertEqual(runtime_opt["option"]["FocusLostBehavior"]["default_case"], "Background")

        pipe_opt = json.loads((ROOT / "resource" / "pipeline" / "runtime_options.json").read_text(encoding="utf-8"))
        self.assertEqual(pipe_opt["MaaPetit_FocusLost"]["custom_action_param"]["mode"], "background")

    def test_strict_no_steal_env_toggle(self) -> None:
        with patch.dict(os.environ, {}, clear=False):
            os.environ.pop("MAAPETIT_ALLOW_FOCUS_STEAL", None)
            self.assertTrue(no_steal.is_strict_no_steal())
        with patch.dict(os.environ, {"MAAPETIT_ALLOW_FOCUS_STEAL": "1"}, clear=False):
            self.assertFalse(no_steal.is_strict_no_steal())

    def test_guarded_borrowed_cursor_is_noop_in_strict_mode(self) -> None:
        with patch.dict(os.environ, {}, clear=False):
            os.environ.pop("MAAPETIT_ALLOW_FOCUS_STEAL", None)
            with patch.object(mouse_guard, "_apis", side_effect=AssertionError("must not touch Win32 cursor APIs")):
                with mouse_guard.guarded_borrowed_cursor(100, 200, enabled=True) as lease:
                    self.assertTrue(bool(lease))
                    self.assertFalse(lease.intercepted)


class TestNoStealControllerAndSession(unittest.TestCase):
    def _make_stub_adapter(self, *, foreground: bool = False) -> ForegroundInput:
        adapter = ForegroundInput.__new__(ForegroundInput)
        adapter.hwnd = 0x12345
        adapter.controller = MagicMock()
        adapter.controller.post_key_up.return_value = _FakeJob(True)
        adapter.controller.post_click_key.return_value = _FakeJob(True)
        adapter.stopped = lambda: False
        adapter.ready = lambda: True
        adapter.held = set()
        adapter.buttons = set()
        adapter._bg_left_held = False
        adapter._bg_left_lparam = 0
        adapter.capture_requires_foreground = False
        u32 = MagicMock()
        u32.IsWindow.return_value = 1
        u32.IsWindowVisible.return_value = 1
        u32.IsIconic.return_value = 0
        u32.GetForegroundWindow.return_value = adapter.hwnd if foreground else 0x99999
        u32.MapVirtualKeyW.return_value = 0x01
        u32.PostMessageW.return_value = 1
        u32.SendMessageTimeoutW.return_value = 1
        adapter.user32 = u32
        adapter.kernel32 = MagicMock()
        return adapter

    def test_activate_window_never_steals_focus(self) -> None:
        adapter = self._make_stub_adapter(foreground=False)
        with patch.dict(os.environ, {}, clear=False):
            os.environ.pop("MAAPETIT_ALLOW_FOCUS_STEAL", None)
            self.assertFalse(adapter._activate_window(adapter.hwnd))
            adapter.user32.SetForegroundWindow.assert_not_called()
            adapter.user32.BringWindowToTop.assert_not_called()
            adapter.user32.AttachThreadInput.assert_not_called()
            adapter.user32.keybd_event.assert_not_called()

    def test_pulse_key_brief_focus_falls_back_to_window_message(self) -> None:
        adapter = self._make_stub_adapter(foreground=False)
        with patch.dict(os.environ, {}, clear=False):
            os.environ.pop("MAAPETIT_ALLOW_FOCUS_STEAL", None)
            ok = adapter.pulse_key_brief_focus(27)
            self.assertTrue(ok)
            adapter.user32.SetForegroundWindow.assert_not_called()
            self.assertGreaterEqual(adapter.user32.PostMessageW.call_count, 2)

    def test_click_window_pos_never_calls_set_cursor_pos(self) -> None:
        adapter = self._make_stub_adapter(foreground=False)
        adapter._window_point_coords = MagicMock(return_value=(0x01000100, 400, 300, 256, 256))
        adapter._wake_background_window = MagicMock(return_value=True)
        with patch.dict(os.environ, {}, clear=False):
            os.environ.pop("MAAPETIT_ALLOW_FOCUS_STEAL", None)
            with patch.object(mouse_guard, "_apis", side_effect=AssertionError("must not touch cursor APIs")):
                ok = adapter.click_window_pos(640, 360, with_cursor_pos=True, seconds=0.01)
            self.assertTrue(ok)
            adapter.user32.SetCursorPos.assert_not_called()
            adapter._window_point_coords.assert_called_once_with(640, 360, ref_size=(1280, 720), check_work_area=False)

    def test_swipe_and_scroll_window_pos_never_call_set_cursor_pos(self) -> None:
        adapter = self._make_stub_adapter(foreground=False)
        adapter._window_point_coords = MagicMock(return_value=(0x01000100, 400, 300, 256, 256))
        adapter._wake_background_window = MagicMock(return_value=True)
        with patch.dict(os.environ, {}, clear=False):
            os.environ.pop("MAAPETIT_ALLOW_FOCUS_STEAL", None)
            with patch.object(mouse_guard, "_apis", side_effect=AssertionError("must not touch cursor APIs")):
                self.assertTrue(adapter.swipe_window_pos((200, 200), (400, 200), duration_ms=80))
                self.assertTrue(adapter.scroll_window_pos(300, 300, 0, -120, steps=1))
            adapter.user32.SetCursorPos.assert_not_called()

    def test_session_wait_never_refocuses_and_fails_fast_when_requested(self) -> None:
        ctx = SimpleNamespace(tasker=SimpleNamespace(stopping=False, controller=MagicMock()))
        session = ForegroundSession.__new__(ForegroundSession)
        session.context = ctx
        session._controller = ctx.tasker.controller
        session.adapter = None
        session.inputs = set()
        session.started = False
        session.paused_seconds = 0.0
        session.generation = 0
        session.waiting = False
        session._stop_poll_interval = 0.0
        session._stop_checked_at = None
        session._cached_stopping = False
        session._background_observation = False
        session._allow_background = False
        session._observed_foreground = None
        session._frame_failure = None

        adapter = self._make_stub_adapter(foreground=False)
        with patch.dict(
            os.environ,
            {"MAAPETIT_FAIL_ON_FOREGROUND_REQUIRED": "1"},
            clear=False,
        ):
            os.environ.pop("MAAPETIT_ALLOW_FOCUS_STEAL", None)
            with self.assertRaises(no_steal.ForegroundRequiredError):
                session.wait(adapter, require_foreground=True)
            adapter.controller.post_key_up.assert_not_called()

    def test_start_game_focus_window_never_steals_focus(self) -> None:
        fake_u32 = MagicMock()
        fake_u32.IsWindow.return_value = 1
        fake_u32.GetForegroundWindow.return_value = 0x99999
        fake_u32.IsIconic.return_value = 0
        with patch.dict(os.environ, {}, clear=False):
            os.environ.pop("MAAPETIT_ALLOW_FOCUS_STEAL", None)
            with patch("ctypes.WinDLL", return_value=fake_u32):
                self.assertFalse(start_game.focus_window(0x12345))
            fake_u32.SetForegroundWindow.assert_not_called()
            fake_u32.BringWindowToTop.assert_not_called()

    def test_headless_task_catalog_covers_background_claim_tasks(self) -> None:
        pipeline_nodes: set[str] = set()
        for p in (ROOT / "resource" / "pipeline").glob("*.json"):
            pipeline_nodes.update(json.loads(p.read_text(encoding="utf-8-sig")).keys())
        for name, (entry, _bg, _desc) in headless.TASKS.items():
            self.assertIn(entry, pipeline_nodes, f"headless task {name} entry {entry!r} not in resource/pipeline")
        for name in ("inspect_daily_ui", "claim_mail", "claim_events", "claim_footprints", "claim_encyclopedia", "redeem_codes"):
            self.assertIn(name, headless.TASKS)
            self.assertTrue(headless.TASKS[name][1], f"{name} should be marked background_safe")
        for fg_name in ("auto_navigate", "fishing_spot", "fishing_coastal"):
            self.assertFalse(headless.TASKS[fg_name][1], f"{fg_name} must not be marked background_safe")

    def test_force_mouse_up_and_key_up_avoid_global_injection_when_unfocused(self) -> None:
        adapter = self._make_stub_adapter(foreground=False)
        with patch.dict(os.environ, {}, clear=False):
            os.environ.pop("MAAPETIT_ALLOW_FOCUS_STEAL", None)
            adapter.force_mouse_up(0)
            adapter.force_key_up(27)
            adapter.user32.mouse_event.assert_not_called()
            adapter.user32.keybd_event.assert_not_called()
            adapter.user32.PostMessageW.assert_called()

    def test_require_game_frame_tolerates_1px_dpi_rounding_on_16x9(self) -> None:
        import numpy as np
        from game_view import DisplayProfile, require_game_frame

        frame = np.full((720, 1279, 3), 80, dtype=np.uint8)
        vp = require_game_frame(frame, DisplayProfile.WINDOWED)
        self.assertEqual(vp.frame_size, (1279, 720))
        norm = vp.normalize(frame)
        self.assertEqual(norm.shape, (720, 1280, 3))


if __name__ == "__main__":
    unittest.main()
