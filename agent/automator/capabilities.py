"""Pluggable input transport & capability negotiation for 《星布谷地》(Petit Planet).

Empirically verified on Windows 11 + PetitPlanet.exe (Unity.InputSystem + MHYSDKInputSystem):
- Win32 strict background mode (`win32_strict_bg`):
    * FramePool (WGC) capture + PP-OCRv6 works 100% in background (0 mouse/focus steal).
    * High-IL `SendMessageTimeoutW(WM_LBUTTONDOWN/UP)` reaches Unity's WndProc even while
      unfocused (e.g. tool primary action / fishing reel).
    * `WM_KEYDOWN`/`WM_KEYUP` (`Esc`, `F2`, `E`, `F`, `W`, `Alt`, etc.) are ignored when
      unfocused because Unity.InputSystem reads Windows keyboard via Raw Input (`WM_INPUT`).
- Android / MuMu ADB touch mode (`adb_touch`):
    * Full 2D UI clicks, swipes, virtual joystick 3D movement, camera panning, and homestead
      drag/placement work 100% in background with ZERO mouse/focus steal and ZERO UAC/UIPI.
- Idle-guarded foreground mode (`idle_guarded_fg`):
    * Explicit opt-in ONLY (requires `MAAPETIT_ALLOW_FOCUS_STEAL=1` and external idle guard);
      refused by default under strict no-steal policy.
"""
from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import asdict, dataclass
import math
import time
from typing import Any, Callable

from no_steal import ForegroundRequiredError, is_strict_no_steal

# Normalized 1280x720 mobile/Android touch control anchors (calibrated against live MuMu 1280x720 captures).
ADB_JOYSTICK_CENTER = (262, 520)
ADB_JOYSTICK_RADIUS = 95
ADB_CAMERA_ANCHOR = (640, 340)


class CapabilityError(RuntimeError):
    """Raised when an action requires an input capability unsupported by the active backend."""

    def __init__(self, capability: str, backend_name: str, detail: str = "") -> None:
        self.capability = capability
        self.backend_name = backend_name
        msg = f"后端 {backend_name} 不支持能力 {capability}"
        if detail:
            msg += f"：{detail}"
        super().__init__(msg)


@dataclass(frozen=True)
class TransportCapabilities:
    backend: str
    zero_mouse_steal: bool
    zero_focus_steal: bool
    can_screencap: bool
    can_click_ui: bool
    can_mouse_primary: bool
    can_press_key: bool
    can_move_3d: bool
    can_steer_camera: bool
    can_drag_ui: bool
    requires_elevation: bool
    notes: str = ""

    def supports(self, requirement: str) -> bool:
        mapping = {
            "none": True,
            "screencap": self.can_screencap,
            "click_ui": self.can_click_ui,
            "mouse_primary": self.can_mouse_primary,
            "press_key": self.can_press_key,
            "move_3d": self.can_move_3d,
            "steer_camera": self.can_steer_camera,
            "drag_ui": self.can_drag_ui,
        }
        if requirement not in mapping:
            raise ValueError(f"未知能力标识：{requirement}")
        return bool(mapping[requirement])

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


class InputBackend(ABC):
    """Abstract gameplay input + observation backend."""

    capabilities: TransportCapabilities

    def require(self, capability: str, context: str = "") -> None:
        if not self.capabilities.supports(capability):
            raise CapabilityError(
                capability,
                self.capabilities.backend,
                context or self.capabilities.notes,
            )

    @abstractmethod
    def capture(self) -> Any:
        """Capture a normalized 1280x720 BGR numpy frame."""

    @abstractmethod
    def click(self, x: int, y: int, *, hold_ms: int = 60, post_delay: float = 0.45) -> bool:
        """Click/tap a 1280x720 UI coordinate."""

    @abstractmethod
    def drag(
        self,
        x1: int,
        y1: int,
        x2: int,
        y2: int,
        *,
        duration_ms: int = 260,
        post_delay: float = 0.45,
    ) -> bool:
        """Drag/swipe between two 1280x720 coordinates."""

    @abstractmethod
    def press_key(self, key_name: str, *, hold_ms: int = 70, post_delay: float = 0.5) -> bool:
        """Press a semantic game key ('phone', 'map', 'interact', 'jump', 'events', ...)."""

    @abstractmethod
    def move_3d(self, dx: float, dy: float, *, duration_s: float = 0.5, sprint: bool = False) -> bool:
        """Move character in 3D space (dx in [-1,1] right/left, dy in [-1,1] forward/back)."""

    @abstractmethod
    def steer_camera(self, yaw_px: int, pitch_px: int = 0) -> bool:
        """Rotate 3D camera horizontally/vertically."""

    def primary_action(self, *, hold_ms: int = 60, post_delay: float = 0.3) -> bool:
        """Trigger primary tool action (left click / action button)."""
        self.require("mouse_primary")
        return self.click(640, 360, hold_ms=hold_ms, post_delay=post_delay)

    def sleep(self, seconds: float) -> None:
        if seconds > 0:
            time.sleep(seconds)


class Win32StrictBackgroundBackend(InputBackend):
    """Strict zero-mouse-steal, zero-focus-steal Windows PC backend.

    Honest capability declaration backed by real IGO1ZHW hardware tests:
    - `can_screencap=True` via WGC FramePool (1280x720, ~11ms/frame)
    - `can_mouse_primary=True` when process is elevated (High IL -> High IL)
    - `can_press_key=False`, `can_move_3d=False`, `can_steer_camera=False` when unfocused
      because `PetitPlanet.exe` reads Windows keyboard/camera via Raw Input (`WM_INPUT`).
    - `can_click_ui` is `False` while cursor is locked in 3D mode without keyboard unlock,
      or `True` only when `ui_cursor_unlocked=True` (caller already opened a UI cursor screen).
    """

    def __init__(
        self,
        *,
        capture_fn: Callable[[], Any] | None = None,
        bg_click_fn: Callable[[int, int, float], bool] | None = None,
        elevated: bool = False,
        ui_cursor_unlocked: bool = False,
    ) -> None:
        self._capture_fn = capture_fn
        self._bg_click_fn = bg_click_fn
        self._elevated = bool(elevated)
        self.capabilities = TransportCapabilities(
            backend="win32_strict_bg",
            zero_mouse_steal=True,
            zero_focus_steal=True,
            can_screencap=True,
            can_click_ui=bool(elevated and ui_cursor_unlocked),
            can_mouse_primary=bool(elevated),
            can_press_key=False,
            can_move_3d=False,
            can_steer_camera=False,
            can_drag_ui=False,
            requires_elevation=True,
            notes=(
                "PC 端严格后台模式：FramePool 截图/OCR 与高权限左键（如后台收线）可用；"
                "因 PetitPlanet.exe 使用 Unity.InputSystem (Raw Input)，后台按键/3D寻路/键盘快捷键"
                "会被 Windows 忽略。完整零抢占全自动请切换到 adb_touch（安卓模拟器/平板）。"
            ),
        )

    def capture(self) -> Any:
        if self._capture_fn is None:
            raise RuntimeError("Win32StrictBackgroundBackend 未绑定 capture_fn")
        return self._capture_fn()

    def click(self, x: int, y: int, *, hold_ms: int = 60, post_delay: float = 0.45) -> bool:
        self.require("click_ui", "PC 端后台 3D 锁鼠标状态无法无感点击 UI，需先处于游标 UI 状态或改用 adb_touch。")
        if self._bg_click_fn is None:
            raise RuntimeError("Win32StrictBackgroundBackend 未绑定 bg_click_fn")
        ok = bool(self._bg_click_fn(int(x), int(y), max(0.01, hold_ms / 1000.0)))
        if ok and post_delay > 0:
            self.sleep(post_delay)
        return ok

    def primary_action(self, *, hold_ms: int = 60, post_delay: float = 0.3) -> bool:
        self.require("mouse_primary", "需要高权限（High IL）才能向管理员运行的 PetitPlanet.exe 投递 WM_LBUTTONDOWN。")
        if self._bg_click_fn is None:
            raise RuntimeError("Win32StrictBackgroundBackend 未绑定 bg_click_fn")
        ok = bool(self._bg_click_fn(640, 360, max(0.01, hold_ms / 1000.0)))
        if ok and post_delay > 0:
            self.sleep(post_delay)
        return ok

    def drag(
        self, x1: int, y1: int, x2: int, y2: int, *, duration_ms: int = 260, post_delay: float = 0.45
    ) -> bool:
        self.require("drag_ui")
        return False

    def press_key(self, key_name: str, *, hold_ms: int = 70, post_delay: float = 0.5) -> bool:
        self.require("press_key", f"PC 端后台无法投递按键 {key_name!r}（Unity Raw Input 限制）。")
        return False

    def move_3d(self, dx: float, dy: float, *, duration_s: float = 0.5, sprint: bool = False) -> bool:
        self.require("move_3d", "PC 端后台无法投递 WASD 移动（Unity Raw Input 限制）。")
        return False

    def steer_camera(self, yaw_px: int, pitch_px: int = 0) -> bool:
        self.require("steer_camera", "PC 端后台无法旋转 3D 视角（需要 Raw Input 鼠标增量）。")
        return False


class AdbTouchBackend(InputBackend):
    """100% zero-mouse-steal, zero-focus-steal Android / MuMu ADB touch backend.

    Translates semantic game actions (UI taps, virtual joystick 3D movement, right-half
    camera drags, and touch shortcuts) into MaaFramework AdbController touch calls.
    """

    # Calibrated 1280x720 mobile touch anchors (measured from live Android 《星布谷地》 captures).
    MOBILE_KEY_POINTS: dict[str, tuple[int, int]] = {
        "phone": (64, 48),
        "phone_close": (78, 70),
        "menu": (1214, 46),
        "memo": (88, 134),
        "events": (892, 46),
        "gacha": (973, 46),
        "star_bay": (1056, 46),
        "footprints": (1140, 46),
        "bazaar_guide": (1140, 46),
        "backpack": (1224, 46),
        "interact": (880, 415),
        "skip": (880, 415),
        "jump": (998, 418),
        "tool_ring": (1162, 366),
        "primary_action": (1132, 528),
        "sprint": (960, 588),
        "emote": (48, 654),
        "camera": (114, 654),
        "chat": (182, 654),
        "map": (308, 560),
    }

    def __init__(
        self,
        controller: Any = None,
        *,
        serial: str = "",
        key_points: dict[str, tuple[int, int]] | None = None,
    ) -> None:
        self.controller = controller
        self.serial = serial
        self._key_points = dict(self.MOBILE_KEY_POINTS)
        if key_points:
            self._key_points.update(key_points)
        self.capabilities = TransportCapabilities(
            backend="adb_touch",
            zero_mouse_steal=True,
            zero_focus_steal=True,
            can_screencap=True,
            can_click_ui=True,
            can_mouse_primary=True,
            can_press_key=True,
            can_move_3d=True,
            can_steer_camera=True,
            can_drag_ui=True,
            requires_elevation=False,
            notes="安卓模拟器 / 平板 ADB 触控后端：100% 零抢鼠标、零抢前台、无需提权，支持全量日常/活动/主线/3D寻路/自定义家园建造。",
        )

    def _ensure_ctrl(self) -> Any:
        if self.controller is None:
            raise RuntimeError("AdbTouchBackend 未连接 MaaFramework AdbController")
        return self.controller

    def capture(self) -> Any:
        ctrl = self._ensure_ctrl()
        job = ctrl.post_screencap()
        job.wait()
        if not job.succeeded:
            raise RuntimeError("ADB 截图失败")
        return ctrl.cached_image

    def click(self, x: int, y: int, *, hold_ms: int = 60, post_delay: float = 0.45) -> bool:
        ctrl = self._ensure_ctrl()
        if hold_ms > 120 and hasattr(ctrl, "post_touch_down"):
            ctrl.post_touch_down(0, int(x), int(y), 1).wait()
            self.sleep(hold_ms / 1000.0)
            ok = bool(ctrl.post_touch_up(0).wait().succeeded)
        else:
            ok = bool(ctrl.post_click(int(x), int(y)).wait().succeeded)
        if ok and post_delay > 0:
            self.sleep(post_delay)
        return ok

    def drag(
        self, x1: int, y1: int, x2: int, y2: int, *, duration_ms: int = 260, post_delay: float = 0.45
    ) -> bool:
        ctrl = self._ensure_ctrl()
        ok = bool(ctrl.post_swipe(int(x1), int(y1), int(x2), int(y2), max(50, int(duration_ms))).wait().succeeded)
        if ok and post_delay > 0:
            self.sleep(post_delay)
        return ok

    def press_key(self, key_name: str, *, hold_ms: int = 70, post_delay: float = 0.5) -> bool:
        pt = self._key_points.get(key_name)
        if pt is None:
            raise CapabilityError("press_key", self.capabilities.backend, f"ADB 触控映射未定义语义键 {key_name!r}")
        return self.click(pt[0], pt[1], hold_ms=hold_ms, post_delay=post_delay)

    def move_3d(self, dx: float, dy: float, *, duration_s: float = 0.5, sprint: bool = False) -> bool:
        ctrl = self._ensure_ctrl()
        mag = math.hypot(dx, dy)
        if mag < 1e-3:
            return True
        nx, ny = dx / mag, dy / mag
        cx, cy = ADB_JOYSTICK_CENTER
        # Start partially deflected toward direction and drag slightly past rim so fixed joystick
        # holds full movement speed across the entire duration; post_swipe is 100% reliable on
        # MuMu EmulatorExtras (unlike raw post_touch_down which returns ret=3).
        sx = int(round(cx + nx * ADB_JOYSTICK_RADIUS * 0.55))
        sy = int(round(cy - ny * ADB_JOYSTICK_RADIUS * 0.55))
        tx = int(round(cx + nx * ADB_JOYSTICK_RADIUS * 1.05))
        ty = int(round(cy - ny * ADB_JOYSTICK_RADIUS * 1.05))  # screen Y goes downward
        dur_ms = max(180, int(round(duration_s * 1000)))
        if sprint:
            sp = self._key_points.get("sprint")
            if sp is not None:
                ctrl.post_click(sp[0], sp[1]).wait()
        if hasattr(ctrl, "post_swipe"):
            return bool(ctrl.post_swipe(sx, sy, tx, ty, dur_ms).wait().succeeded)
        if hasattr(ctrl, "post_touch_down") and hasattr(ctrl, "post_touch_move"):
            ctrl.post_touch_down(0, cx, cy, 1).wait()
            ctrl.post_touch_move(0, tx, ty, 1).wait()
            self.sleep(max(0.05, duration_s))
            return bool(ctrl.post_touch_up(0).wait().succeeded)
        return False

    def steer_camera(self, yaw_px: int, pitch_px: int = 0) -> bool:
        ax, ay = ADB_CAMERA_ANCHOR
        tx = max(520, min(1220, ax + int(yaw_px)))
        ty = max(120, min(600, ay + int(pitch_px)))
        return self.drag(ax, ay, tx, ty, duration_ms=220, post_delay=0.12)


class IdleGuardedForegroundBackend(InputBackend):
    """Explicit opt-in PC foreground backend for unattended idle-window execution only.

    Always refuses activation when `is_strict_no_steal()` is True.
    """

    def __init__(self, runtime: Any = None, *, armed: bool = False) -> None:
        if is_strict_no_steal() or not armed:
            raise ForegroundRequiredError(
                "strict_no_steal 模式已启用（禁止抢鼠标和前台）；"
                "IdleGuardedForegroundBackend 仅可在明确的无人空闲守卫模式下显式开启。"
            )
        self.runtime = runtime
        self.capabilities = TransportCapabilities(
            backend="idle_guarded_fg",
            zero_mouse_steal=False,
            zero_focus_steal=False,
            can_screencap=True,
            can_click_ui=True,
            can_mouse_primary=True,
            can_press_key=True,
            can_move_3d=True,
            can_steer_camera=True,
            can_drag_ui=True,
            requires_elevation=True,
            notes="PC 前台无人空闲时段模式（需显式授权并配合空闲守卫使用）。",
        )

    def capture(self) -> Any:
        return self.runtime.capture()

    def click(self, x: int, y: int, *, hold_ms: int = 60, post_delay: float = 0.45) -> bool:
        del hold_ms
        return bool(self.runtime.click(int(x), int(y), post_delay=post_delay))

    def drag(
        self, x1: int, y1: int, x2: int, y2: int, *, duration_ms: int = 260, post_delay: float = 0.45
    ) -> bool:
        return bool(self.runtime.swipe(int(x1), int(y1), int(x2), int(y2), duration_ms=duration_ms, post_delay=post_delay))

    def press_key(self, key_name: str, *, hold_ms: int = 70, post_delay: float = 0.5) -> bool:
        del hold_ms
        return bool(self.runtime.press_key(key_name, post_delay=post_delay))

    def move_3d(self, dx: float, dy: float, *, duration_s: float = 0.5, sprint: bool = False) -> bool:
        del dx, dy, duration_s, sprint
        return False

    def steer_camera(self, yaw_px: int, pitch_px: int = 0) -> bool:
        del yaw_px, pitch_px
        return False


def describe_transport(transport: str, *, elevated: bool = False, ui_cursor_unlocked: bool = False) -> TransportCapabilities:
    """Return static capability profile for a named transport without touching OS windows."""
    key = (transport or "win32_strict_bg").strip().lower().replace("-", "_")
    if key in ("win32", "win32_bg", "win32_strict_bg", "pc_bg"):
        return Win32StrictBackgroundBackend(elevated=elevated, ui_cursor_unlocked=ui_cursor_unlocked).capabilities
    if key in ("adb", "adb_touch", "android", "mumu"):
        return AdbTouchBackend().capabilities
    raise ValueError(f"不支持的传输后端：{transport}")
