"""Zero-human-eye 3D NPC & facility navigation via Map OCR + Cyan Beacon visual servoing.

Designed for 100% unattended zero-steal ADB automation on 《星布谷地》:
1. Opens Map (`地图`), dynamically scans bottom portrait/facility strips by OCR until the
   right-hand detail card matches `target_name` (no brittle hardcoded portrait indices!).
2. Activates the in-game `寻找` tracker so the engine projects a bright cyan 3D waypoint beacon
   on-screen, and records exact `(Oxyoda, Target)` 2D map pin coordinates.
3. Drives the fixed virtual joystick using **Frame-Diff + Cyan HSV visual servoing** (immune
   to Android 12 ghost-buffer trails!), auto-sidesteps obstacles, re-polls Map GPS if beacon is
   occluded, and locks onto the dark charcoal `[target_name]` interact pill via OCR + CV.
4. Optionally taps the interact pill and advances plain NPC dialogue lines until either
   right-side dialogue choice pills appear or the conversation finishes.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, field
import math
from typing import Any, Sequence

import cv2
import numpy as np

from .state_machine import StateMachineEngine
from .states import (
    GameState,
    OCRBox,
    detect_dark_interact_pills,
    detect_dialogue_choice_pills,
)

# Calibrated 1280x720 Map UI anchors
MAP_CATEGORY_TABS: dict[str, tuple[int, int]] = {
    "友邻": (154, 502),
    "设施": (304, 502),
    "房屋": (450, 502),
}
MAP_PORTRAIT_XS: tuple[int, ...] = (114, 240, 362, 480, 592, 712, 830)
MAP_PORTRAIT_Y = 612
MAP_FIND_BTN = (1110, 498)
MAP_CARD_ROI = (960, 340, 300, 145)
BEACON_ROI = (200, 95, 1190, 620)


@dataclass
class NavigationReport:
    ok: bool
    target: str
    phase: str  # "reached_dialogue" | "reached_interact" | "target_not_found_on_map" | "max_steps_exceeded" | "nav_failed"
    steps: int = 0
    portrait_x: int | None = None
    interact_box: tuple[int, int, int, int] | None = None
    dialogue_choices: list[str] = field(default_factory=list)
    trace: list[dict[str, Any]] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def detect_cyan_beacon(
    frame: np.ndarray | None,
    prev_frame: np.ndarray | None = None,
    *,
    roi: tuple[int, int, int, int] = BEACON_ROI,
) -> tuple[int, int, str] | None:
    """Locate the live 3D cyan waypoint beacon `(x, y, mode)` using HSV + optional frame diff."""
    if frame is None or frame.ndim != 3:
        return None
    x0, y0, x1, y1 = roi
    h, w = frame.shape[:2]
    x0, y0 = max(0, x0), max(0, y0)
    x1, y1 = min(w, x1), min(h, y1)
    if x1 <= x0 or y1 <= y0:
        return None
    patch = frame[y0:y1, x0:x1]
    hsv = cv2.cvtColor(patch, cv2.COLOR_BGR2HSV)
    cyan = cv2.inRange(hsv, np.array([82, 140, 170], np.uint8), np.array([102, 255, 255], np.uint8))

    if prev_frame is not None and prev_frame.shape == frame.shape:
        diff = cv2.absdiff(patch, prev_frame[y0:y1, x0:x1])
        moved = (diff.max(axis=2) > 22).astype(np.uint8) * 255
        fresh = cv2.bitwise_and(cyan, moved)
        if cv2.countNonZero(fresh) >= 30:
            ys, xs = np.where(fresh > 0)
            return (int(xs.mean()) + x0, int(ys.mean()) + y0, "fresh")

    if cv2.countNonZero(cyan) >= 35:
        ys, xs = np.where(cyan > 0)
        return (int(xs.mean()) + x0, int(ys.mean()) + y0, "static")
    return None


def extract_map_pins(
    boxes: Sequence[OCRBox],
    target_name: str,
) -> tuple[tuple[int, int] | None, tuple[int, int] | None]:
    """Return `(player_xy, target_xy)` from live `MAP_OVERLAY` OCR boxes."""
    player_boxes = [
        b
        for b in boxes
        if b.text.strip() == "Oxyoda" and (b.box == (0, 0, 0, 0) or (60 <= b.y < 460))
    ]
    target_boxes = [
        b
        for b in boxes
        if target_name in b.text and (b.box == (0, 0, 0, 0) or (60 <= b.y < 460 and b.x < 950))
    ]
    player_xy = player_boxes[0].center if player_boxes else None
    target_xy = (target_boxes[0].center[0], target_boxes[0].center[1] + 34) if target_boxes else None
    return player_xy, target_xy


class MapBeaconNavigator:
    """Reusable OCR + CV navigator to walk to any NPC or facility in 3D without human eyes."""

    def __init__(self) -> None:
        self._portrait_cache: dict[tuple[str, str], int] = {}

    def _matches_card(self, boxes: Sequence[OCRBox], target_name: str) -> bool:
        for b in boxes:
            if target_name in b.text:
                if b.box == (0, 0, 0, 0) or b.in_roi(MAP_CARD_ROI) or (b.y < 460 and b.x < 950):
                    return True
        return False

    def locate_and_track_on_map(
        self,
        engine: StateMachineEngine,
        target_name: str,
        *,
        category: str = "友邻",
    ) -> dict[str, Any]:
        """Open Map, dynamically locate `target_name` via OCR, click `寻找`, and return to HUD."""
        nav = engine.navigate_to(GameState.MAP_OVERLAY, max_steps=6)
        if not nav.ok:
            return {"ok": False, "reason": f"cannot_open_map:{nav.reason}"}

        tab_pt = MAP_CATEGORY_TABS.get(category)
        if tab_pt is not None:
            engine.backend.click(*tab_pt, post_delay=0.75)

        cache_key = (category, target_name)
        candidate_xs: list[int] = []
        if cache_key in self._portrait_cache:
            candidate_xs.append(self._portrait_cache[cache_key])
        for px in MAP_PORTRAIT_XS:
            if px not in candidate_xs:
                candidate_xs.append(px)

        matched_x: int | None = None
        last_boxes: list[OCRBox] = []
        for px in candidate_xs:
            engine.backend.click(px, MAP_PORTRAIT_Y, post_delay=0.65)
            _, boxes, _ = engine.observe()
            last_boxes = boxes
            if self._matches_card(boxes, target_name):
                matched_x = px
                self._portrait_cache[cache_key] = px
                break

        if matched_x is None:
            engine.navigate_to(GameState.MAIN_HUD_HOME, max_steps=4)
            return {"ok": False, "reason": f"target_not_found_on_map:{target_name}"}

        player_xy, target_xy = extract_map_pins(last_boxes, target_name)

        # Click "寻找" button if not already tracking ("取消寻找")
        find_box = next(
            (b for b in last_boxes if b.text.strip() == "寻找" and (b.box == (0, 0, 0, 0) or b.x >= 950)),
            None,
        )
        already_tracking = any("取消寻找" in b.text for b in last_boxes)
        if find_box is not None and not already_tracking:
            engine.backend.click(*find_box.center, post_delay=1.1)
        elif not already_tracking:
            engine.backend.click(*MAP_FIND_BTN, post_delay=1.1)

        # Return cleanly to overworld HUD
        engine.navigate_to(GameState.MAIN_HUD_HOME, max_steps=4)
        return {
            "ok": True,
            "portrait_x": matched_x,
            "player_xy": list(player_xy) if player_xy else None,
            "target_xy": list(target_xy) if target_xy else None,
            "already_tracking": already_tracking,
        }

    def walk_to_target(
        self,
        engine: StateMachineEngine,
        target_name: str,
        *,
        category: str = "友邻",
        max_steps: int = 20,
        open_dialogue: bool = True,
        max_dialogue_advances: int = 6,
    ) -> NavigationReport:
        """Walk closed-loop to `target_name` via Map + Cyan Beacon servoing until interactable."""
        trace: list[dict[str, Any]] = []

        # Fast-path: check if target interact pill is ALREADY in front of us on HUD!
        frame, boxes, obs = engine.observe()
        if obs.state not in (GameState.MAIN_HUD_HOME, GameState.MAIN_HUD_BAZAAR, GameState.MAIN_HUD_STARSEA):
            nav_home = engine.navigate_to(GameState.MAIN_HUD_HOME, max_steps=5)
            if not nav_home.ok:
                return NavigationReport(False, target_name, "nav_failed", trace=[{"nav": nav_home.to_dict()}])
            frame, boxes, obs = engine.observe()

        existing = [p for p in detect_dark_interact_pills(frame, boxes) if target_name in p.text]
        portrait_x: int | None = None
        init_loc: dict[str, Any] = {}
        if not existing:
            init_loc = self.locate_and_track_on_map(engine, target_name, category=category)
            trace.append({"map_locate": init_loc})
            if not init_loc.get("ok"):
                return NavigationReport(False, target_name, "target_not_found_on_map", trace=trace)
            portrait_x = init_loc.get("portrait_x")
            # Ensure we are genuinely back on HUD before moving joystick
            engine.navigate_to(GameState.MAIN_HUD_HOME, max_steps=4)
            frame, boxes, obs = engine.observe()

        prev_frame: np.ndarray | None = None
        last_beacon: tuple[int, int] | None = None
        stall_count = 0
        detour_sign = 1
        locked_pill: OCRBox | None = existing[0] if existing else None

        # Stage 1: Long-range Map GPS approach when target is far away (> 65 map_px)
        if locked_pill is None and init_loc.get("player_xy") and init_loc.get("target_xy"):
            pxy, txy = init_loc["player_xy"], init_loc["target_xy"]
            prev_pxy: list[int] | None = None
            for gps_leg in range(1, 5):
                dist_map = math.hypot(txy[0] - pxy[0], txy[1] - pxy[1])
                if dist_map <= 65.0:
                    break
                mdx = txy[0] - pxy[0]
                mdy = -(txy[1] - pxy[1])
                if prev_pxy and math.hypot(pxy[0] - prev_pxy[0], pxy[1] - prev_pxy[1]) < 8.0:
                    # Detour around building/river
                    engine.backend.move_3d(-mdy * detour_sign, mdx * detour_sign, duration_s=1.8)
                    detour_sign *= -1
                    trace.append({"gps_leg": gps_leg, "action": "gps_detour"})
                else:
                    dur = max(0.6, min(2.4, dist_map / 52.0))
                    engine.backend.move_3d(mdx, mdy, duration_s=dur)
                    trace.append({"gps_leg": gps_leg, "dist_map": round(dist_map, 1), "action": f"gps_walk({mdx},{mdy},dur={dur:.2f})"})
                engine.backend.sleep(0.35)
                frame, boxes, obs = engine.observe()
                hit = next((p for p in detect_dark_interact_pills(frame, boxes) if target_name in p.text), None)
                if hit is not None:
                    locked_pill = hit
                    trace.append({"gps_leg": gps_leg, "event": "locked_interact", "text": hit.text})
                    break
                prev_pxy = pxy
                re_loc = self.locate_and_track_on_map(engine, target_name, category=category)
                if re_loc.get("player_xy") and re_loc.get("target_xy"):
                    pxy, txy = re_loc["player_xy"], re_loc["target_xy"]
                else:
                    break

        # Stage 2: Close-range Cyan 3D Beacon visual servoing
        if locked_pill is None:
            for step in range(1, max(1, int(max_steps)) + 1):
                if obs.state not in (GameState.MAIN_HUD_HOME, GameState.MAIN_HUD_BAZAAR, GameState.MAIN_HUD_STARSEA):
                    engine.navigate_to(GameState.MAIN_HUD_HOME, max_steps=3)
                    frame, boxes, obs = engine.observe()
                pills = detect_dark_interact_pills(frame, boxes)
                hit = next((p for p in pills if target_name in p.text), None)
                if hit is not None:
                    locked_pill = hit
                    trace.append({"step": step, "event": "locked_interact", "text": hit.text, "box": list(hit.box)})
                    break

                bcn = detect_cyan_beacon(frame, prev_frame)
                step_info: dict[str, Any] = {"step": step, "beacon": list(bcn) if bcn else None}

                if bcn is not None:
                    bx, by, _mode = bcn
                    dx = bx - 640
                    dy = -(by - 385)  # screen Y down -> negative joystick Y
                    if last_beacon is not None and math.hypot(bx - last_beacon[0], by - last_beacon[1]) < 12:
                        stall_count += 1
                    else:
                        stall_count = 0
                    last_beacon = (bx, by)

                    if stall_count >= 2:
                        # Wide alternating 90-degree detour around obstacle
                        engine.backend.move_3d(-dy * detour_sign, dx * detour_sign, duration_s=1.6)
                        detour_sign *= -1
                        step_info["action"] = "wide_sidestep_obstacle"
                        stall_count = 0
                    else:
                        dist = math.hypot(dx, dy)
                        dur = max(0.38, min(1.15, dist / 330.0))
                        engine.backend.move_3d(dx, dy, duration_s=dur)
                        step_info["action"] = f"servo({dx},{dy},dur={dur:.2f})"
                else:
                    # Beacon missing -> re-read Map GPS vector once
                    loc = self.locate_and_track_on_map(engine, target_name, category=category)
                    pxy, txy = loc.get("player_xy"), loc.get("target_xy")
                    if pxy and txy:
                        mdx = txy[0] - pxy[0]
                        mdy = -(txy[1] - pxy[1])
                        dur = max(0.5, min(2.0, math.hypot(mdx, mdy) / 48.0))
                        engine.backend.move_3d(mdx, mdy, duration_s=dur)
                        step_info["action"] = f"map_gps({mdx},{mdy},dur={dur:.2f})"
                    else:
                        engine.backend.move_3d(0.7, 0.7, duration_s=0.5)
                        step_info["action"] = "probe_ne"

                trace.append(step_info)
                engine.backend.sleep(0.30)
                prev_frame = frame
                frame, boxes, obs = engine.observe()

        if locked_pill is None:
            return NavigationReport(
                ok=False,
                target=target_name,
                phase="max_steps_exceeded",
                steps=len(trace),
                portrait_x=portrait_x,
                trace=trace,
            )

        if not open_dialogue:
            return NavigationReport(
                ok=True,
                target=target_name,
                phase="reached_interact",
                steps=len(trace),
                portrait_x=portrait_x,
                interact_box=locked_pill.box,
                trace=trace,
            )

        # Tap the interact pill and advance plain dialogue until right-side choice pills appear
        engine.backend.click(*locked_pill.center, post_delay=1.4)
        choices_found: list[str] = []
        for adv in range(max(1, int(max_dialogue_advances))):
            d_frame, d_boxes, d_obs = engine.observe()
            choice_pills = detect_dialogue_choice_pills(d_frame, d_boxes)
            if choice_pills:
                choices_found = [c.text.strip() for c in choice_pills]
                trace.append({"dialogue_advance": adv, "choices": choices_found})
                break
            if d_obs.state == GameState.REWARD_POPUP:
                engine.backend.click(640, 675, post_delay=0.6)
                continue
            if d_obs.state in (GameState.MAIN_HUD_HOME, GameState.MAIN_HUD_BAZAAR) and adv >= 1:
                trace.append({"dialogue_advance": adv, "event": "dialogue_completed_to_hud"})
                break
            engine.backend.click(640, 600, post_delay=1.0)

        return NavigationReport(
            ok=True,
            target=target_name,
            phase="reached_dialogue",
            steps=len(trace),
            portrait_x=portrait_x,
            interact_box=locked_pill.box,
            dialogue_choices=choices_found,
            trace=trace,
        )
