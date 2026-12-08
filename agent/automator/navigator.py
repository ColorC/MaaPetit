"""Zero-human-eye 3D NPC & facility navigation via Map OCR + Cyan Beacon visual servoing (V2).

Upgrades over V1:
- Connected-component compact-blob filtering on the bright cyan 3D waypoint beacon (ignores
  wide background smears / accumulated trails!).
- Live meter-distance telemetry (`extract_beacon_distance_m`: `18米 -> 9米 -> 3米 -> 0米`)
  for instant obstacle / progress detection!
- Periodic clean black-canvas wipe via `地图` (`MAP_OVERLAY`) whenever beacon trails or
  obstacles stall progress, simultaneously refreshing exact 2D `(Oxyoda -> Target)` GPS pins!
- Full support for `友邻`, `设施` (Eco House / Gelian Shop / Crafting / Luca Tree), and `房屋` tabs.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, field
import math
import re
from typing import Any, Sequence

import cv2
import numpy as np

from .state_machine import StateMachineEngine
from .states import (
    GameState,
    OCRBox,
    detect_dark_interact_pills,
    detect_dialogue_choice_pills,
    extract_beacon_distance_m,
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
MAP_CARD_ROI = (940, 210, 335, 280)
BEACON_ROI = (180, 95, 1185, 620)


@dataclass
class NavigationReport:
    ok: bool
    target: str
    phase: str  # "reached_dialogue" | "reached_interact" | "target_not_found_on_map" | "max_steps_exceeded" | "nav_failed"
    steps: int = 0
    portrait_x: int | None = None
    final_distance_m: int | None = None
    interact_box: tuple[int, int, int, int] | None = None
    dialogue_choices: list[str] = field(default_factory=list)
    trace: list[dict[str, Any]] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _best_compact_blob(
    mask: np.ndarray,
    x0: int,
    y0: int,
    *,
    prefer_near: tuple[int, int] | None = None,
) -> tuple[int, int] | None:
    """Pick the most circular compact cyan blob (preferring continuity near `prefer_near` when multiple pins exist)."""
    n_labels, _labels, stats, centroids = cv2.connectedComponentsWithStats(mask, connectivity=8)
    best_score = -1.0
    best_pt: tuple[int, int] | None = None
    for idx in range(1, n_labels):
        bw = int(stats[idx, cv2.CC_STAT_WIDTH])
        bh = int(stats[idx, cv2.CC_STAT_HEIGHT])
        area = int(stats[idx, cv2.CC_STAT_AREA])
        if area < 28 or area > 4500 or bw < 6 or bh < 6:
            continue
        aspect = max(bw, bh) / max(1, min(bw, bh))
        if aspect > 3.2:
            continue
        cx = int(round(centroids[idx][0])) + x0
        cy = int(round(centroids[idx][1])) + y0
        fill = area / max(1, bw * bh)
        score = fill * (1.0 / aspect) * min(area, 1000)
        if prefer_near is not None:
            dist = math.hypot(cx - prefer_near[0], cy - prefer_near[1])
            score /= (1.0 + dist / 180.0)
        if score > best_score:
            best_score = score
            best_pt = (cx, cy)
    return best_pt


def detect_cyan_beacon(
    frame: np.ndarray | None,
    prev_frame: np.ndarray | None = None,
    *,
    roi: tuple[int, int, int, int] = BEACON_ROI,
    boxes: Sequence[OCRBox] | None = None,
    prefer_near: tuple[int, int] | None = None,
) -> tuple[int, int, str] | None:
    """Locate the live 3D waypoint beacon `(x, y, mode)` via `N米` OCR anchor + HSV cyan blob filter."""
    # Priority 1: Live `N米` distance readout printed directly underneath the tracked target's 3D beacon
    # (100% immune to unrelated sky/quest cyan pins elsewhere on screen!).
    if boxes:
        dist_boxes = [
            b
            for b in boxes
            if "米" in b.text
            and any(ch.isdigit() for ch in b.text)
            and (b.box == (0, 0, 0, 0) or b.in_roi((180, 110, 1020, 580)))
        ]
        if dist_boxes:
            # Prefer clean single-label boxes ("9米") over smeared trails ("9米米9米"), then smallest area
            dist_boxes.sort(key=lambda b: (b.text.count("米"), b.w * b.h))
            best_b = dist_boxes[0]
            if best_b.box != (0, 0, 0, 0):
                return (best_b.center[0], max(95, best_b.y - 24), "dist_anchor")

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
        pt = _best_compact_blob(fresh, x0, y0, prefer_near=prefer_near)
        if pt is not None:
            return (pt[0], pt[1], "fresh")
        if cv2.countNonZero(fresh) >= 30:
            ys, xs = np.where(fresh > 0)
            return (int(xs.mean()) + x0, int(ys.mean()) + y0, "fresh")

    pt = _best_compact_blob(cyan, x0, y0, prefer_near=prefer_near)
    if pt is not None:
        return (pt[0], pt[1], "static")
    if cv2.countNonZero(cyan) >= 35:
        ys, xs = np.where(cyan > 0)
        return (int(xs.mean()) + x0, int(ys.mean()) + y0, "static")
    return None


def extract_map_pins(
    boxes: Sequence[OCRBox],
    target_name: str,
    *,
    frame: np.ndarray | None = None,
    prev_frame: np.ndarray | None = None,
    fallback_center: bool = False,
) -> tuple[tuple[int, int] | None, tuple[int, int] | None]:
    """Return `(player_xy, target_xy)` from live `MAP_OVERLAY` OCR boxes.

    On Android 12, panning the Map leaves dim previous-frame ghost `"Oxyoda"` labels
    (`p95_gray <= 120`) alongside the bright-white live avatar `"Oxyoda"` (`p95_gray >= 210`,
    high diff against `prev_frame`). Scoring by `(p95 >= 170, diff_mean, p95)` picks the live
    avatar reliably. Clicking any Map icon pans that target to screen center `(639, 352)`.
    """
    raw_player = [
        b
        for b in boxes
        if "oxyoda" in b.text.strip().lower() and (b.box == (0, 0, 0, 0) or (60 <= b.y < 470 and b.x < 940))
    ]
    if frame is not None and frame.ndim == 3 and len(raw_player) >= 1:
        diff_img = (
            cv2.absdiff(frame, prev_frame)
            if (prev_frame is not None and prev_frame.shape == frame.shape)
            else None
        )

        def _live_score(b: OCRBox) -> tuple[int, float, float]:
            if b.box == (0, 0, 0, 0):
                return (1, 0.0, 200.0)
            x0, y0 = max(0, b.x), max(0, b.y)
            x1, y1 = min(frame.shape[1], b.x + b.w), min(frame.shape[0], b.y + b.h)
            patch = frame[y0:y1, x0:x1]
            if patch.size == 0:
                return (0, 0.0, 0.0)
            p95 = float(np.percentile(cv2.cvtColor(patch, cv2.COLOR_BGR2GRAY), 95))
            d_mean = float(np.mean(diff_img[y0:y1, x0:x1])) if diff_img is not None else 0.0
            return (1 if p95 >= 170.0 else 0, round(d_mean, 1), round(p95, 1))

        raw_player.sort(key=_live_score, reverse=True)
    else:
        raw_player.sort(key=lambda item: item.y)

    match_name = "我的家" if target_name.strip() == "房屋#1" else target_name.strip()
    target_boxes = [
        b
        for b in boxes
        if match_name
        and match_name in b.text
        and (b.box == (0, 0, 0, 0) or (520 <= b.center[0] <= 760 and 240 <= b.center[1] <= 430))
    ]
    player_xy = raw_player[0].center if raw_player else None
    if target_boxes:
        target_xy: tuple[int, int] | None = (target_boxes[0].center[0], target_boxes[0].center[1] + 34)
    elif fallback_center or any(match_name in b.text for b in boxes):
        target_xy = (639, 352)
    else:
        target_xy = None
    return player_xy, target_xy


class MapBeaconNavigator:
    """Reusable OCR + CV navigator to walk to any NPC or facility in 3D without human eyes."""

    def __init__(self) -> None:
        self._portrait_cache: dict[tuple[str, str], int] = {}

    def _matches_card(self, boxes: Sequence[OCRBox], target_name: str) -> bool:
        for b in boxes:
            if target_name in b.text:
                if b.box == (0, 0, 0, 0) or b.in_roi(MAP_CARD_ROI) or (60 <= b.y < 460 and b.x < 950):
                    return True
        return False

    def scan_map_category(
        self,
        engine: StateMachineEngine,
        category: str = "设施",
    ) -> list[dict[str, Any]]:
        """Enumerate all icons under a Map tab (`友邻` / `设施` / `房屋`) via OCR."""
        nav = engine.navigate_to(GameState.MAP_OVERLAY, max_steps=6)
        if not nav.ok:
            return []
        tab_pt = MAP_CATEGORY_TABS.get(category)
        if tab_pt is not None:
            engine.backend.click(*tab_pt, post_delay=0.75)

        items: list[dict[str, Any]] = []
        seen_names: set[str] = set()
        for px in MAP_PORTRAIT_XS:
            engine.backend.click(px, MAP_PORTRAIT_Y, post_delay=0.6)
            _, boxes, _ = engine.observe()
            card_texts = [
                b.text.strip()
                for b in boxes
                if (b.box == (0, 0, 0, 0) or b.in_roi(MAP_CARD_ROI))
                and b.text.strip() not in ("寻找", "取消寻找", "每日闲聊", "每日送礼", "区域负荷显示")
                and len(b.text.strip()) >= 2
            ]
            label = card_texts[0] if card_texts else ""
            if label and label not in seen_names:
                seen_names.add(label)
                items.append({"category": category, "portrait_x": px, "name": label, "card_texts": card_texts})
        engine.navigate_to(GameState.MAIN_HUD_HOME, max_steps=4)
        return items

    def locate_and_track_on_map(
        self,
        engine: StateMachineEngine,
        target_name: str,
        *,
        category: str = "友邻",
        click_find: bool = True,
    ) -> dict[str, Any]:
        """Open Map (also wiping ghost canvas black!), locate `target_name`, click `寻找`, return to HUD."""
        nav = engine.navigate_to(GameState.MAP_OVERLAY, max_steps=6)
        if not nav.ok:
            return {"ok": False, "reason": f"cannot_open_map:{nav.reason}"}

        f_before, _, _ = engine.observe()
        matched_x: int | None = None
        matched_cat = category
        last_frame: np.ndarray | None = None
        last_boxes: list[OCRBox] = []

        # Support indexed Map targets like "房屋#1", "设施#2", "友邻#3" directly without OCR card text dependency
        idx_match = re.fullmatch(r"(友邻|设施|房屋)#(\d+)", target_name.strip())
        if idx_match:
            cat = idx_match.group(1)
            slot_idx = max(1, min(len(MAP_PORTRAIT_XS), int(idx_match.group(2)))) - 1
            tab_pt = MAP_CATEGORY_TABS.get(cat)
            if tab_pt is not None:
                engine.backend.click(*tab_pt, post_delay=0.7)
            matched_x = MAP_PORTRAIT_XS[slot_idx]
            matched_cat = cat
            engine.backend.click(matched_x, MAP_PORTRAIT_Y, post_delay=1.2)
            last_frame, last_boxes, _ = engine.observe()
        else:
            categories_to_try = [category] + [c for c in ("友邻", "设施", "房屋") if c != category]
            for cat in categories_to_try:
                tab_pt = MAP_CATEGORY_TABS.get(cat)
                if tab_pt is not None:
                    engine.backend.click(*tab_pt, post_delay=0.65)

                cache_key = (cat, target_name)
                candidate_xs: list[int] = []
                if cache_key in self._portrait_cache:
                    candidate_xs.append(self._portrait_cache[cache_key])
                for px in MAP_PORTRAIT_XS:
                    if px not in candidate_xs:
                        candidate_xs.append(px)

                for px in candidate_xs:
                    engine.backend.click(px, MAP_PORTRAIT_Y, post_delay=1.15 if px == candidate_xs[0] and cache_key in self._portrait_cache else 0.75)
                    c_frame, boxes, _ = engine.observe()
                    last_frame = c_frame
                    last_boxes = boxes
                    if self._matches_card(boxes, target_name):
                        if cache_key not in self._portrait_cache:
                            engine.backend.sleep(0.50)
                            c_frame, boxes, _ = engine.observe()
                            last_frame = c_frame
                            last_boxes = boxes
                        matched_x = px
                        matched_cat = cat
                        self._portrait_cache[cache_key] = px
                        break
                if matched_x is not None:
                    break

        if matched_x is None:
            engine.navigate_to(GameState.MAIN_HUD_HOME, max_steps=4)
            return {"ok": False, "reason": f"target_not_found_on_map:{target_name}"}

        player_xy, target_xy = extract_map_pins(
            last_boxes,
            target_name,
            frame=last_frame,
            prev_frame=f_before,
            fallback_center=bool(idx_match or matched_cat in ("房屋", "设施")),
        )

        find_box = next(
            (b for b in last_boxes if b.text.strip() == "寻找" and (b.box == (0, 0, 0, 0) or b.x >= 950)),
            None,
        )
        already_tracking = any("取消寻找" in b.text for b in last_boxes)
        if click_find and not already_tracking:
            if find_box is not None:
                engine.backend.click(*find_box.center, post_delay=1.0)
            elif matched_cat == "友邻":
                engine.backend.click(*MAP_FIND_BTN, post_delay=1.0)

        nav_back = engine.navigate_to(GameState.MAIN_HUD_HOME, max_steps=5)
        return {
            "ok": nav_back.ok,
            "reason": "" if nav_back.ok else f"cannot_close_map:{nav_back.reason}",
            "category": matched_cat,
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
        max_steps: int = 18,
        open_dialogue: bool = True,
        max_dialogue_advances: int = 6,
        arrive_dist_m: int = 3,
    ) -> NavigationReport:
        """Walk closed-loop to `target_name` via Map GPS + Cyan Beacon + Meter-Distance feedback."""
        trace: list[dict[str, Any]] = []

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
            category = init_loc.get("category", category)
            engine.navigate_to(GameState.MAIN_HUD_HOME, max_steps=4)
            frame, boxes, obs = engine.observe()

        prev_frame: np.ndarray | None = None
        last_beacon: tuple[int, int] | None = None
        last_dist_m: int | None = extract_beacon_distance_m(boxes)
        stall_count = 0
        detour_sign = 1
        locked_pill: OCRBox | None = existing[0] if existing else None

        # Pure Closed-Loop `dist_m` + `bcn` Gradient Homing (V5 — Camera-Angle & Spherical-Horizon Agnostic):
        # 1. `locate_and_track_on_map` turns on the live 3D `N米` beacon for `target_name`.
        # 2. Each iteration reads `(dist_m, bcn)` on a clean black-wiped HUD (Map open+close wipes all ghost trails
        #    without ever re-scanning portraits or relying on Map-vs-Camera yaw alignment!).
        # 3. Spherical-horizon prior: `dx = dx_sign * (bcn.x - 640)`, `dy = dy_sign * (bcn.y - 360)` with `(+1, +1)`
        #    (live-verified in `nav_diag4`: `16m -> 14 -> 11 -> 9 -> 6 -> 5 -> 3m` as `bcn.y: 568 -> 386`!).
        # 4. Closed-loop scalar gradient on `dist_m`:
        #    - `dist_m` decreased -> keep `(dx_sign, dy_sign)` and glide smoothly to 0m!
        #    - `dist_m` increased -> flip `dy_sign` (or `dx_sign` if mostly horizontal) immediately!
        #    - `dist_m` stalled for 2 steps -> perpendicular obstacle bypass around campfire/tent/tree!
        def _wipe_black_hud() -> tuple[Any, list[OCRBox], Any]:
            engine.navigate_to(GameState.MAP_OVERLAY, max_steps=5)
            engine.navigate_to(GameState.MAIN_HUD_HOME, max_steps=5)
            return engine.observe()

        dx_sign = 1.0
        dy_sign = 1.0
        last_move: tuple[float, float] = (0.0, 1.0)
        prev_dist_m: int | None = None
        prev_bcn_xy: tuple[int, int] | None = None
        prev_map_dist: float | None = None
        cur_map_pxy = init_loc.get("player_xy")
        cur_map_txy = init_loc.get("target_xy")
        no_progress_streak = 0
        map_stall_streak = 0
        overshoot_level = 0
        flip_toggle = 0
        arrived_near = False
        near_lockon_attempts = 0

        if locked_pill is None:
            for step in range(1, max(1, int(max_steps)) + 1):
                if obs.state not in (GameState.MAIN_HUD_HOME, GameState.MAIN_HUD_BAZAAR, GameState.MAIN_HUD_STARSEA):
                    nav_fix = engine.navigate_to(GameState.MAIN_HUD_HOME, max_steps=4)
                    if not nav_fix.ok:
                        break
                    frame, boxes, obs = engine.observe()
                pills = detect_dark_interact_pills(frame, boxes)
                hit = next((p for p in pills if target_name in p.text), None)
                if hit is not None:
                    locked_pill = hit
                    trace.append({"step": step, "event": "locked_interact", "text": hit.text, "box": list(hit.box)})
                    break

                # Stage A (Far / Beaconless): When `dist_m` is hidden (>17m off-screen or House/Facility),
                # use zero-ghost Map GPS `(tx - px, -(ty - py))` directly! Opening Map also wipes HUD black.
                # Stage B (Near <=17m): Once `dist_m` appears, wipe HUD black & run V5 `dist_m` gradient homing.
                if step > 1:
                    if prev_dist_m is not None:
                        frame, boxes, obs = _wipe_black_hud()
                        if extract_beacon_distance_m(boxes) is None:
                            # `N米` disappeared after being visible -> refresh live Map GPS (never reuse stale cur_map_pxy!)
                            re_loc = self.locate_and_track_on_map(engine, target_name, category=category, click_find=False)
                            if re_loc.get("ok"):
                                cur_map_pxy = re_loc.get("player_xy")
                                cur_map_txy = re_loc.get("target_xy") or cur_map_txy
                            else:
                                cur_map_pxy = None
                            frame, boxes, obs = engine.observe()
                    else:
                        re_loc = self.locate_and_track_on_map(engine, target_name, category=category, click_find=False)
                        if re_loc.get("ok"):
                            cur_map_pxy = re_loc.get("player_xy") or cur_map_pxy
                            cur_map_txy = re_loc.get("target_xy") or cur_map_txy
                        frame, boxes, obs = engine.observe()
                    pills = detect_dark_interact_pills(frame, boxes)
                    hit = next((p for p in pills if target_name in p.text), None)
                    if hit is not None:
                        locked_pill = hit
                        trace.append({"step": step, "event": "locked_interact_after_wipe", "text": hit.text, "box": list(hit.box)})
                        break

                cur_dist_m = extract_beacon_distance_m(boxes)
                if cur_dist_m is not None and cur_dist_m > 80:
                    cur_dist_m = None
                if not open_dialogue and cur_dist_m is not None and cur_dist_m <= max(1, int(arrive_dist_m)):
                    last_dist_m = cur_dist_m
                    arrived_near = True
                    trace.append({"step": step, "event": "arrived_near_target", "dist_m": cur_dist_m})
                    break

                # Far-field or beaconless House/Facility: drive straight by zero-ghost live Map GPS!
                if cur_dist_m is None and cur_map_pxy and cur_map_txy:
                    mdx = float(cur_map_txy[0] - cur_map_pxy[0])
                    mdy = float(-(cur_map_txy[1] - cur_map_pxy[1]))
                    map_dist = math.hypot(mdx, mdy)
                    step_info: dict[str, Any] = {
                        "step": step,
                        "mode": "map_gps",
                        "player_xy": list(cur_map_pxy),
                        "target_xy": list(cur_map_txy),
                        "map_dist": round(map_dist, 1),
                    }
                    if not open_dialogue and map_dist <= 48.0:
                        arrived_near = True
                        step_info["event"] = "arrived_near_map_target"
                        trace.append(step_info)
                        break
                    if open_dialogue and map_dist <= 20.0 and near_lockon_attempts < 2:
                        # Within ~2m of NPC on Map (nameplate offset <= 2m): lock onto live [NPC] pill via
                        # 1 compact beacon + 6-point micro-spiral without slow Map re-opens!
                        near_lockon_attempts += 1
                        step_info["event"] = f"near_field_lockon_start_{near_lockon_attempts}"
                        trace.append(step_info)
                        spiral_vecs: list[tuple[float, float]] = []
                        near_bcn = detect_cyan_beacon(frame, None, boxes=boxes)
                        if near_bcn is not None:
                            spiral_vecs.append((float(near_bcn[0] - 640), float(-(near_bcn[1] - 360))))
                        spiral_vecs.extend(
                            [(-1.0, 0.0), (0.0, -1.0), (1.0, 0.0), (1.0, 0.0), (0.0, 1.0), (0.0, 1.0)]
                        )
                        for m_idx, (svx, svy) in enumerate(spiral_vecs, start=1):
                            engine.backend.move_3d(svx, svy, duration_s=0.52)
                            engine.backend.sleep(0.28)
                            frame, boxes, obs = engine.observe()
                            pills = detect_dark_interact_pills(frame, boxes)
                            hit = next((p for p in pills if target_name in p.text), None)
                            trace.append({
                                "step": step,
                                "near_micro": m_idx,
                                "vec": [round(svx, 1), round(svy, 1)],
                                "pills": [p.text.strip() for p in pills],
                            })
                            if hit is not None:
                                locked_pill = hit
                                break
                            # If `N米` appeared during micro-step, exit spiral immediately so V5 dist_m homing takes over!
                            if extract_beacon_distance_m(boxes) is not None:
                                break
                        if locked_pill is not None:
                            break
                        continue
                    if prev_map_dist is not None and (prev_map_dist - map_dist) < 10.0 and map_dist > 26.0:
                        map_stall_streak += 1
                    else:
                        map_stall_streak = 0
                    prev_map_dist = map_dist

                    if map_stall_streak >= 2:
                        ux, uy = last_move
                        engine.backend.move_3d(-uy * detour_sign, ux * detour_sign, duration_s=1.6)
                        engine.backend.move_3d(ux, uy, duration_s=1.2)
                        detour_sign *= -1
                        map_stall_streak = 0
                        step_info["action"] = f"map_obstacle_bypass(sign={-detour_sign})"
                    else:
                        mmag = map_dist or 1.0
                        last_move = (mdx / mmag, mdy / mmag)
                        if map_dist > 150.0:
                            # Two back-to-back strides (~110 map_px) per Map check to halve overhead on cross-island trips
                            engine.backend.move_3d(mdx, mdy, duration_s=2.4)
                            engine.backend.move_3d(mdx, mdy, duration_s=2.2)
                            step_info["action"] = f"map_gps_2x({mdx:.0f},{mdy:.0f},dist={map_dist:.0f})"
                        else:
                            # Smooth proportional slowdown all the way down to 0.36s micro-steps (~5px) so we NEVER leap past NPCs!
                            dur = min(3.0, max(0.36, map_dist / 36.0))
                            engine.backend.move_3d(mdx, mdy, duration_s=dur)
                            step_info["action"] = f"map_gps({mdx:.0f},{mdy:.0f},dist={map_dist:.0f},dur={dur:.2f})"
                    trace.append(step_info)
                    engine.backend.sleep(0.30)
                    frame, boxes, obs = engine.observe()
                    continue

                bcn = detect_cyan_beacon(frame, None, boxes=boxes, prefer_near=prev_bcn_xy)
                if bcn is not None and bcn[2] == "dist_anchor" and prev_dist_m is None:
                    dy_sign = 1.0
                step_info = {
                    "step": step,
                    "beacon": list(bcn) if bcn else None,
                    "dist_m": cur_dist_m,
                    "signs": [dx_sign, dy_sign],
                }

                # Closed-loop gradient feedback on scalar `dist_m`
                if cur_dist_m is not None and prev_dist_m is not None:
                    if cur_dist_m > prev_dist_m:
                        if flip_toggle % 2 == 0:
                            dy_sign *= -1.0
                        else:
                            dx_sign *= -1.0
                        flip_toggle += 1
                        no_progress_streak = 0
                        step_info["flipped_signs"] = [dx_sign, dy_sign]
                    elif cur_dist_m == prev_dist_m:
                        no_progress_streak += 1
                    else:
                        no_progress_streak = 0
                old_bcn_xy = prev_bcn_xy
                if cur_dist_m is not None:
                    prev_dist_m = cur_dist_m
                    last_dist_m = cur_dist_m
                if bcn is not None:
                    prev_bcn_xy = (bcn[0], bcn[1])

                if no_progress_streak >= 2:
                    # Physical obstacle (campfire/tent/tree/fence) -> perpendicular detour + forward
                    ux, uy = last_move
                    engine.backend.move_3d(-uy * detour_sign, ux * detour_sign, duration_s=1.45)
                    engine.backend.move_3d(ux, uy, duration_s=1.05)
                    detour_sign *= -1
                    no_progress_streak = 0
                    step_info["action"] = f"obstacle_bypass(sign={-detour_sign})"
                elif bcn is not None:
                    raw_dx = bcn[0] - 640.0
                    raw_dy = bcn[1] - 360.0
                    # Ensure meaningful vertical thrust whenever distance >= 3m even as bcn.y nears 360
                    if abs(raw_dy) < 55.0 and (cur_dist_m is None or cur_dist_m >= 3):
                        raw_dy = 90.0 if raw_dy >= 0 else -90.0
                    mx = dx_sign * raw_dx
                    my = dy_sign * raw_dy
                    mmag = math.hypot(mx, my)
                    if mmag < 1e-3:
                        mx, my, mmag = 0.0, dy_sign, 1.0
                    last_move = (mx / mmag, my / mmag)

                    if cur_dist_m is not None:
                        overshoot_level = 0
                        if cur_dist_m >= 12:
                            dur = min(2.4, 0.45 + cur_dist_m * 0.14)
                        elif cur_dist_m >= 6:
                            dur = 1.35
                        elif cur_dist_m >= 4:
                            dur = 0.90
                        elif cur_dist_m == 3:
                            dur = 0.70
                        else:
                            dur = 0.56
                    else:
                        if old_bcn_xy is not None and ((old_bcn_xy[0] - 640.0) * (bcn[0] - 640.0) < -4000.0):
                            overshoot_level = min(3, overshoot_level + 1)
                        else:
                            overshoot_level = max(0, overshoot_level - 1)
                        dur = (1.25, 0.78, 0.56, 0.44)[overshoot_level]
                    engine.backend.move_3d(mx, my, duration_s=dur)
                    step_info["action"] = f"homing({mx:.1f},{my:.1f},m={cur_dist_m},dur={dur:.2f})"
                else:
                    engine.backend.move_3d(last_move[0], last_move[1], duration_s=1.0)
                    step_info["action"] = "continue_heading"

                trace.append(step_info)
                engine.backend.sleep(0.32)
                frame, boxes, obs = engine.observe()

        if locked_pill is None and arrived_near:
            return NavigationReport(
                ok=True,
                target=target_name,
                phase="arrived_near_target",
                steps=len(trace),
                portrait_x=portrait_x,
                final_distance_m=last_dist_m,
                trace=trace,
            )

        if locked_pill is None:
            return NavigationReport(
                ok=False,
                target=target_name,
                phase="max_steps_exceeded",
                steps=len(trace),
                portrait_x=portrait_x,
                final_distance_m=last_dist_m,
                trace=trace,
            )

        if not open_dialogue:
            return NavigationReport(
                ok=True,
                target=target_name,
                phase="reached_interact",
                steps=len(trace),
                portrait_x=portrait_x,
                final_distance_m=last_dist_m,
                interact_box=locked_pill.box,
                trace=trace,
            )

        # NPC interaction triggers a ~2.5s turn-around & camera zoom animation before Line #1 appears
        engine.backend.click(*locked_pill.center, post_delay=2.5)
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
            final_distance_m=last_dist_m,
            interact_box=locked_pill.box,
            dialogue_choices=choices_found,
            trace=trace,
        )
