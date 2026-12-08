"""100% OCR-driven Farming Facility V2 (`问田` telemetry, harvest sweep & Precision Planting)."""
from __future__ import annotations

from dataclasses import asdict, dataclass
import re
from typing import Any, Sequence

from .daily_facility import DailyLedger, server_day_key
from .event_facility import find_safe_claim_button
from .merchant_facility import SELL_CATEGORY_TABS, detect_occupied_grid_slots
from .state_machine import StateMachineEngine
from .states import GameState, OCRBox, detect_dark_interact_pills

_LEVEL_RE = re.compile(r"等级\s*(\d+)")
_PLOTS_RE = re.compile(r"(?:已种植耕地|耕地)[：:\s]*(\d+)\s*/\s*(\d+)")
_TASK_PROG_RE = re.compile(r"[（(]\s*(\d+)\s*/\s*(\d+)\s*[）)]")

# Calibrated 1280x720 Precision Farming (`精准种植模式`) controls
PRECISION_ENTER_BTN = (998, 418)
PRECISION_PRIMARY_ACTION = (1132, 528)
PRECISION_SEED_EDIT_BTN = (273, 660)
PRECISION_SEED_SLOTS: tuple[tuple[int, int], ...] = (
    (450, 655),
    (540, 655),
    (630, 655),
    (720, 655),
    (810, 655),
    (900, 655),
)


@dataclass
class FarmingStatus:
    farming_level: int | None = None
    planted_plots: int | None = None
    max_plots: int | None = None
    task_objective: str = ""
    task_current: int | None = None
    task_total: int | None = None
    status_label: str = ""
    rewards_claimed: int = 0
    empty_plot_quota: int | None = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def parse_wentian_ocr(boxes: Sequence[OCRBox]) -> FarmingStatus:
    """Parse structured farming telemetry from live `问田` (`WENTIAN_FARMING`) or `精准种植` OCR."""
    st = FarmingStatus()
    for b in boxes:
        t = b.text.strip()
        if not t:
            continue
        if st.farming_level is None:
            ml = _LEVEL_RE.search(t)
            if ml:
                st.farming_level = int(ml.group(1))
        if st.planted_plots is None:
            mp = _PLOTS_RE.search(t)
            if mp:
                st.planted_plots = int(mp.group(1))
                st.max_plots = int(mp.group(2))
                st.empty_plot_quota = max(0, st.max_plots - st.planted_plots)
        if not st.task_objective and ("收获" in t or "种植" in t or "作物" in t) and _TASK_PROG_RE.search(t):
            st.task_objective = t
            mt = _TASK_PROG_RE.search(t)
            if mt:
                st.task_current = int(mt.group(1))
                st.task_total = int(mt.group(2))
        if not st.status_label and t in ("进行中", "已完成", "可领取", "领取奖励"):
            st.status_label = t
    return st


class FarmingFacility:
    """Zero-human-eye farming telemetry, reward claim, harvest sweep & precision-mode planting."""

    def inspect_and_claim_wentian(
        self,
        engine: StateMachineEngine,
        *,
        ledger: DailyLedger | None = None,
        return_home: bool = True,
    ) -> dict[str, Any]:
        nav = engine.navigate_to(GameState.WENTIAN_FARMING, max_steps=6)
        if not nav.ok:
            return {"ok": False, "state": "navigation_failed", "nav": nav.to_dict()}

        _, boxes, _ = engine.observe()
        status = parse_wentian_ocr(boxes)

        claims = 0
        for _ in range(3):
            _, c_boxes, c_obs = engine.observe()
            if c_obs.state == GameState.REWARD_POPUP:
                engine.backend.click(640, 675, post_delay=0.6)
                continue
            btn = find_safe_claim_button(c_boxes, roi=(0, 120, 1280, 580))
            if btn is None:
                break
            engine.backend.click(*btn.center, post_delay=0.8)
            claims += 1
        status.rewards_claimed = claims

        if ledger is not None:
            ledger.mark(
                "wentian_check",
                status="done",
                summary=f"Lv{status.farming_level} plots={status.planted_plots}/{status.max_plots} task={status.task_objective}",
                day_key=server_day_key(),
            )

        if return_home:
            engine.navigate_to(GameState.MAIN_HUD_HOME, max_steps=5)

        return {
            "ok": True,
            "state": "completed",
            "farming_status": status.to_dict(),
        }

    def scan_backpack_seeds_and_materials(self, engine: StateMachineEngine) -> dict[str, Any]:
        """Open Backpack -> 种植及材料 tab and count occupied seed/material slots."""
        nav = engine.navigate_to(GameState.BACKPACK, max_steps=5)
        if not nav.ok:
            return {"ok": False, "reason": nav.reason}
        engine.backend.click(*SELL_CATEGORY_TABS["种植及材料"], post_delay=0.9)
        frame, boxes, _ = engine.observe()
        slots = detect_occupied_grid_slots(frame, skip_locked=False)
        engine.navigate_to(GameState.MAIN_HUD_HOME, max_steps=4)
        return {
            "ok": True,
            "occupied_slots": len(slots),
            "slot_centers": [list(s) for s in slots],
            "sample_ocr": [b.text for b in boxes if b.x >= 820][:15],
        }

    def interact_nearby_farm_plots(
        self,
        engine: StateMachineEngine,
        *,
        max_actions: int = 30,
        spiral_sweep: bool = False,
    ) -> dict[str, Any]:
        """Execute nearby harvest/water/plant/weed interact pills with frame-diff ghost rejection & snake grid sweep."""
        import cv2
        import numpy as np

        actions: list[dict[str, Any]] = []
        # Strict action verbs only — never include crop nouns ("水稻"/"番茄") so floating crop labels aren't clicked.
        farm_verbs = ("采摘", "收获", "浇水", "播种", "种植", "施肥", "拔草")
        # Expanding snake grid (~0.9m per 0.55s step) covers a full ~4.5m x 4.5m farm plot patch around start
        sweep_dirs = (
            (1, 0), (1, 0), (0, -1), (-1, 0), (-1, 0), (-1, 0), (-1, 0),
            (0, -1), (1, 0), (1, 0), (1, 0), (1, 0),
            (0, 1), (0, 1), (0, 1), (-1, 0), (-1, 0), (-1, 0), (-1, 0),
            (0, 1), (1, 0), (1, 0), (1, 0), (1, 0),
        )
        sweep_idx = 0
        spot_clicks = 0
        prev_crop_roi = None

        for idx in range(max(1, int(max_actions))):
            frame, boxes, obs = engine.observe()
            if obs.state == GameState.REWARD_POPUP:
                engine.backend.click(640, 675, post_delay=0.55)
                prev_crop_roi = None
                continue
            pills = detect_dark_interact_pills(frame, boxes)
            hit = next((p for p in pills if any(v in p.text for v in farm_verbs)), None)

            # Frame-diff check on center crop/pill ROI to reject ghosted "[采摘]" pills after tile is already empty
            cur_roi = (
                frame[260:540, 420:960]
                if (frame is not None and getattr(frame, "ndim", 0) == 3 and frame.shape[0] >= 540 and frame.shape[1] >= 960)
                else None
            )
            roi_diff = (
                float(np.mean(cv2.absdiff(cur_roi, prev_crop_roi)))
                if (cur_roi is not None and prev_crop_roi is not None)
                else 99.0
            )

            if hit is not None and spot_clicks < 3 and (spot_clicks == 0 or roi_diff >= 0.8):
                prev_crop_roi = cur_roi.copy() if cur_roi is not None else None
                engine.backend.click(*hit.center, post_delay=1.1)
                spot_clicks += 1
                actions.append({"idx": idx + 1, "text": hit.text.strip(), "center": list(hit.center), "spot_click": spot_clicks})
                continue

            if spiral_sweep and sweep_idx < len(sweep_dirs):
                dx, dy = sweep_dirs[sweep_idx]
                sweep_idx += 1
                spot_clicks = 0
                prev_crop_roi = None
                engine.backend.move_3d(float(dx), float(dy), duration_s=0.55)
                engine.backend.sleep(0.28)
                continue
            break
        return {"ok": True, "actions_count": len(actions), "sweep_steps": sweep_idx, "actions": actions}

    def precision_plant_batch(
        self,
        engine: StateMachineEngine,
        *,
        max_plots: int = 5,
        seed_slot_index: int = 0,
    ) -> dict[str, Any]:
        """Enter 精准种植模式, select seed slot, till/sow up to `max_plots` tiles, and verify count."""
        nav = engine.navigate_to(GameState.MAIN_HUD_HOME, max_steps=5)
        if not nav.ok:
            return {"ok": False, "reason": f"cannot_reach_hud:{nav.reason}"}

        engine.backend.click(*PRECISION_ENTER_BTN, post_delay=1.2)
        _, boxes, obs = engine.observe()
        if obs.state != GameState.PRECISION_FARMING:
            return {"ok": False, "reason": f"precision_mode_not_entered:state={obs.state.value}"}

        before = parse_wentian_ocr(boxes)
        slot_pt = PRECISION_SEED_SLOTS[max(0, min(len(PRECISION_SEED_SLOTS) - 1, int(seed_slot_index)))]
        engine.backend.click(*slot_pt, post_delay=0.6)

        planted_taps = 0
        step_dirs = ((1, 0), (1, 0), (0, -1), (-1, 0), (-1, 0), (0, -1))
        for i in range(max(1, int(max_plots))):
            engine.backend.click(*PRECISION_PRIMARY_ACTION, post_delay=0.85)
            planted_taps += 1
            dx, dy = step_dirs[i % len(step_dirs)]
            engine.backend.move_3d(float(dx), float(dy), duration_s=0.45)
            engine.backend.sleep(0.25)

        _, after_boxes, _ = engine.observe()
        after = parse_wentian_ocr(after_boxes)
        engine.navigate_to(GameState.MAIN_HUD_HOME, max_steps=4)

        delta = (
            (after.planted_plots - before.planted_plots)
            if (before.planted_plots is not None and after.planted_plots is not None)
            else None
        )
        return {
            "ok": True,
            "taps": planted_taps,
            "plots_before": before.planted_plots,
            "plots_after": after.planted_plots,
            "plots_delta": delta,
            "max_plots": after.max_plots or before.max_plots,
        }
