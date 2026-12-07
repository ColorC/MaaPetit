"""100% OCR-driven Farming Facility (`问田` telemetry, reward claiming & seed/plot cycles)."""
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
    """Parse structured farming telemetry from live `问田` (`WENTIAN_FARMING`) OCR boxes."""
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
    """Zero-human-eye farming telemetry, reward claim, seed check & nearby plot interaction."""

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

        # Claim any ready farming milestone reward safely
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
        max_actions: int = 8,
    ) -> dict[str, Any]:
        """Execute any nearby harvest/water/plant interact pills detected by OCR + CV."""
        actions: list[dict[str, Any]] = []
        farm_verbs = ("收获", "采摘", "浇水", "播种", "种植", "施肥", "拔草")
        for idx in range(max(1, int(max_actions))):
            frame, boxes, obs = engine.observe()
            if obs.state == GameState.REWARD_POPUP:
                engine.backend.click(640, 675, post_delay=0.5)
                continue
            pills = detect_dark_interact_pills(frame, boxes)
            hit = next((p for p in pills if any(v in p.text for v in farm_verbs)), None)
            if hit is None:
                break
            engine.backend.click(*hit.center, post_delay=1.1)
            actions.append({"idx": idx + 1, "text": hit.text, "center": list(hit.center)})
        return {"ok": True, "actions_count": len(actions), "actions": actions}
