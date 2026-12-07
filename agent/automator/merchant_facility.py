"""100% OCR + Grid-CV autonomous merchant trading facility (格连商店 / 莫白房屋服务).

Handles zero-human-eye:
- Selling whitelisted backpack categories (e.g., `生物` fish & bugs for `向格连出售生物 (0/10)`),
  strictly protecting `消耗品` (`露卡瓶` / dishes) and locked quest items.
- Checking / selling daily high-price furniture (`高价收购家具？`).
- Reading live 碎钱 coin balances and buying seeds/items within an explicit coin budget guard
  (never touches premium currency or real-money prompts).
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, field
import re
from typing import Any, Sequence

import cv2
import numpy as np

from .navigator import MapBeaconNavigator
from .state_machine import StateMachineEngine
from .states import GameState, OCRBox, detect_dialogue_choice_pills

# Calibrated 1280x720 Backpack / Merchant Sell right-side 4x6 grid geometry
SELL_CATEGORY_TABS: dict[str, tuple[int, int]] = {
    "消耗品": (1214, 190),
    "种植及材料": (1214, 255),
    "生物": (1214, 320),
    "服饰": (1214, 388),
    "家具": (1214, 455),
    "杂物": (1214, 520),
}
SAFE_SELL_CATEGORIES: frozenset[str] = frozenset({"生物", "种植及材料", "杂物", "家具"})
GRID_COL_XS: tuple[int, ...] = (875, 955, 1035, 1115)
GRID_ROW_YS: tuple[int, ...] = (115, 200, 285, 370, 455, 540)
COIN_BALANCE_ROI = (1035, 8, 145, 52)
SELL_SUBMIT_ROI = (520, 610, 300, 95)
SELL_SUBMIT_FALLBACK = (660, 655)
BUY_SWITCH_BTN = (168, 654)
HARD_FORBID_BUY = ("充值", "首充", "RMB", "¥", "￥", "解锁进阶", "唤舟", "祈愿")


@dataclass
class MerchantActionReport:
    ok: bool
    action: str
    merchant: str
    category: str = ""
    items_selected: int = 0
    coins_before: int | None = None
    coins_after: int | None = None
    coins_delta: int | None = None
    detail: str = ""
    extra: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def extract_coin_balance(boxes: Sequence[OCRBox]) -> int | None:
    """Parse top-right 碎钱 coin integer from Backpack / Merchant UI OCR boxes."""
    for b in boxes:
        if b.box != (0, 0, 0, 0) and not b.in_roi(COIN_BALANCE_ROI):
            continue
        cleaned = b.text.replace(",", "").replace("，", "").strip()
        m = re.fullmatch(r"\d{1,7}", cleaned)
        if m:
            return int(m.group(0))
    return None


def detect_occupied_grid_slots(
    frame: np.ndarray | None,
    *,
    skip_locked: bool = True,
) -> list[tuple[int, int]]:
    """Return `(x, y)` centers of occupied, non-locked item slots in the 4x6 right-hand grid."""
    if frame is None or frame.ndim != 3:
        return []
    h, w = frame.shape[:2]
    slots: list[tuple[int, int]] = []
    for ry in GRID_ROW_YS:
        for cx in GRID_COL_XS:
            x0, y0 = max(0, cx - 24), max(0, ry - 24)
            x1, y1 = min(w, cx + 24), min(h, ry + 24)
            if x1 <= x0 or y1 <= y0:
                continue
            patch = frame[y0:y1, x0:x1]
            hsv = cv2.cvtColor(patch, cv2.COLOR_BGR2HSV)
            gray = cv2.cvtColor(patch, cv2.COLOR_BGR2GRAY)
            sat_mean = float(np.mean(hsv[:, :, 1]))
            gray_std = float(np.std(gray))
            # Empty cream slots have very low saturation & contrast; real item sprites pop strongly
            if sat_mean < 19.0 and gray_std < 18.0:
                continue
            if skip_locked:
                # Locked quest/non-sellable items display a bright yellow padlock in bottom-left corner
                lx0, ly0 = max(0, cx - 32), max(0, ry + 4)
                lx1, ly1 = min(w, cx - 4), min(h, ry + 32)
                lpatch = frame[ly0:ly1, lx0:lx1]
                if lpatch.size > 0:
                    lhsv = cv2.cvtColor(lpatch, cv2.COLOR_BGR2HSV)
                    yellow_lock = (
                        (lhsv[:, :, 0] >= 16)
                        & (lhsv[:, :, 0] <= 32)
                        & (lhsv[:, :, 1] >= 145)
                        & (lhsv[:, :, 2] >= 170)
                    )
                    if float(np.mean(yellow_lock)) >= 0.22:
                        continue
            slots.append((cx, ry))
    return slots


class MerchantAndShopFacility:
    """Autonomous OCR + CV merchant buyer/seller (格连商店 & NPC trade dialogues)."""

    def __init__(self, navigator: MapBeaconNavigator | None = None) -> None:
        self.navigator = navigator or MapBeaconNavigator()

    def _pick_dialogue_option(
        self,
        engine: StateMachineEngine,
        keywords: Sequence[str],
    ) -> str | None:
        frame, boxes, _ = engine.observe()
        pills = detect_dialogue_choice_pills(frame, boxes)
        # Also fall back to plain OCR search in right-half choice ROI if dark/yellow check was strict
        candidates = list(pills) + [
            b for b in boxes if (b.box == (0, 0, 0, 0) or b.in_roi((800, 80, 470, 440)))
        ]
        for kw in keywords:
            for b in candidates:
                if kw in b.text:
                    engine.backend.click(*b.center, post_delay=1.4)
                    return b.text.strip()
        return None

    def _ensure_merchant_sell_open(
        self,
        engine: StateMachineEngine,
        merchant_name: str,
    ) -> tuple[bool, str]:
        _, _, obs = engine.observe()
        if obs.state == GameState.MERCHANT_SELL:
            return True, "already_in_sell_ui"
        if obs.state == GameState.MERCHANT_BUY:
            _, boxes, _ = engine.observe()
            btn = next((b for b in boxes if "卖东西" in b.text), None)
            engine.backend.click(*(btn.center if btn else BUY_SWITCH_BTN), post_delay=1.3)
            _, _, obs2 = engine.observe()
            if obs2.state == GameState.MERCHANT_SELL:
                return True, "switched_from_buy"

        # If we're already on dialogue choices, pick "我要卖东西" directly
        picked = self._pick_dialogue_option(engine, ("我要卖东西", "卖东西", "出售"))
        if picked:
            for _ in range(3):
                _, _, obs2 = engine.observe()
                if obs2.state == GameState.MERCHANT_SELL:
                    return True, f"opened_from_dialogue:{picked}"
                engine.backend.click(640, 600, post_delay=1.0)

        # Otherwise walk closed-loop via Map + Cyan Beacon to merchant
        nav = self.navigator.walk_to_target(engine, merchant_name, open_dialogue=True)
        if not nav.ok:
            return False, f"walk_failed:{nav.phase}"
        picked = self._pick_dialogue_option(engine, ("我要卖东西", "卖东西", "出售"))
        if not picked:
            return False, f"sell_option_not_found:choices={nav.dialogue_choices}"
        for _ in range(3):
            _, _, obs2 = engine.observe()
            if obs2.state == GameState.MERCHANT_SELL:
                return True, f"walked_and_opened:{picked}"
            engine.backend.click(640, 600, post_delay=1.0)
        return False, "sell_ui_not_reached"

    def sell_category_items(
        self,
        engine: StateMachineEngine,
        *,
        category: str = "生物",
        max_count: int = 10,
        merchant_name: str = "格连",
        return_home: bool = True,
    ) -> MerchantActionReport:
        """Sell up to `max_count` items from a whitelisted category (never touches 消耗品)."""
        if category not in SAFE_SELL_CATEGORIES:
            return MerchantActionReport(
                ok=False,
                action="sell_category_items",
                merchant=merchant_name,
                category=category,
                detail=f"安全护栏拒绝出售受保护分类 {category!r}（仅允许 {sorted(SAFE_SELL_CATEGORIES)}）",
            )

        ok, why = self._ensure_merchant_sell_open(engine, merchant_name)
        if not ok:
            return MerchantActionReport(False, "sell_category_items", merchant_name, category, detail=why)

        # Switch to requested category tab and confirm header OCR
        tab_pt = SELL_CATEGORY_TABS[category]
        engine.backend.click(*tab_pt, post_delay=1.0)
        frame, boxes, _ = engine.observe()
        coins_before = extract_coin_balance(boxes)

        # Safety verify category header matches requested tab before clicking any slot
        header_texts = " ".join(b.text for b in boxes if b.box == (0, 0, 0, 0) or b.in_roi((820, 0, 220, 65)))
        if category not in header_texts and "消耗品" in header_texts:
            return MerchantActionReport(
                ok=False,
                action="sell_category_items",
                merchant=merchant_name,
                category=category,
                coins_before=coins_before,
                detail=f"分类切换未生效（当前表头: {header_texts}），为保护消耗品已中止",
            )

        slots = detect_occupied_grid_slots(frame, skip_locked=True)
        to_select = slots[: max(0, int(max_count))]
        if not to_select:
            if return_home:
                engine.navigate_to(GameState.MAIN_HUD_HOME, max_steps=4)
            return MerchantActionReport(
                ok=True,
                action="sell_category_items",
                merchant=merchant_name,
                category=category,
                items_selected=0,
                coins_before=coins_before,
                coins_after=coins_before,
                coins_delta=0,
                detail="该分类下暂无可出售物品",
            )

        for sx, sy in to_select:
            engine.backend.click(sx, sy, post_delay=0.30)

        engine.backend.sleep(0.45)
        _, sel_boxes, _ = engine.observe()
        # Click bottom-center sell button (OCR match "出售"/"确认出售" or calibrated fallback)
        sell_btn = next(
            (
                b
                for b in sel_boxes
                if any(k in b.text for k in ("确认出售", "出售", "卖出"))
                and "选择出售物品" not in b.text
                and (b.box == (0, 0, 0, 0) or b.in_roi(SELL_SUBMIT_ROI))
            ),
            None,
        )
        engine.backend.click(*(sell_btn.center if sell_btn else SELL_SUBMIT_FALLBACK), post_delay=1.2)

        # Handle possible confirmation modal / reward popup / NPC thank-you line
        for _ in range(4):
            _, after_boxes, after_obs = engine.observe()
            confirm_btn = next(
                (
                    b
                    for b in after_boxes
                    if b.text.strip() in ("确认", "确定", "确认出售", "出售")
                    and (b.box == (0, 0, 0, 0) or b.y >= 360)
                ),
                None,
            )
            if confirm_btn is not None:
                engine.backend.click(*confirm_btn.center, post_delay=1.0)
                continue
            if after_obs.state == GameState.REWARD_POPUP:
                engine.backend.click(640, 675, post_delay=0.7)
                continue
            break

        _, final_boxes, _ = engine.observe()
        coins_after = extract_coin_balance(final_boxes)
        delta = (coins_after - coins_before) if (coins_before is not None and coins_after is not None) else None

        if return_home:
            engine.navigate_to(GameState.MAIN_HUD_HOME, max_steps=5)
            # If merchant closed back to dialogue lines, tap through safely
            for _ in range(3):
                _, _, h_obs = engine.observe()
                if h_obs.state == GameState.MAIN_HUD_HOME:
                    break
                if h_obs.state in (GameState.DIALOGUE_TEXT, GameState.DIALOGUE_CHOICE):
                    engine.backend.click(1214, 46, post_delay=0.8)
                    engine.backend.click(640, 600, post_delay=0.8)
                else:
                    engine.navigate_to(GameState.MAIN_HUD_HOME, max_steps=3)

        return MerchantActionReport(
            ok=True,
            action="sell_category_items",
            merchant=merchant_name,
            category=category,
            items_selected=len(to_select),
            coins_before=coins_before,
            coins_after=coins_after,
            coins_delta=delta,
            detail=f"成功选择并出售 {len(to_select)} 件「{category}」",
        )

    def inspect_high_price_furniture(
        self,
        engine: StateMachineEngine,
        *,
        merchant_name: str = "格连",
        auto_sell_if_ready: bool = True,
    ) -> MerchantActionReport:
        """Ask merchant about daily 高价收购家具, record wanted item OCR, and sell if ready."""
        nav = self.navigator.walk_to_target(engine, merchant_name, open_dialogue=True)
        if not nav.ok:
            return MerchantActionReport(False, "high_price_furniture", merchant_name, detail=f"walk_failed:{nav.phase}")

        picked = self._pick_dialogue_option(engine, ("高价收购家具", "高价收购"))
        if not picked:
            engine.navigate_to(GameState.MAIN_HUD_HOME, max_steps=4)
            return MerchantActionReport(False, "high_price_furniture", merchant_name, detail="option_not_found")

        collected_lines: list[str] = []
        sold = False
        for _ in range(8):
            frame, boxes, obs = engine.observe()
            for b in boxes:
                t = b.text.strip()
                if len(t) >= 3 and "UID" not in t.upper() and t not in collected_lines:
                    if b.box == (0, 0, 0, 0) or b.y >= 120:
                        collected_lines.append(t)
            if auto_sell_if_ready:
                sell_choice = next(
                    (
                        b
                        for b in boxes
                        if any(k in b.text for k in ("提交", "出售家具", "交付", "卖给你"))
                        and (b.box == (0, 0, 0, 0) or b.x >= 760)
                    ),
                    None,
                )
                if sell_choice is not None:
                    engine.backend.click(*sell_choice.center, post_delay=1.1)
                    sold = True
                    continue
            if obs.state == GameState.REWARD_POPUP:
                engine.backend.click(640, 675, post_delay=0.7)
                continue
            if obs.state == GameState.MAIN_HUD_HOME:
                break
            engine.backend.click(640, 600, post_delay=0.9)

        engine.navigate_to(GameState.MAIN_HUD_HOME, max_steps=4)
        return MerchantActionReport(
            ok=True,
            action="high_price_furniture",
            merchant=merchant_name,
            items_selected=1 if sold else 0,
            detail="已提交高价收购家具" if sold else "已读取今日高价收购家具要求",
            extra={"ocr_lines": collected_lines[:20], "sold": sold},
        )
