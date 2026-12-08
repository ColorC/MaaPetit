"""Dynamic Event Center scanner & zero-spend reward facility for 《星布谷地》."""
from __future__ import annotations

from dataclasses import asdict, dataclass
import re
from typing import Any, Sequence

from .state_machine import StateMachineEngine
from .states import GameState, OCRBox

EVENTS_SIDEBAR_ROI = (15, 150, 285, 500)
EVENTS_CONTENT_ROI = (280, 95, 985, 600)
SIGNIN_CARDS_ROI = (730, 405, 520, 295)
_SIGNIN_QTY_RE = re.compile(r"^[x×X]\s*(\d+)$")

SAFE_CLAIM_KEYWORDS = ("一键领取", "全部领取", "领取全部", "立即领取", "免费领取", "领取奖励", "签到", "领奖", "领取")
HARD_FORBID_KEYWORDS = ("补签", "购买", "充值", "祈愿", "抽取", "十连", "单抽", "解锁进阶", "开通", "¥", "￥", "已领取", "已签到", "已售罄")


@dataclass(frozen=True)
class EventTabInfo:
    name: str
    category: str  # "sign_in" | "milestone_claim" | "event_shop" | "quest_event" | "paid_or_gacha_skip" | "unknown"
    box: tuple[int, int, int, int] = (0, 0, 0, 0)
    safe_to_auto_claim: bool = True

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


class EventTabClassifier:
    """Dynamically classifies arbitrary Activity Center tabs from OCR text."""

    SIGNIN_HINTS = ("签到", "七日", "七盏茶", "集雪签", "登录礼", "累计登录", "每日签到")
    MILESTONE_HINTS = ("成长礼", "福利", "赠礼", "一封信", "奖励", "暖洋", "迎新", "星礼节", "烟火")
    SHOP_HINTS = ("年货铺", "兑换", "商店", "小铺", "市集")
    QUEST_HINTS = ("代理店长", "任务", "挑战", "试炼", "巡游", "打卡", "收集")
    SKIP_PAID_HINTS = ("充值", "累充", "首充", "礼包", "特惠", "月卡", "纪行", "唤舟", "祈愿", "限定池", "直购")

    def classify(self, label: str, box: tuple[int, int, int, int] = (0, 0, 0, 0)) -> EventTabInfo:
        clean = (label or "").strip()
        if any(h in clean for h in self.SKIP_PAID_HINTS):
            return EventTabInfo(clean, "paid_or_gacha_skip", box, safe_to_auto_claim=False)
        if any(h in clean for h in self.SIGNIN_HINTS):
            return EventTabInfo(clean, "sign_in", box, safe_to_auto_claim=True)
        if any(h in clean for h in self.SHOP_HINTS):
            return EventTabInfo(clean, "event_shop", box, safe_to_auto_claim=False)
        if any(h in clean for h in self.QUEST_HINTS):
            return EventTabInfo(clean, "quest_event", box, safe_to_auto_claim=True)
        if any(h in clean for h in self.MILESTONE_HINTS):
            return EventTabInfo(clean, "milestone_claim", box, safe_to_auto_claim=True)
        return EventTabInfo(clean, "unknown", box, safe_to_auto_claim=True)


def find_safe_claim_button(boxes: Sequence[OCRBox], *, roi: tuple[int, int, int, int] = EVENTS_CONTENT_ROI) -> OCRBox | None:
    """Return the first strictly zero-cost claim button inside `roi`."""
    has_coords = any(b.box != (0, 0, 0, 0) for b in boxes)
    for kw in SAFE_CLAIM_KEYWORDS:
        for b in boxes:
            txt = b.text.strip()
            if not txt or kw not in txt:
                continue
            if has_coords and not b.in_roi(roi):
                continue
            if any(bad in txt for bad in HARD_FORBID_KEYWORDS):
                continue
            if len(txt) > 10 and txt != kw:
                continue
            return b
    return None


def find_safe_signin_cards(boxes: Sequence[OCRBox], *, roi: tuple[int, int, int, int] = SIGNIN_CARDS_ROI) -> list[OCRBox]:
    """Return clickable zero-spend sign-in reward cards (e.g. `树下七日七盏茶` `x1`/`x2`/`x3` cards)."""
    all_text = " ".join(b.text.strip() for b in boxes if b.text.strip())
    if any(bad in all_text for bad in ("补签", "购买", "充值", "直购", "¥", "￥")):
        return []
    has_coords = any(b.box != (0, 0, 0, 0) for b in boxes)
    cards: list[OCRBox] = []
    for b in sorted(boxes, key=lambda item: (item.y, item.x)):
        txt = b.text.strip()
        if not _SIGNIN_QTY_RE.match(txt):
            continue
        if has_coords and not b.in_roi(roi):
            continue
        cards.append(b)
    return cards


class EventAutomationFacility:
    """Discovers all active tabs in 活动中心 and safely claims zero-cost rewards."""

    def __init__(self, classifier: EventTabClassifier | None = None) -> None:
        self.classifier = classifier or EventTabClassifier()

    def scan_visible_tabs(self, boxes: Sequence[OCRBox]) -> list[EventTabInfo]:
        has_coords = any(b.box != (0, 0, 0, 0) for b in boxes)
        tabs: list[EventTabInfo] = []
        seen: set[str] = set()
        for b in sorted(boxes, key=lambda x: (x.y, x.x)):
            txt = b.text.strip()
            if len(txt) < 2 or len(txt) > 16:
                continue
            if has_coords and not b.in_roi(EVENTS_SIDEBAR_ROI):
                continue
            if txt in seen or txt in ("活动中心", "活动", "全部", "限时"):
                continue
            seen.add(txt)
            tabs.append(self.classifier.classify(txt, b.box))
        return tabs

    def run(
        self,
        engine: StateMachineEngine,
        *,
        max_scrolls: int = 3,
        max_claims_per_tab: int = 6,
        return_home: bool = True,
    ) -> dict[str, Any]:
        nav = engine.navigate_to(GameState.ACTIVITY_CENTER, max_steps=6)
        if not nav.ok:
            return {
                "ok": False,
                "state": "navigation_blocked" if nav.blocked_capability else "navigation_failed",
                "blocked_capability": nav.blocked_capability,
                "nav": nav.to_dict(),
                "tabs_visited": [],
                "total_claims": 0,
            }

        visited: list[dict[str, Any]] = []
        seen_names: set[str] = set()
        total_claims = 0

        for _scroll in range(max(1, max_scrolls)):
            _, boxes, obs = engine.observe()
            if obs.state == GameState.REWARD_POPUP:
                engine.backend.click(640, 675, post_delay=0.5)
                _, boxes, obs = engine.observe()
            tabs = self.scan_visible_tabs(boxes)
            for tab in tabs:
                if tab.name in seen_names:
                    continue
                seen_names.add(tab.name)
                tab_claims = 0
                if tab.safe_to_auto_claim and tab.box != (0, 0, 0, 0):
                    cx = tab.box[0] + tab.box[2] // 2
                    cy = tab.box[1] + tab.box[3] // 2
                    engine.backend.click(cx, cy, post_delay=0.7)
                    for _ in range(max_claims_per_tab):
                        _, c_boxes, c_obs = engine.observe()
                        if c_obs.state == GameState.REWARD_POPUP:
                            engine.backend.click(640, 675, post_delay=0.5)
                            continue
                        btn = find_safe_claim_button(c_boxes)
                        if btn is None:
                            break
                        bx, by = btn.center
                        engine.backend.click(bx, by, post_delay=0.75)
                        tab_claims += 1
                        total_claims += 1
                    # Card-based zero-spend sign-in tabs (e.g. 树下七日七盏茶: cards labeled x1/x2/x3 with no "领取" text)
                    if tab.category == "sign_in" and tab_claims == 0:
                        _, s_boxes, s_obs = engine.observe()
                        if s_obs.state == GameState.REWARD_POPUP:
                            engine.backend.click(640, 675, post_delay=0.5)
                            _, s_boxes, _ = engine.observe()
                        for card in find_safe_signin_cards(s_boxes)[:7]:
                            cx_card, cy_card = card.center
                            # Tap the card body slightly above the bottom "x1"/"x2" label
                            tap_y = max(430, cy_card - 40) if card.box != (0, 0, 0, 0) else cy_card
                            engine.backend.click(cx_card, tap_y, post_delay=0.8)
                            _, after_boxes, after_obs = engine.observe()
                            if after_obs.state == GameState.REWARD_POPUP:
                                engine.backend.click(640, 675, post_delay=0.6)
                                tab_claims += 1
                                total_claims += 1
                                break
                            # Dismiss any item-detail preview popover safely
                            if any(kw in " ".join(b.text for b in after_boxes) for kw in ("获取途径", "物品详情")):
                                engine.backend.click(400, 360, post_delay=0.4)
                visited.append({**tab.to_dict(), "claims": tab_claims})
            if engine.backend.capabilities.can_drag_ui:
                engine.backend.drag(140, 560, 140, 210, duration_ms=320, post_delay=0.5)
            else:
                break

        if return_home:
            engine.navigate_to(GameState.MAIN_HUD_HOME, max_steps=4)

        return {
            "ok": True,
            "state": "completed",
            "tabs_visited": visited,
            "total_claims": total_claims,
        }
