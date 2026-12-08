"""Autonomous Goal-Directed Script Player (`AutonomousPlayerAgent`) for 《星布谷地》.

Zero-human-eye gameplay orchestrator combining:
- `备忘录` OCR quest scanner (auto-separates immediately-actionable vs `跨天/等待明天` quests)
- `MapBeaconNavigator` (3D NPC/facility GPS + Cyan Beacon visual servoing)
- `MerchantAndShopFacility` (whitelisted category selling, high-price furniture, coin balance)
- `FarmingFacility` (`问田` level/plots/task telemetry, reward claims & plot interaction)
- `DialogueFacility` (safe keyword-prioritized NPC dialogue progression)
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, field
import re
from typing import Any, Sequence

from .daily_facility import DailyLedger, DailyOrchestrator
from .event_facility import EventAutomationFacility
from .farming_facility import FarmingFacility
from .merchant_facility import MerchantAndShopFacility
from .navigator import MapBeaconNavigator
from .state_machine import StateMachineEngine
from .states import GameState, OCRBox, detect_dialogue_choice_pills
from .story_facility import DANGEROUS_CHOICE_BLACKLIST, KNOWN_NPCS, DialogueFacility

_MEMO_PROG_RE = re.compile(r"[（(]\s*(\d+)\s*/\s*([\d,]+)\s*[）)]")
MEMO_STORY_TAB = (72, 160)
MEMO_LIFE_TAB = (72, 272)
MEMO_LEFT_LIST_ROI = (160, 110, 440, 590)
MEMO_RIGHT_DETAIL_ROI = (620, 80, 620, 500)


@dataclass
class MemoQuestEntry:
    tab: str  # "故事备忘" | "生活备忘"
    title: str
    objectives: list[str] = field(default_factory=list)
    cross_day: bool = False
    box: tuple[int, int, int, int] = (0, 0, 0, 0)
    action_kind: str = "inspect_only"  # "sell_creatures" | "high_price_furniture" | "talk_npc" | "house_upgrade" | "star_express" | "farming" | "deferred_cross_day" | "inspect_only"
    target_npc: str = ""
    remaining_count: int | None = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def classify_memo_quest(tab: str, title: str, detail_lines: Sequence[str], box: tuple[int, int, int, int] = (0, 0, 0, 0)) -> MemoQuestEntry:
    """Turn OCR detail lines from `备忘录` into a structured, dispatchable player goal."""
    joined = " ".join([title, *detail_lines])
    cross_day = any(k in joined for k in ("跨天", "等待明天", "明天再来", "明日"))
    objectives = [line for line in detail_lines if _MEMO_PROG_RE.search(line) or any(v in line for v in ("出售", "收购", "聊一聊", "储蓄", "等待明天", "星订单", "浇灌", "收获"))]

    if cross_day:
        return MemoQuestEntry(
            tab=tab,
            title=title,
            objectives=objectives[:4],
            cross_day=True,
            box=box,
            action_kind="deferred_cross_day",
        )

    # Check unlocked farming/harvest quest (e.g. Day-2 "云果的种植小课堂: 收获成熟的水稻")
    if any(k in joined for k in ("收获水稻", "收获成熟", "收获作物", "采摘", "云果的种植")):
        return MemoQuestEntry(
            tab=tab,
            title=title,
            objectives=objectives[:4],
            cross_day=False,
            box=box,
            action_kind="harvest_crops",
            target_npc="云果",
            remaining_count=1,
        )

    # Check Eco House / facility milestone (e.g. Day-2 "生态观察生态屋: 前往生态屋 / 与墨尔斯对话")
    if any(k in joined for k in ("生态屋", "生态观察", "墨尔斯")):
        npc = next((n for n in ("墨尔斯", "莫白", "格连") if n in joined), "墨尔斯")
        return MemoQuestEntry(
            tab=tab,
            title=title,
            objectives=objectives[:4],
            cross_day=False,
            box=box,
            action_kind="talk_npc",
            target_npc=npc,
            remaining_count=1,
        )

    # Check creature selling objective (e.g., "向格连出售生物 (0/10)") — completed lines drop the (cur/tot) suffix!
    for line in detail_lines:
        if "出售生物" in line:
            m = _MEMO_PROG_RE.search(line)
            if m:
                cur = int(m.group(1))
                tot = int(m.group(2).replace(",", ""))
                rem = max(0, tot - cur)
                if rem > 0:
                    return MemoQuestEntry(
                        tab=tab,
                        title=title,
                        objectives=objectives[:4],
                        cross_day=False,
                        box=box,
                        action_kind="sell_creatures",
                        target_npc="格连",
                        remaining_count=rem,
                    )

    # Check high-price furniture objective
    for line in detail_lines:
        if "高价收购家具" in line:
            m = _MEMO_PROG_RE.search(line)
            if not m or int(m.group(1)) < int(m.group(2).replace(",", "")):
                return MemoQuestEntry(
                    tab=tab,
                    title=title,
                    objectives=objectives[:4],
                    cross_day=False,
                    box=box,
                    action_kind="high_price_furniture",
                    target_npc="格连",
                    remaining_count=1,
                )

    # Check house purchase / coin savings quest ("储蓄1200碎钱")
    if "房屋服务" in joined or "新房屋" in joined or "储蓄" in joined:
        return MemoQuestEntry(
            tab=tab,
            title=title,
            objectives=objectives[:4],
            cross_day=False,
            box=box,
            action_kind="house_upgrade",
            target_npc="莫白",
            remaining_count=1200,
        )

    # Check direct NPC conversation quest (e.g., "与莫白聊一聊，已定居的友邻")
    if any(k in joined for k in ("聊一聊", "对话", "询问", "拜访", "亲密度")):
        npc = next((n for n in KNOWN_NPCS if n in joined), "")
        if npc:
            return MemoQuestEntry(
                tab=tab,
                title=title,
                objectives=objectives[:4],
                cross_day=False,
                box=box,
                action_kind="talk_npc",
                target_npc=npc,
                remaining_count=1,
            )

    if "星订单" in joined:
        return MemoQuestEntry(
            tab=tab,
            title=title,
            objectives=objectives[:4],
            cross_day=False,
            box=box,
            action_kind="star_express",
            remaining_count=1,
        )

    return MemoQuestEntry(
        tab=tab,
        title=title,
        objectives=objectives[:4],
        cross_day=False,
        box=box,
        action_kind="inspect_only",
    )


class AutonomousPlayerAgent:
    """Self-perceiving script player that discovers quests via OCR and dispatches facilities."""

    def __init__(
        self,
        *,
        navigator: MapBeaconNavigator | None = None,
        merchant: MerchantAndShopFacility | None = None,
        farming: FarmingFacility | None = None,
        dialogue: DialogueFacility | None = None,
    ) -> None:
        self.navigator = navigator or MapBeaconNavigator()
        self.merchant = merchant or MerchantAndShopFacility(navigator=self.navigator)
        self.farming = farming or FarmingFacility()
        self.dialogue = dialogue or DialogueFacility()

    def scan_memo_quests(self, engine: StateMachineEngine) -> list[MemoQuestEntry]:
        """Open 备忘录, scan both 故事备忘 and 生活备忘 via OCR, and return structured goals."""
        nav = engine.navigate_to(GameState.MEMO_QUEST_LOG, max_steps=6)
        if not nav.ok:
            return []

        entries: list[MemoQuestEntry] = []
        seen_titles: set[str] = set()
        ignore_left = {"故事备忘", "生活备忘", "主要备忘", "友邻备忘", "星球户外", "星球成长时", "新", "当前区域"}

        for tab_name, tab_pt in (("故事备忘", MEMO_STORY_TAB), ("生活备忘", MEMO_LIFE_TAB)):
            engine.backend.click(*tab_pt, post_delay=1.0)
            _, boxes, _ = engine.observe()
            # Find clickable quest titles on the left card column
            cards = [
                b
                for b in sorted(boxes, key=lambda x: (x.y, x.x))
                if (b.box == (0, 0, 0, 0) or b.in_roi(MEMO_LEFT_LIST_ROI))
                and len(b.text.strip()) >= 3
                and b.text.strip() not in ignore_left
                and not b.text.strip().isdigit()
            ]
            for card in cards[:6]:
                title = card.text.strip()
                if title in seen_titles:
                    continue
                seen_titles.add(title)
                if card.box != (0, 0, 0, 0):
                    engine.backend.click(*card.center, post_delay=0.85)
                _, d_boxes, _ = engine.observe()
                detail_lines = [
                    b.text.strip()
                    for b in sorted(d_boxes, key=lambda x: (x.y, x.x))
                    if (b.box == (0, 0, 0, 0) or b.in_roi(MEMO_RIGHT_DETAIL_ROI))
                    and len(b.text.strip()) >= 2
                    and "UID" not in b.text.upper()
                ]
                entries.append(classify_memo_quest(tab_name, title, detail_lines, card.box))

        engine.navigate_to(GameState.MAIN_HUD_HOME, max_steps=5)
        return entries

    def track_quest_in_memo(self, engine: StateMachineEngine, title: str, tab: str = "故事备忘") -> bool:
        """Open 备忘录, select `title`, click `开始追踪` if not already tracked, and return to HUD."""
        nav = engine.navigate_to(GameState.MEMO_QUEST_LOG, max_steps=6)
        if not nav.ok:
            return False
        tab_pt = MEMO_STORY_TAB if tab == "故事备忘" else MEMO_LIFE_TAB
        engine.backend.click(*tab_pt, post_delay=0.9)
        _, boxes, _ = engine.observe()
        card = next((b for b in boxes if title in b.text and (b.box == (0, 0, 0, 0) or b.in_roi(MEMO_LEFT_LIST_ROI))), None)
        tracked = False
        if card is not None and card.box != (0, 0, 0, 0):
            engine.backend.click(*card.center, post_delay=0.8)
            _, d_boxes, _ = engine.observe()
            start_btn = next(
                (b for b in d_boxes if "开始追踪" in b.text and (b.box == (0, 0, 0, 0) or b.in_roi((900, 560, 360, 140)))),
                None,
            )
            if start_btn is not None:
                engine.backend.click(*start_btn.center, post_delay=0.8)
                tracked = True
            elif any("取消追踪" in b.text for b in d_boxes):
                tracked = True
        engine.navigate_to(GameState.MAIN_HUD_HOME, max_steps=5)
        return tracked

    def talk_and_complete_npc_quest(
        self,
        engine: StateMachineEngine,
        npc_name: str,
        *,
        prefer_keywords: Sequence[str] = (),
        quest_title: str = "",
        quest_tab: str = "故事备忘",
        max_dialogue_steps: int = 60,
    ) -> dict[str, Any]:
        """Walk to `npc_name` via Map + Quest `N米` Beacon and safely complete a quest conversation.

        When `quest_title` is provided, tracks it in `备忘录` (`开始追踪`) first so the game turns on
        the live 3D `N米` distance counter directly on the NPC's 3D body for V5 closed-loop homing.
        """
        import cv2
        import numpy as np

        tracked_quest = False
        if quest_title:
            tracked_quest = self.track_quest_in_memo(engine, quest_title, tab=quest_tab)

        nav = self.navigator.walk_to_target(engine, npc_name, open_dialogue=True)
        if not nav.ok:
            return {
                "ok": False,
                "npc": npc_name,
                "tracked_quest": tracked_quest,
                "phase": nav.phase,
                "nav": nav.to_dict(),
            }

        chosen: list[str] = []
        avoid_shop_menus = ("房屋服务", "买东西", "卖东西", "买点什么", "卖点什么", "商店", "收购家具")
        prev_roi = None
        stale_taps = 0
        pill_slot_clicks: dict[tuple[int, int], int] = {}

        def _is_yellow_quest_pill(img, box_item) -> bool:
            if img is None or getattr(img, "ndim", 0) != 3 or box_item.box == (0, 0, 0, 0):
                return False
            x0, y0 = max(0, box_item.x - 16), max(0, box_item.y - 8)
            x1, y1 = min(img.shape[1], box_item.x + box_item.w + 40), min(img.shape[0], box_item.y + box_item.h + 8)
            patch = img[y0:y1, x0:x1]
            if patch.size == 0:
                return False
            hsv = cv2.cvtColor(patch, cv2.COLOR_BGR2HSV)
            yellow_mask = (hsv[:, :, 0] >= 14) & (hsv[:, :, 0] <= 34) & (hsv[:, :, 1] >= 80) & (hsv[:, :, 2] >= 170)
            return float(np.mean(yellow_mask)) >= 0.25

        for step in range(max(1, int(max_dialogue_steps))):
            frame, boxes, obs = engine.observe()
            skip_box = StateMachineEngine._find_tutorial_skip_box(boxes)
            if skip_box is not None:
                engine.backend.click(*skip_box.center, post_delay=0.8)
                stale_taps = 0
                continue
            if obs.state == GameState.REWARD_POPUP:
                engine.backend.click(640, 675, post_delay=0.7)
                stale_taps = 0
                continue

            diff_val = 99.0
            if frame is not None and getattr(frame, "ndim", 0) == 3 and frame.shape[0] >= 670 and frame.shape[1] >= 960:
                roi = frame[510:670, 340:960]
                if prev_roi is not None:
                    diff_val = float(np.mean(cv2.absdiff(roi, prev_roi)))
                prev_roi = roi.copy()

            pills = detect_dialogue_choice_pills(frame, boxes)
            if pills:
                # 1. Always prioritize live golden-yellow quest choice pills (unclicked rows first!)
                yellow_pills = [
                    p for p in pills
                    if _is_yellow_quest_pill(frame, p) and pill_slot_clicks.get((0, p.center[1] // 48), 0) < 2
                ]
                quest_pills = yellow_pills or [
                    p for p in pills
                    if not any(m in p.text for m in avoid_shop_menus if not any(m[:2] in pk for pk in prefer_keywords))
                ] or pills
                picked = (yellow_pills[0] if yellow_pills else self.dialogue.choose_option(quest_pills, prefer_keywords=prefer_keywords))
                if picked is None:
                    safe = [
                        p
                        for p in quest_pills
                        if not any(bad in p.text for bad in DANGEROUS_CHOICE_BLACKLIST)
                    ]
                    picked = safe[0] if safe else None
                if picked is not None:
                    slot_key = (0, picked.center[1] // 48)
                    # Never click the exact same choice row > 2 times (defeats ghosted choice menus even with OCR width jitter!)
                    if pill_slot_clicks.get(slot_key, 0) < 2:
                        pill_slot_clicks[slot_key] = pill_slot_clicks.get(slot_key, 0) + 1
                        chosen.append(picked.text.strip())
                        engine.backend.click(*picked.center, post_delay=1.1)
                        stale_taps = 0
                        continue
                exit_opt = next((p for p in pills if any(k in p.text for k in ("再见", "先不了", "没什么事", "下次再来", "下次再商量", "晚点再聊", "晚点"))), None)
                if exit_opt is not None:
                    slot_key = (0, exit_opt.center[1] // 48)
                    if pill_slot_clicks.get(slot_key, 0) < 2:
                        pill_slot_clicks[slot_key] = pill_slot_clicks.get(slot_key, 0) + 1
                        engine.backend.click(*exit_opt.center, post_delay=1.0)
                        stale_taps = 0
                        continue

            if diff_val < 0.8:
                stale_taps += 1
                if stale_taps >= 3:
                    return {"ok": True, "npc": npc_name, "phase": "completed", "chosen": chosen, "steps": step}
            else:
                stale_taps = 0

            engine.backend.click(640, 600, post_delay=0.95)

        engine.navigate_to(GameState.MAIN_HUD_HOME, max_steps=4)
        return {"ok": True, "npc": npc_name, "phase": "dialogue_ended", "chosen": chosen}

    def run_autopilot(
        self,
        engine: StateMachineEngine,
        *,
        max_goals: int = 3,
        include_daily: bool = False,
        ledger: DailyLedger | None = None,
    ) -> dict[str, Any]:
        """Full autonomous player loop: perceive state -> prioritize actionable goals -> execute -> verify."""
        actions_taken: list[dict[str, Any]] = []
        _, _, start_obs = engine.observe()

        # If we're already inside 格连商店 Sell UI, sell creatures immediately before scanning Memo!
        if start_obs.state == GameState.MERCHANT_SELL:
            sell_res = self.merchant.sell_category_items(engine, category="生物", max_count=10, merchant_name="格连")
            actions_taken.append({"goal": "sell_creatures_in_open_shop", "result": sell_res.to_dict()})

        # Optional zero-spend daily sweep first
        if include_daily:
            daily_res = DailyOrchestrator(ledger=ledger).run(
                engine, task_ids=["claim_mail", "claim_events", "claim_footprints"]
            )
            actions_taken.append({"goal": "daily_safe_claims", "result": daily_res})

        # 1. Inspect live 问田 farming state & claim ready farming rewards
        farm_res = self.farming.inspect_and_claim_wentian(engine, ledger=ledger)
        actions_taken.append({"goal": "inspect_wentian", "result": farm_res})

        # 2. Scan 备忘录 quests to autonomously pick highest-value actionable work
        quests = self.scan_memo_quests(engine)
        priority_order = {
            "harvest_crops": 1,
            "sell_creatures": 2,
            "talk_npc": 3,
            "high_price_furniture": 4,
            "house_upgrade": 5,
            "star_express": 6,
            "deferred_cross_day": 99,
            "inspect_only": 98,
        }
        actionable = sorted(
            [
                q
                for q in quests
                if not q.cross_day
                and q.action_kind in ("harvest_crops", "sell_creatures", "talk_npc", "high_price_furniture")
            ],
            key=lambda q: priority_order.get(q.action_kind, 50),
        )
        deferred = [q.to_dict() for q in quests if q.cross_day]

        executed = 0
        for q in actionable:
            if executed >= max(1, int(max_goals)):
                break
            if q.action_kind == "harvest_crops":
                # Track harvest quest in Memo, walk toward 云果 / farmland and sweep-harvest mature crops, then re-check 问田
                tracked = self.track_quest_in_memo(engine, q.title, tab=q.tab)
                nav_res = self.navigator.walk_to_target(
                    engine, q.target_npc or "云果", open_dialogue=False, max_steps=14
                )
                sweep = self.farming.interact_nearby_farm_plots(engine, max_actions=16, spiral_sweep=True)
                after_farm = self.farming.inspect_and_claim_wentian(engine, ledger=ledger)
                actions_taken.append(
                    {
                        "goal": q.title,
                        "kind": q.action_kind,
                        "result": {"tracked": tracked, "nav": nav_res.to_dict(), "sweep": sweep, "wentian_after": after_farm},
                    }
                )
                executed += 1
            elif q.action_kind == "sell_creatures":
                res = self.merchant.sell_category_items(
                    engine,
                    category="生物",
                    max_count=q.remaining_count or 10,
                    merchant_name=q.target_npc or "格连",
                )
                actions_taken.append({"goal": q.title, "kind": q.action_kind, "result": res.to_dict()})
                executed += 1
            elif q.action_kind == "talk_npc" and q.target_npc:
                prefs = (
                    q.title[:4],
                    "旅行",
                    "星海",
                    "准备",
                    "生态",
                    "烹饪",
                    "料理",
                    "友邻",
                    "亲密",
                    "定居",
                    "聊聊",
                    "聊",
                )
                res = self.talk_and_complete_npc_quest(engine, q.target_npc, prefer_keywords=prefs)
                actions_taken.append({"goal": q.title, "kind": q.action_kind, "result": res})
                executed += 1
            elif q.action_kind == "high_price_furniture":
                res = self.merchant.inspect_high_price_furniture(engine, merchant_name=q.target_npc or "格连")
                actions_taken.append({"goal": q.title, "kind": q.action_kind, "result": res.to_dict()})
                executed += 1

        # 3. Return cleanly to HUD and capture final verified observation
        engine.navigate_to(GameState.MAIN_HUD_HOME, max_steps=5)
        _, _, end_obs = engine.observe()
        return {
            "ok": True,
            "state": "completed",
            "quests_discovered": [q.to_dict() for q in quests],
            "deferred_cross_day": deferred,
            "goals_executed": executed,
            "actions_taken": actions_taken,
            "final_observation": end_obs.to_dict(),
        }
