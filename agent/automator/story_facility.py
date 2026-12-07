"""Main & side story quest state machine and smart dialogue resolver for 《星布谷地》."""
from __future__ import annotations

from dataclasses import asdict, dataclass, field
from enum import Enum
import re
from typing import Any, Sequence

from .capabilities import CapabilityError, TransportCapabilities
from .state_machine import StateMachineEngine
from .states import GameState, OCRBox, QuestHudInfo, WorldObservation


class QuestVerb(str, Enum):
    TALK_NPC = "talk_npc"
    DYE_OR_DRESS = "dye_or_dress"
    GO_LOCATION = "go_location"
    COLLECT_GATHER = "collect_gather"
    CRAFT_DIY = "craft_diy"
    COOK_DISH = "cook_dish"
    PLACE_FURNITURE = "place_furniture"
    TERRAIN_EDIT = "terrain_edit"
    FARM_PLANT_WATER = "farm_plant_water"
    TAKE_PHOTO = "take_photo"
    DELIVER_ORDER = "deliver_order"
    SELL_TRADE = "sell_trade"
    INTERACT_OBJECT = "interact_object"
    UNKNOWN = "unknown"


@dataclass(frozen=True)
class QuestObjective:
    quest_title: str
    raw_objective: str
    verb: QuestVerb
    target: str = ""
    current: int | None = None
    total: int | None = None
    required_capabilities: tuple[str, ...] = ("press_key", "click_ui")
    plan_steps: tuple[str, ...] = ()

    @property
    def completed(self) -> bool:
        return self.current is not None and self.total is not None and self.current >= self.total

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d["verb"] = self.verb.value
        d["completed"] = self.completed
        return d


_PROGRESS_RE = re.compile(r"[（(]\s*(\d+)\s*/\s*(\d+)\s*[）)]")
_TALK_TARGET_RE = re.compile(r"(?:与|和|向|找|拜访|询问)([\u4e00-\u9fff]{2,6})(?:对话|交谈|聊|汇报|确认|说话)?")
_GO_TARGET_RE = re.compile(r"(?:前往|抵达|回到|去往|来到)([\u4e00-\u9fffA-Za-z0-9]{2,10})")

KNOWN_NPCS: tuple[str, ...] = (
    "妮妙", "格连", "热贝尔", "艾莎莎尼", "云果", "绵朵莉", "蛮蛮",
    "伊佐奇", "多杰朗", "萨飞里", "纳蕾娜", "哈佩诺", "缇卡", "鹤玉",
    "幻雪", "巴彦", "西薇", "阿莱", "谷多曼", "莫白",
)

DANGEROUS_CHOICE_BLACKLIST: tuple[str, ...] = (
    "再见", "先不了", "下次再说", "没什么事", "退出", "离开", "取消",
    "购买", "充值", "继续食用", "确定食用", "确认食用",
)


class QuestParser:
    """Classifies tracked HUD / Memo quest objectives into structured executable plans."""

    def parse(self, quest: QuestHudInfo | None, *, nearby_interact: str = "") -> QuestObjective | None:
        if quest is None or not (quest.title or quest.objective):
            return None
        title = quest.title.strip()
        raw_obj = (quest.objective or title).strip()
        cur, tot = quest.current, quest.total
        if cur is None:
            m = _PROGRESS_RE.search(raw_obj)
            if m:
                cur, tot = int(m.group(1)), int(m.group(2))

        clean = _PROGRESS_RE.sub("", raw_obj).strip()

        # 1. Hair dye / appearance customization (e.g. "尝试用鲜花染发（0/1）")
        if any(kw in clean for kw in ("染发", "发型", "理发", "换装", "穿搭", "魔发")):
            npc = nearby_interact or next((n for n in KNOWN_NPCS if n in clean), "妮妙")
            return QuestObjective(
                quest_title=title,
                raw_objective=raw_obj,
                verb=QuestVerb.DYE_OR_DRESS,
                target=npc,
                current=cur,
                total=tot,
                required_capabilities=("press_key", "click_ui"),
                plan_steps=(
                    f"靠近并与 {npc} 交互 [F]（当前已在附近则直接交互）",
                    "选择染发/造型服务选项，使用免费/任务指定鲜花完成一次染发",
                    "确认并关闭造型界面，核验任务进度更新为 (1/1)",
                ),
            )

        # 1.5 Sell / Trade with merchant (must precede PLACE_FURNITURE so "高价收购家具" isn't misread as placement!)
        if any(kw in clean for kw in ("出售", "卖出", "售卖", "高价收购")):
            npc = next((n for n in KNOWN_NPCS if n in clean), nearby_interact or "格连")
            return QuestObjective(
                quest_title=title,
                raw_objective=raw_obj,
                verb=QuestVerb.SELL_TRADE,
                target=npc,
                current=cur,
                total=tot,
                required_capabilities=("press_key", "click_ui", "move_3d"),
                plan_steps=(
                    f"经地图定位 {npc} 并 3D 寻路前往",
                    f"与 {npc} 交互打开收购/出售面板，出售符合任务目标的物品并核验计数增长",
                ),
            )

        # 2. Homestead furniture placement / decor / building
        if any(kw in clean for kw in ("摆放", "放置", "装饰家园", "布置", "家具", "星球建设", "安置")):
            return QuestObjective(
                quest_title=title,
                raw_objective=raw_obj,
                verb=QuestVerb.PLACE_FURNITURE,
                target=clean,
                current=cur,
                total=tot,
                required_capabilities=("press_key", "click_ui", "drag_ui"),
                plan_steps=(
                    "切换到家园主界面并打开【星球建设/家园布置】",
                    "在家具仓库定位任务指定家具并选定合规网格",
                    "摆放确认并退出建造模式，核验任务进度更新",
                ),
            )

        # 3. Terrain / bridge / road building
        if any(kw in clean for kw in ("建桥", "修路", "铺路", "地形", "河道", "通达之路")):
            return QuestObjective(
                quest_title=title,
                raw_objective=raw_obj,
                verb=QuestVerb.TERRAIN_EDIT,
                target=clean,
                current=cur,
                total=tot,
                required_capabilities=("press_key", "click_ui", "drag_ui"),
                plan_steps=(
                    "进入【星球建设 -> 地形改造】模式",
                    "按家园蓝图/任务指引执行铺路或建桥操作",
                    "核验区域负荷与任务完成状态",
                ),
            )

        # 4. DIY Crafting
        if any(kw in clean for kw in ("制作", "制造", "创想", "打造", "合成")):
            return QuestObjective(
                quest_title=title,
                raw_objective=raw_obj,
                verb=QuestVerb.CRAFT_DIY,
                target=clean,
                current=cur,
                total=tot,
                required_capabilities=("press_key", "click_ui", "move_3d"),
                plan_steps=(
                    "定位手工台/创想卡集并打开制作面板",
                    "选中目标配方检查材料余量并点击开始制作",
                    "领取成品并核验任务计数增长",
                ),
            )

        # 5. Cooking
        if any(kw in clean for kw in ("烹饪", "做菜", "料理", "煮", "炒")):
            return QuestObjective(
                quest_title=title,
                raw_objective=raw_obj,
                verb=QuestVerb.COOK_DISH,
                target=clean,
                current=cur,
                total=tot,
                required_capabilities=("press_key", "click_ui", "move_3d"),
                plan_steps=(
                    "靠近灶台/烹饪点并交互 [F]",
                    "选中目标菜谱放入食材开始烹饪",
                    "领取菜肴并核验任务进度",
                ),
            )

        # 6. Farming / planting / watering / harvesting
        if any(kw in clean for kw in ("种植", "浇水", "收获", "播种", "鲜花", "作物", "田地")):
            return QuestObjective(
                quest_title=title,
                raw_objective=raw_obj,
                verb=QuestVerb.FARM_PLANT_WATER,
                target=clean,
                current=cur,
                total=tot,
                required_capabilities=("press_key", "click_ui", "move_3d"),
                plan_steps=(
                    "前往家园农田/花圃区或守耕稻草人处",
                    "切换对应工具（洒水壶/种子袋）执行种植/浇水/收获",
                    "核验任务计数递增",
                ),
            )

        # 7. Photography
        if any(kw in clean for kw in ("拍照", "合影", "合拍", "摄影", "自拍", "留念")):
            return QuestObjective(
                quest_title=title,
                raw_objective=raw_obj,
                verb=QuestVerb.TAKE_PHOTO,
                target=clean,
                current=cur,
                total=tot,
                required_capabilities=("press_key", "click_ui"),
                plan_steps=(
                    "按 C 或经手机打开相机",
                    "点击快门拍照一次并退出相机",
                    "核验任务完成",
                ),
            )

        # 8. Delivery / StarExpress
        if any(kw in clean for kw in ("送货", "配送", "星订单", "交付", "递交")):
            return QuestObjective(
                quest_title=title,
                raw_objective=raw_obj,
                verb=QuestVerb.DELIVER_ORDER,
                target=clean,
                current=cur,
                total=tot,
                required_capabilities=("press_key", "click_ui", "move_3d"),
                plan_steps=(
                    "在地图追踪收件友邻并3D导航抵达",
                    "按 [F] 交互提交配送包裹并推进结算对话",
                ),
            )

        # 9. Talk to NPC
        m_talk = _TALK_TARGET_RE.search(clean)
        named_npc = next((n for n in KNOWN_NPCS if n in clean), None)
        if m_talk or named_npc or any(kw in clean for kw in ("对话", "交谈", "聊一聊", "回报", "询问")):
            npc = named_npc or (m_talk.group(1) if m_talk else nearby_interact)
            return QuestObjective(
                quest_title=title,
                raw_objective=raw_obj,
                verb=QuestVerb.TALK_NPC,
                target=npc,
                current=cur,
                total=tot,
                required_capabilities=("press_key", "click_ui", "move_3d") if npc != nearby_interact else ("press_key", "click_ui"),
                plan_steps=(
                    f"若未出现 [F] {npc} 则经地图追踪并3D寻路前往",
                    f"按 [F] 与 {npc} 对话并自动推进剧情/安全选项",
                ),
            )

        # 10. Go to location / teleport
        m_go = _GO_TARGET_RE.search(clean)
        if m_go:
            loc = m_go.group(1)
            return QuestObjective(
                quest_title=title,
                raw_objective=raw_obj,
                verb=QuestVerb.GO_LOCATION,
                target=loc,
                current=cur,
                total=tot,
                required_capabilities=("press_key", "click_ui", "move_3d"),
                plan_steps=(
                    f"打开地图 [M] 检查是否可直接传送至 {loc}",
                    f"若不可传送则标记信标并 3D 寻路前往 {loc}",
                ),
            )

        # 11. Gather / fish / bug / mine / chop
        if any(kw in clean for kw in ("采集", "拾取", "钓鱼", "捕虫", "挖矿", "伐木", "赶海", "收集")):
            return QuestObjective(
                quest_title=title,
                raw_objective=raw_obj,
                verb=QuestVerb.COLLECT_GATHER,
                target=clean,
                current=cur,
                total=tot,
                required_capabilities=("press_key", "click_ui", "move_3d", "mouse_primary"),
                plan_steps=(
                    "切换对应采集工具并巡逻寻找资源/交互提示 [F]",
                    "执行采集直到目标进度达标",
                ),
            )

        return QuestObjective(
            quest_title=title,
            raw_objective=raw_obj,
            verb=QuestVerb.UNKNOWN,
            target=nearby_interact or clean,
            current=cur,
            total=tot,
            required_capabilities=("press_key", "click_ui", "move_3d"),
            plan_steps=(
                "打开备忘录 [J] 读取完整任务描述与追踪标记",
                "根据追踪信标前往目标区域并交互推进",
            ),
        )


class DialogueFacility:
    """Smart story dialogue advancer & safe choice selector."""

    def choose_option(
        self,
        choices: Sequence[OCRBox],
        *,
        prefer_keywords: Sequence[str] = (),
        avoid_keywords: Sequence[str] = DANGEROUS_CHOICE_BLACKLIST,
    ) -> OCRBox | None:
        if not choices:
            return None
        for kw in prefer_keywords:
            for c in choices:
                if kw in c.text and not any(b in c.text for b in avoid_keywords):
                    return c
        for c in choices:
            if not any(b in c.text for b in avoid_keywords):
                return c
        return None

    def advance_until_clear(
        self,
        engine: StateMachineEngine,
        *,
        prefer_keywords: Sequence[str] = (),
        max_steps: int = 30,
    ) -> dict[str, Any]:
        advanced = 0
        choices_picked: list[str] = []
        for _ in range(max(1, max_steps)):
            _, boxes, obs = engine.observe()
            if obs.state == GameState.REWARD_POPUP:
                engine.backend.click(640, 675, post_delay=0.5)
                advanced += 1
                continue
            if obs.state == GameState.DIALOGUE_TEXT:
                if engine.backend.capabilities.can_press_key:
                    engine.backend.press_key("skip", post_delay=0.45)
                else:
                    engine.backend.click(640, 610, post_delay=0.45)
                advanced += 1
                continue
            if obs.state == GameState.DIALOGUE_CHOICE:
                choice_boxes = [b for b in boxes if b.text.strip() in obs.dialogue_choices]
                picked = self.choose_option(choice_boxes, prefer_keywords=prefer_keywords)
                if picked is None:
                    return {
                        "ok": False,
                        "reason": "only_blacklisted_choices",
                        "advanced": advanced,
                        "choices_picked": choices_picked,
                        "remaining_choices": list(obs.dialogue_choices),
                    }
                cx, cy = picked.center
                engine.backend.click(cx, cy, post_delay=0.65)
                choices_picked.append(picked.text.strip())
                advanced += 1
                continue
            return {
                "ok": True,
                "reason": f"exited_dialogue_to:{obs.state.value}",
                "advanced": advanced,
                "choices_picked": choices_picked,
            }
        return {
            "ok": False,
            "reason": "dialogue_max_steps_exceeded",
            "advanced": advanced,
            "choices_picked": choices_picked,
        }


class StoryQuestFacility:
    """Closed-loop story & side quest planner and state-machine executor."""

    def __init__(self, parser: QuestParser | None = None, dialogue: DialogueFacility | None = None) -> None:
        self.parser = parser or QuestParser()
        self.dialogue = dialogue or DialogueFacility()

    def plan_from_observation(
        self,
        obs: WorldObservation,
        capabilities: TransportCapabilities,
    ) -> dict[str, Any]:
        nearby = obs.interact_prompt.target if obs.interact_prompt else ""
        obj = self.parser.parse(obs.active_quest, nearby_interact=nearby)
        if obj is None:
            return {
                "has_active_quest": False,
                "state": obs.state.value,
                "location": obs.location,
                "nearby_interact": nearby,
                "backend": capabilities.backend,
                "executable_on_backend": False,
                "missing_capabilities": [c for c in ("press_key", "click_ui") if not capabilities.supports(c)],
                "next_action": "打开备忘录 [J] 选择要推进的主线/支线任务",
            }
        missing = [c for c in obj.required_capabilities if not capabilities.supports(c)]
        return {
            "has_active_quest": True,
            "state": obs.state.value,
            "location": obs.location,
            "nearby_interact": nearby,
            "objective": obj.to_dict(),
            "backend": capabilities.backend,
            "executable_on_backend": len(missing) == 0,
            "missing_capabilities": missing,
        }

    def step_once(self, engine: StateMachineEngine) -> dict[str, Any]:
        """Advance one semantic stage of the currently tracked story quest."""
        _, _, obs = engine.observe()
        plan = self.plan_from_observation(obs, engine.backend.capabilities)
        if obs.state in (GameState.DIALOGUE_TEXT, GameState.DIALOGUE_CHOICE, GameState.REWARD_POPUP):
            try:
                res = self.dialogue.advance_until_clear(engine, max_steps=20)
                return {"ok": res["ok"], "phase": "dialogue", "detail": res, "plan": plan}
            except CapabilityError as err:
                return {"ok": False, "phase": "dialogue", "blocked_capability": err.capability, "error": str(err), "plan": plan}

        if not plan.get("has_active_quest"):
            return {"ok": False, "phase": "no_tracked_quest", "plan": plan}
        if not plan.get("executable_on_backend"):
            return {
                "ok": False,
                "phase": "blocked_capability",
                "missing_capabilities": plan["missing_capabilities"],
                "plan": plan,
            }

        obj = self.parser.parse(obs.active_quest, nearby_interact=(obs.interact_prompt.target if obs.interact_prompt else ""))
        assert obj is not None
        if obj.verb in (QuestVerb.TALK_NPC, QuestVerb.DYE_OR_DRESS) and obs.interact_prompt and (
            not obj.target or obj.target in obs.interact_prompt.target
        ):
            engine.backend.press_key("interact", post_delay=0.8)
            dlg = self.dialogue.advance_until_clear(
                engine,
                prefer_keywords=("染发", "鲜花染发", "开始", "试试", "好的", "可以", obj.quest_title[:4]),
                max_steps=16,
            )
            return {"ok": dlg["ok"], "phase": "interact_and_dialogue", "detail": dlg, "plan": plan}

        if obj.verb == QuestVerb.TAKE_PHOTO:
            engine.backend.press_key("camera", post_delay=1.0)
            engine.backend.click(1180, 360, post_delay=0.9)
            engine.backend.press_key("menu", post_delay=0.7)
            return {"ok": True, "phase": "take_photo", "plan": plan}

        if obj.verb in (QuestVerb.PLACE_FURNITURE, QuestVerb.TERRAIN_EDIT):
            target_state = GameState.HOMESTEAD_TERRAIN_MODE if obj.verb == QuestVerb.TERRAIN_EDIT else GameState.HOMESTEAD_BUILD_MODE
            nav = engine.navigate_to(target_state, max_steps=6)
            return {"ok": nav.ok, "phase": "enter_homestead_mode", "nav": nav.to_dict(), "plan": plan}

        return {"ok": False, "phase": "requires_sub_facility", "verb": obj.verb.value, "plan": plan}
