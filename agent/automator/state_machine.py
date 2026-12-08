"""Capability-aware BFS state graph & audited execution engine for 《星布谷地》."""
from __future__ import annotations

from collections import deque
from dataclasses import asdict, dataclass, field
import datetime as dt
import json
from pathlib import Path
from typing import Any, Callable, Sequence

from .capabilities import CapabilityError, InputBackend, TransportCapabilities
from .states import GameState, OCRBox, ScreenClassifier, WorldObservation


@dataclass(frozen=True)
class TransitionEdge:
    src: GameState
    dst: GameState
    action: str  # semantic action name, e.g. "press:phone", "click_text:活动中心"
    required_capability: str  # "press_key" | "click_ui" | "move_3d" | "none"
    cost: int = 1
    description: str = ""


class StateGraph:
    """Directed gameplay UI/world transition graph with capability-filtered BFS routing."""

    def __init__(self, edges: Sequence[TransitionEdge] = ()) -> None:
        self._adj: dict[GameState, list[TransitionEdge]] = {}
        for edge in edges:
            self.add_edge(edge)

    def add_edge(self, edge: TransitionEdge) -> None:
        self._adj.setdefault(edge.src, []).append(edge)

    def outgoing(self, state: GameState) -> list[TransitionEdge]:
        return list(self._adj.get(state, ()))

    def find_path(
        self,
        start: GameState,
        goal: GameState | set[GameState],
        *,
        capabilities: TransportCapabilities | None = None,
    ) -> list[TransitionEdge] | None:
        targets = {goal} if isinstance(goal, GameState) else set(goal)
        if start in targets:
            return []
        queue: deque[tuple[GameState, list[TransitionEdge]]] = deque([(start, [])])
        visited: set[GameState] = {start}
        while queue:
            cur, path = queue.popleft()
            for edge in self._adj.get(cur, ()):
                if capabilities is not None and not capabilities.supports(edge.required_capability):
                    continue
                if edge.dst in visited:
                    continue
                next_path = [*path, edge]
                if edge.dst in targets:
                    return next_path
                visited.add(edge.dst)
                queue.append((edge.dst, next_path))
        return None


def build_default_state_graph() -> StateGraph:
    """Canonical UI + overworld + homestead navigation graph for 《星布谷地》."""
    edges: list[TransitionEdge] = []
    hud_states = (GameState.MAIN_HUD_HOME, GameState.MAIN_HUD_BAZAAR, GameState.MAIN_HUD_STARSEA)

    # Modal & disconnect/login recovery edges
    for dst in hud_states:
        edges.append(TransitionEdge(GameState.LOGIN_SCREEN, dst, "recover_login", "click_ui", 2, "自动重连/点击进入游戏"))
        edges.append(TransitionEdge(GameState.LOADING, dst, "wait_loading", "none", 2, "等待加载完成"))
        edges.append(TransitionEdge(GameState.EXIT_CONFIRM, dst, "click_text:取消", "click_ui", 1, "取消退出确认"))
        edges.append(TransitionEdge(GameState.REWARD_POPUP, dst, "click:640,675", "click_ui", 1, "点空白处关闭奖励弹窗"))
        edges.append(TransitionEdge(GameState.DIALOGUE_TEXT, dst, "click:640,600", "click_ui", 2, "点击推进对话返回主界面"))
        edges.append(TransitionEdge(GameState.DIALOGUE_CHOICE, dst, "exit_dialogue_choice", "click_ui", 2, "滚动并选择退出对话选项"))

    # Overworld HUD -> Phone / Direct shortcuts
    for hud in hud_states:
        edges.extend([
            TransitionEdge(hud, GameState.PHONE_MENU, "press:phone", "press_key", 1, "打开手机"),
            TransitionEdge(hud, GameState.ACTIVITY_CENTER, "press:events", "press_key", 1, "打开活动中心"),
            TransitionEdge(hud, GameState.BACKPACK, "press:backpack", "press_key", 1, "打开背包"),
            TransitionEdge(hud, GameState.FOOTPRINTS_BOOK, "press:footprints", "press_key", 1, "打开络米足迹"),
            TransitionEdge(hud, GameState.TOOL_WHEEL, "press:tool_ring", "press_key", 1, "打开工具环"),
        ])

    # Bazaar HUD -> Bazaar Guide
    edges.append(TransitionEdge(GameState.MAIN_HUD_BAZAAR, GameState.BAZAAR_GUIDE, "press:bazaar_guide", "press_key", 1, "F5 打开街市导览"))
    edges.append(TransitionEdge(GameState.MAIN_HUD_BAZAAR, GameState.MAIN_HUD_HOME, "click_text:离开", "click_ui", 2, "离开星空街市回家园"))

    # Phone Menu -> All Phone Apps (OCR-first with calibrated Android 1280x720 fallback `@x,y`)
    phone_app_routes = (
        (GameState.MAIL_BOX, "click:434,652", "打开飞件箱"),
        (GameState.ACTIVITY_CENTER, "click_text:活动中心@414,200", "打开活动中心"),
        (GameState.FOOTPRINTS_BOOK, "click_text:络米足迹@522,200", "打开络米足迹"),
        (GameState.ENCYCLOPEDIA, "click_text:万象收藏@200,328", "打开万象收藏"),
        (GameState.SHOP_CURIO, "click_text:奇物商城@200,200", "打开奇物商城"),
        (GameState.STAR_EXPRESS, "click_text:星订单@308,455", "打开星订单"),
        (GameState.WENTIAN_FARMING, "click_text:问田@200,455", "打开问田种植面板"),
        (GameState.MAP_OVERLAY, "click:308,560", "打开地图"),
        (GameState.MEMO_QUEST_LOG, "click_text:备忘录@414,455", "打开备忘录"),
        (GameState.HOMESTEAD_BUILD_MODE, "click_text:小栖地|星球建设@522,455", "进入小栖地/星球建设"),
        (GameState.HOMESTEAD_CATALOG, "click_text:米友家装", "打开米友家装/家具目录"),
        (GameState.CRAFTING_STATION, "click:200,560", "打开创想卡集"),
    )
    for dst, act, desc in phone_app_routes:
        edges.append(TransitionEdge(GameState.PHONE_MENU, dst, act, "click_ui", 1, desc))

    # Homestead sub-modes (Home planet)
    edges.extend([
        TransitionEdge(GameState.HOMESTEAD_BUILD_MODE, GameState.HOMESTEAD_TERRAIN_MODE, "click_text:地形改造", "click_ui", 1, "切换地形改造"),
        TransitionEdge(GameState.HOMESTEAD_TERRAIN_MODE, GameState.HOMESTEAD_BUILD_MODE, "click_text:家园布置", "click_ui", 1, "返回家具布置"),
        TransitionEdge(GameState.HOMESTEAD_BUILD_MODE, GameState.HOMESTEAD_CATALOG, "click_text:家具仓库", "click_ui", 1, "打开家具仓库"),
        TransitionEdge(GameState.HOMESTEAD_CATALOG, GameState.HOMESTEAD_BUILD_MODE, "click:1214,46", "click_ui", 1, "返回家具布置"),
        TransitionEdge(GameState.HOMESTEAD_BUILD_MODE, GameState.MAIN_HUD_HOME, "click:1214,46", "click_ui", 1, "退出小栖地/星球建设回主界面"),
        TransitionEdge(GameState.HOMESTEAD_TERRAIN_MODE, GameState.MAIN_HUD_HOME, "click:1214,46", "click_ui", 1, "退出地形改造回主界面"),
    ])

    # Map teleports between major worlds
    edges.extend([
        TransitionEdge(GameState.MAP_OVERLAY, GameState.MAIN_HUD_HOME, "click_text:回自己家", "click_ui", 2, "地图传送回自己家"),
        TransitionEdge(GameState.MAP_OVERLAY, GameState.MAIN_HUD_BAZAAR, "click_text:星空街市", "click_ui", 2, "地图传送至星空街市"),
        TransitionEdge(GameState.MAP_OVERLAY, GameState.CROP_MARKET, "click_text:格连商店", "click_ui", 2, "传送前往格连菜市"),
    ])

    # Close overlays back to Phone / Home HUD
    closeable_pages = (
        GameState.MAIL_BOX,
        GameState.ACTIVITY_CENTER,
        GameState.FOOTPRINTS_BOOK,
        GameState.ENCYCLOPEDIA,
        GameState.MAP_OVERLAY,
        GameState.BACKPACK,
        GameState.MEMO_QUEST_LOG,
        GameState.SHOP_CURIO,
        GameState.MERCHANT_SELL,
        GameState.MERCHANT_BUY,
        GameState.WENTIAN_FARMING,
        GameState.PRECISION_FARMING,
        GameState.CROP_MARKET,
        GameState.STAR_EXPRESS,
        GameState.SCARECROW_FARM,
        GameState.BAZAAR_GUIDE,
        GameState.CRAFTING_STATION,
        GameState.COOKING_STATION,
    )
    for page in closeable_pages:
        edges.append(TransitionEdge(page, GameState.PHONE_MENU, "click:1214,46", "click_ui", 1, "点击右上角关闭返回"))
        edges.append(TransitionEdge(page, GameState.MAIN_HUD_HOME, "press:menu", "press_key", 1, "Esc/关闭按钮返回主界面"))
    edges.append(TransitionEdge(GameState.MERCHANT_SELL, GameState.MERCHANT_BUY, "click_text:买东西", "click_ui", 1, "格连商店切到购买"))
    edges.append(TransitionEdge(GameState.MERCHANT_BUY, GameState.MERCHANT_SELL, "click_text:卖东西", "click_ui", 1, "格连商店切到出售"))
    edges.append(TransitionEdge(GameState.PRECISION_FARMING, GameState.MAIN_HUD_HOME, "click:1214,46", "click_ui", 1, "退出精准种植模式回主界面"))
    edges.append(TransitionEdge(GameState.PHONE_MENU, GameState.MAIN_HUD_HOME, "click:78,70", "click_ui", 1, "点击手机关闭按钮"))
    edges.append(TransitionEdge(GameState.PHONE_MENU, GameState.MAIN_HUD_HOME, "press:phone_close", "press_key", 1, "关闭手机回主界面"))
    edges.append(TransitionEdge(GameState.UNKNOWN, GameState.MAIN_HUD_HOME, "click:1214,46", "click_ui", 3, "关闭未知覆盖页返回主界面"))

    return StateGraph(edges)


@dataclass
class StepEvidence:
    step: int
    at: str
    state_before: str
    action: str
    state_after: str
    ok: bool
    detail: str = ""

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class StateMachineResult:
    ok: bool
    goal: str
    final_state: str
    reason: str
    steps: list[StepEvidence] = field(default_factory=list)
    blocked_capability: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "ok": self.ok,
            "goal": self.goal,
            "final_state": self.final_state,
            "reason": self.reason,
            "blocked_capability": self.blocked_capability,
            "step_count": len(self.steps),
            "steps": [s.to_dict() for s in self.steps],
        }


class StateMachineEngine:
    """Bounded, audited state-machine router & action runner."""

    def __init__(
        self,
        backend: InputBackend,
        ocr_fn: Callable[[Any], list[OCRBox]],
        *,
        classifier: ScreenClassifier | None = None,
        graph: StateGraph | None = None,
        max_stuck_repeats: int = 3,
    ) -> None:
        self.backend = backend
        self.ocr_fn = ocr_fn
        self.classifier = classifier or ScreenClassifier()
        self.graph = graph or build_default_state_graph()
        self.max_stuck_repeats = max(2, int(max_stuck_repeats))

    def observe(self) -> tuple[Any, list[OCRBox], WorldObservation]:
        frame = self.backend.capture()
        boxes = self.ocr_fn(frame)
        obs = self.classifier.classify(frame, boxes)
        return frame, boxes, obs

    def _execute_edge(self, edge: TransitionEdge, boxes: Sequence[OCRBox]) -> tuple[bool, str]:
        self.backend.require(edge.required_capability, edge.description)
        act = edge.action
        settle = 0.95 if self.backend.capabilities.backend == "adb_touch" else 0.45
        if act.startswith("press:"):
            key = act.split(":", 1)[1]
            return self.backend.press_key(key, post_delay=settle), f"press({key})"
        if act.startswith("click:"):
            xs, ys = act.split(":", 1)[1].split(",", 1)
            return self.backend.click(int(xs), int(ys), post_delay=settle), f"click({xs},{ys})"
        if act == "recover_login":
            for kw in ("重新连接", "确认", "进入游戏", "开始游戏", "点击进入"):
                hit = next((b for b in boxes if kw in b.text), None)
                if hit is not None:
                    return self.backend.click(*hit.center, post_delay=3.0), f"recover_login({kw})"
            return self.backend.click(640, 560, post_delay=3.0), "recover_login(center)"
        if act == "wait_loading":
            self.backend.sleep(2.5)
            return True, "wait_loading(2.5s)"
        if act == "exit_dialogue_choice":
            exit_kws = ("再见", "下次再来", "先不了", "没什么事", "没事了", "下次再说", "离开", "取消")
            hit = next(
                (b for kw in exit_kws for b in boxes if kw in b.text and (b.box == (0, 0, 0, 0) or b.x >= 760)),
                None,
            )
            if hit is not None:
                ok = self.backend.click(*hit.center, post_delay=settle)
                self.backend.click(640, 600, post_delay=0.7)
                return ok, f"exit_dialogue_choice({hit.text.strip()})"
            # Scroll right-hand choice list upward to reveal the bottom exit pill ("再见"/"没事了")
            if self.backend.capabilities.can_drag_ui:
                self.backend.drag(1010, 390, 1010, 175, duration_ms=260, post_delay=0.6)
                _, after_boxes, _ = self.observe()
                hit2 = next(
                    (b for kw in exit_kws for b in after_boxes if kw in b.text and (b.box == (0, 0, 0, 0) or b.x >= 760)),
                    None,
                )
                if hit2 is not None:
                    ok = self.backend.click(*hit2.center, post_delay=settle)
                    self.backend.click(640, 600, post_delay=0.7)
                    return ok, f"exit_dialogue_choice_after_scroll({hit2.text.strip()})"
                # Fallback: click bottom-most choice pill in right-hand column
                right_pills = sorted(
                    [b for b in after_boxes if b.box != (0, 0, 0, 0) and b.in_roi((820, 90, 440, 380)) and len(b.text.strip()) >= 2],
                    key=lambda item: item.y,
                )
                if right_pills:
                    last = right_pills[-1]
                    ok = self.backend.click(*last.center, post_delay=settle)
                    self.backend.click(640, 600, post_delay=0.7)
                    return ok, f"exit_dialogue_bottom({last.text.strip()})"
            return self.backend.click(640, 600, post_delay=settle), "exit_dialogue_tap_fallback"
        if act.startswith("click_text:"):
            spec = act.split(":", 1)[1]
            fallback_xy: tuple[int, int] | None = None
            if "@" in spec:
                spec, xy_part = spec.rsplit("@", 1)
                fx, fy = xy_part.split(",", 1)
                fallback_xy = (int(fx), int(fy))
            aliases = [t.strip() for t in spec.split("|") if t.strip()]
            hit = next((b for t in aliases for b in boxes if t in b.text), None)
            if hit is None:
                if fallback_xy is not None:
                    return (
                        self.backend.click(fallback_xy[0], fallback_xy[1], post_delay=settle),
                        f"click_text_fallback({'|'.join(aliases)}@{fallback_xy[0]},{fallback_xy[1]})",
                    )
                return False, f"ocr_not_found({'|'.join(aliases)})"
            cx, cy = hit.center
            return self.backend.click(cx, cy, post_delay=settle), f"click_text({hit.text.strip()}@{cx},{cy})"
        return False, f"unknown_action({act})"

    @staticmethod
    def _find_tutorial_skip_box(boxes: Sequence[OCRBox]) -> OCRBox | None:
        for b in boxes:
            if b.text.strip() == "跳过" and b.box != (0, 0, 0, 0) and b.in_roi((1050, 600, 230, 120)):
                return b
        return None

    def navigate_to(
        self,
        goal: GameState | set[GameState],
        *,
        max_steps: int = 12,
        trace_path: Path | None = None,
    ) -> StateMachineResult:
        targets = {goal} if isinstance(goal, GameState) else set(goal)
        goal_label = "|".join(sorted(g.value for g in targets))
        steps: list[StepEvidence] = []
        same_state_streak = 0
        prev_state: GameState | None = None

        for step_idx in range(1, max(1, int(max_steps)) + 1):
            _, boxes, obs = self.observe()
            # Dismiss first-time tutorial spotlight "跳过" button if present (blocks all other taps)
            skip_box = self._find_tutorial_skip_box(boxes)
            if skip_box is not None and self.backend.capabilities.supports("click_ui"):
                sx, sy = skip_box.center
                self.backend.click(sx, sy, post_delay=0.9)
                _, boxes, obs = self.observe()
                steps.append(
                    StepEvidence(
                        step=step_idx,
                        at=dt.datetime.now().astimezone().isoformat(timespec="seconds"),
                        state_before=obs.state.value,
                        action=f"dismiss_tutorial_skip({sx},{sy})",
                        state_after=obs.state.value,
                        ok=True,
                        detail="跳过首次功能引导遮罩",
                    )
                )
            if obs.state in targets:
                res = StateMachineResult(True, goal_label, obs.state.value, "reached_goal", steps)
                self._save_trace(res, trace_path)
                return res

            if obs.state == prev_state:
                same_state_streak += 1
                if same_state_streak >= self.max_stuck_repeats:
                    res = StateMachineResult(
                        False,
                        goal_label,
                        obs.state.value,
                        f"stuck_in_state:{obs.state.value}",
                        steps,
                    )
                    self._save_trace(res, trace_path)
                    return res
            else:
                same_state_streak = 0
                prev_state = obs.state

            # Compute route respecting active backend capabilities
            path = self.graph.find_path(obs.state, targets, capabilities=self.backend.capabilities)
            if path is None:
                # Check whether a route exists theoretically if backend had full capabilities
                theoretical = self.graph.find_path(obs.state, targets, capabilities=None)
                if theoretical:
                    needed = theoretical[0].required_capability
                    res = StateMachineResult(
                        False,
                        goal_label,
                        obs.state.value,
                        f"backend_lacks_capability:{needed} (next_edge={theoretical[0].action})",
                        steps,
                        blocked_capability=needed,
                    )
                else:
                    res = StateMachineResult(
                        False,
                        goal_label,
                        obs.state.value,
                        f"no_route_from:{obs.state.value}",
                        steps,
                    )
                self._save_trace(res, trace_path)
                return res

            edge = path[0]
            try:
                ok, detail = self._execute_edge(edge, boxes)
            except CapabilityError as err:
                res = StateMachineResult(
                    False,
                    goal_label,
                    obs.state.value,
                    str(err),
                    steps,
                    blocked_capability=err.capability,
                )
                self._save_trace(res, trace_path)
                return res

            _, _, after_obs = self.observe()
            steps.append(
                StepEvidence(
                    step=step_idx,
                    at=dt.datetime.now().astimezone().isoformat(timespec="seconds"),
                    state_before=obs.state.value,
                    action=f"{edge.action} [{detail}]",
                    state_after=after_obs.state.value,
                    ok=ok,
                    detail=edge.description,
                )
            )
            if after_obs.state in targets:
                res = StateMachineResult(True, goal_label, after_obs.state.value, "reached_goal", steps)
                self._save_trace(res, trace_path)
                return res

        _, _, final_obs = self.observe()
        res = StateMachineResult(
            final_obs.state in targets,
            goal_label,
            final_obs.state.value,
            "reached_goal" if final_obs.state in targets else "max_steps_exceeded",
            steps,
        )
        self._save_trace(res, trace_path)
        return res

    @staticmethod
    def _save_trace(result: StateMachineResult, trace_path: Path | None) -> None:
        if trace_path is None:
            return
        trace_path.parent.mkdir(parents=True, exist_ok=True)
        trace_path.write_text(json.dumps(result.to_dict(), ensure_ascii=False, indent=2), encoding="utf-8")
