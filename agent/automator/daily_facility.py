"""Resumable Daily Routine Orchestrator with 06:00 server-clock ledger for 《星布谷地》."""
from __future__ import annotations

from dataclasses import asdict, dataclass
import datetime as dt
import json
from pathlib import Path
from typing import Any

from .capabilities import CapabilityError, TransportCapabilities
from .event_facility import EventAutomationFacility, find_safe_claim_button
from .state_machine import StateMachineEngine
from .states import GameState

DAILY_RESET_HOUR = 6


def server_day_key(now: dt.datetime | None = None) -> str:
    """Return canonical server day key (`YYYY-MM-DD`), rolling over at 06:00 UTC+8."""
    tz = dt.timezone(dt.timedelta(hours=8))
    current = now.astimezone(tz) if now is not None else dt.datetime.now(tz)
    if current.hour < DAILY_RESET_HOUR:
        current = current - dt.timedelta(days=1)
    return current.strftime("%Y-%m-%d")


@dataclass(frozen=True)
class DailyTaskSpec:
    task_id: str
    label: str
    tier: str  # "T0" | "T1" | "T2"
    target_state: GameState
    required_capabilities: tuple[str, ...]
    upstream_entry: str | None = None
    default_enabled: bool = True
    notes: str = ""


DAILY_CATALOG: tuple[DailyTaskSpec, ...] = (
    DailyTaskSpec("vip_card", "种星月卡每日领取", "T0", GameState.MAIN_HUD_HOME, ("click_ui",), "MaaPetit_DailyRoutine", True, "启动弹窗与月卡领奖"),
    DailyTaskSpec("claim_mail", "飞件箱一键领取", "T0", GameState.MAIL_BOX, ("press_key", "click_ui"), "MaaPetit_ClaimMail", True, "日常飞件 + 系统飞件，不删已读"),
    DailyTaskSpec("claim_events", "活动中心签到与免费领奖", "T0", GameState.ACTIVITY_CENTER, ("press_key", "click_ui"), "MaaPetit_ClaimEvents", True, "全活动页签动态扫描，禁补签禁氪金"),
    DailyTaskSpec("daily_shop", "奇物商城免费转盘券", "T0", GameState.SHOP_CURIO, ("press_key", "click_ui"), "MaaPetit_DailyRoutine", True, "0 消耗免费项，可选买星锚"),
    DailyTaskSpec("scarecrow_farm", "守耕稻草人委托浇水/收菜", "T1", GameState.SCARECROW_FARM, ("press_key", "click_ui", "move_3d"), "MaaPetit_DailyRoutine", True, "云果/绵朵莉自动浇水委托与收菜"),
    DailyTaskSpec("star_express", "星订单本星接单与评价领奖", "T1", GameState.STAR_EXPRESS, ("press_key", "click_ui"), "MaaPetit_DailyRoutine", True, "本星 3 单接取与评价领奖"),
    DailyTaskSpec("crop_market", "格连菜市查价与阈值出货", "T1", GameState.CROP_MARKET, ("press_key", "click_ui"), "MaaPetit_CropMarket", True, "14 种作物早/午/晚市比价"),
    DailyTaskSpec("claim_bazaar_daily", "星空街市每日交游与免费转盘", "T1", GameState.BAZAAR_GUIDE, ("press_key", "click_ui", "move_3d"), "MaaPetit_ClaimBazaarDaily", True, "抵达街市 + 每日交游 + 免费转盘"),
    DailyTaskSpec("daily_cooking", "日常快捷烹饪（便携餐食/订单菜）", "T1", GameState.COOKING_STATION, ("press_key", "click_ui", "move_3d"), None, False, "上游未独立封装：按菜谱自动烹饪 1~3 份"),
    DailyTaskSpec("daily_crafting", "日常创想台制作任务", "T1", GameState.CRAFTING_STATION, ("press_key", "click_ui", "move_3d"), None, False, "上游未独立封装：完成创想制造轮替日常"),
    DailyTaskSpec("claim_footprints", "络米足迹手册与每日轮替领奖", "T0", GameState.FOOTPRINTS_BOOK, ("press_key", "click_ui"), "MaaPetit_ClaimFootprints", True, "领取已完成足迹/奇季/成就"),
    DailyTaskSpec("claim_encyclopedia", "万象收藏图鉴红点领奖", "T0", GameState.ENCYCLOPEDIA, ("press_key", "click_ui"), "MaaPetit_ClaimEncyclopedia", True, "扫图鉴 6 大分类里程碑与胶囊礼"),
    DailyTaskSpec("rebel_stone", "热贝尔每日开石（3次）", "T2", GameState.MAP_OVERLAY, ("press_key", "click_ui", "move_3d"), "MaaPetit_DailyRoutine", False, "定位热贝尔并完成每日 3 次开石"),
    DailyTaskSpec("npc_social", "友邻日常闲聊/赠礼", "T2", GameState.MAP_OVERLAY, ("press_key", "click_ui", "move_3d"), "MaaPetit_DailyRoutine", False, "按喜好表避雷赠礼与对话"),
    DailyTaskSpec("luca_tree", "露卡树日常浇灌检查", "T2", GameState.MAP_OVERLAY, ("press_key", "click_ui", "move_3d"), "MaaPetit_DailyRoutine", False, "检查露卡树浇灌状态"),
)


@dataclass(frozen=True)
class DailyPlanItem:
    task_id: str
    label: str
    tier: str
    enabled: bool
    already_done: bool
    executable_on_backend: bool
    missing_capabilities: list[str]
    target_state: str
    notes: str

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


class DailyLedger:
    """Persistent per-server-day completion ledger (06:00 rollover)."""

    def __init__(self, path: Path) -> None:
        self.path = path
        self._data: dict[str, dict[str, Any]] = {}
        self._load()

    def _load(self) -> None:
        if self.path.is_file():
            try:
                raw = json.loads(self.path.read_text(encoding="utf-8"))
                if isinstance(raw, dict):
                    self._data = raw
            except Exception:
                self._data = {}

    def _save(self) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        tmp = self.path.with_suffix(".tmp")
        tmp.write_text(json.dumps(self._data, ensure_ascii=False, indent=2), encoding="utf-8")
        tmp.replace(self.path)

    def is_done(self, task_id: str, *, day_key: str | None = None) -> bool:
        key = day_key or server_day_key()
        entry = (self._data.get(key) or {}).get(task_id)
        return bool(isinstance(entry, dict) and entry.get("status") == "done")

    def mark(self, task_id: str, *, status: str, summary: str = "", day_key: str | None = None) -> None:
        key = day_key or server_day_key()
        bucket = self._data.setdefault(key, {})
        bucket[task_id] = {
            "status": status,
            "summary": summary,
            "at": dt.datetime.now().astimezone().isoformat(timespec="seconds"),
        }
        self._save()

    def day_summary(self, *, day_key: str | None = None) -> dict[str, Any]:
        key = day_key or server_day_key()
        return {"day_key": key, "entries": dict(self._data.get(key) or {})}


class DailyOrchestrator:
    """Plans and executes the full daily routine with capability checking & resumable ledger."""

    def __init__(self, ledger: DailyLedger | None = None) -> None:
        self.ledger = ledger

    def build_plan(
        self,
        capabilities: TransportCapabilities,
        *,
        enabled_overrides: dict[str, bool] | None = None,
        day_key: str | None = None,
    ) -> dict[str, Any]:
        key = day_key or server_day_key()
        items: list[DailyPlanItem] = []
        for spec in DAILY_CATALOG:
            enabled = spec.default_enabled
            if enabled_overrides and spec.task_id in enabled_overrides:
                enabled = bool(enabled_overrides[spec.task_id])
            done = self.ledger.is_done(spec.task_id, day_key=key) if self.ledger else False
            missing = [cap for cap in spec.required_capabilities if not capabilities.supports(cap)]
            items.append(
                DailyPlanItem(
                    task_id=spec.task_id,
                    label=spec.label,
                    tier=spec.tier,
                    enabled=enabled,
                    already_done=done,
                    executable_on_backend=len(missing) == 0,
                    missing_capabilities=missing,
                    target_state=spec.target_state.value,
                    notes=spec.notes,
                )
            )
        runnable = [i for i in items if i.enabled and not i.already_done and i.executable_on_backend]
        blocked = [i for i in items if i.enabled and not i.already_done and not i.executable_on_backend]
        return {
            "day_key": key,
            "backend": capabilities.backend,
            "total_catalog": len(items),
            "runnable_count": len(runnable),
            "blocked_by_backend_count": len(blocked),
            "items": [i.to_dict() for i in items],
        }

    def run(
        self,
        engine: StateMachineEngine,
        *,
        task_ids: list[str] | None = None,
        dry_run: bool = False,
    ) -> dict[str, Any]:
        day = server_day_key()
        selected = set(task_ids) if task_ids else None
        results: list[dict[str, Any]] = []
        for spec in DAILY_CATALOG:
            if selected is not None and spec.task_id not in selected:
                continue
            if selected is None and not spec.default_enabled:
                continue
            if self.ledger and self.ledger.is_done(spec.task_id, day_key=day):
                results.append({"task_id": spec.task_id, "status": "skipped_already_done"})
                continue
            missing = [c for c in spec.required_capabilities if not engine.backend.capabilities.supports(c)]
            if missing:
                results.append(
                    {
                        "task_id": spec.task_id,
                        "status": "blocked_capability",
                        "missing_capabilities": missing,
                    }
                )
                continue
            if dry_run:
                results.append({"task_id": spec.task_id, "status": "planned", "target_state": spec.target_state.value})
                continue
            try:
                if spec.task_id == "claim_events":
                    ev = EventAutomationFacility().run(engine, max_scrolls=2, max_claims_per_tab=4)
                    if ev.get("ok") and self.ledger:
                        self.ledger.mark(spec.task_id, status="done", summary=f"claimed {ev.get('total_claims', 0)}", day_key=day)
                    results.append({"task_id": spec.task_id, "status": "done" if ev.get("ok") else "navigation_failed", "detail": ev})
                    continue

                nav = engine.navigate_to(spec.target_state, max_steps=6)
                if not nav.ok:
                    results.append({"task_id": spec.task_id, "status": "navigation_failed", "nav": nav.to_dict()})
                    continue

                claims = self._execute_in_screen_safe_claims(engine, spec.task_id)
                if self.ledger:
                    self.ledger.mark(
                        spec.task_id,
                        status="done",
                        summary=f"reached {spec.target_state.value}; claims={claims}",
                        day_key=day,
                    )
                results.append(
                    {
                        "task_id": spec.task_id,
                        "status": "reached_target",
                        "claims": claims,
                        "nav": nav.to_dict(),
                    }
                )
            except CapabilityError as err:
                results.append({"task_id": spec.task_id, "status": "blocked_capability", "error": str(err)})
        return {
            "ok": all(r["status"] in ("reached_target", "done", "planned", "skipped_already_done") for r in results),
            "day_key": day,
            "backend": engine.backend.capabilities.backend,
            "results": results,
        }

    def _execute_in_screen_safe_claims(self, engine: StateMachineEngine, task_id: str) -> int:
        """Execute strictly zero-spend claim taps once inside the target screen."""
        claims = 0
        if task_id == "claim_mail":
            # Sweep both 日常飞件 and 系统飞件 tabs; NEVER click 删除已读
            for tab_pt in ((132, 92), (372, 92)):
                engine.backend.click(*tab_pt, post_delay=0.6)
                _, boxes, obs = engine.observe()
                if obs.state == GameState.REWARD_POPUP:
                    engine.backend.click(640, 675, post_delay=0.5)
                    _, boxes, _ = engine.observe()
                btn = find_safe_claim_button(boxes, roi=(0, 560, 640, 160))
                if btn is not None:
                    engine.backend.click(*btn.center, post_delay=0.8)
                    claims += 1
                    _, _, after = engine.observe()
                    if after.state == GameState.REWARD_POPUP:
                        engine.backend.click(640, 675, post_delay=0.5)
            engine.navigate_to(GameState.MAIN_HUD_HOME, max_steps=4)
            return claims

        if task_id in ("claim_footprints", "claim_encyclopedia", "daily_shop", "star_express"):
            for _ in range(4):
                _, boxes, obs = engine.observe()
                if obs.state == GameState.REWARD_POPUP:
                    engine.backend.click(640, 675, post_delay=0.5)
                    continue
                roi = (0, 100, 1280, 620)
                btn = find_safe_claim_button(boxes, roi=roi)
                if btn is None:
                    break
                if task_id == "daily_shop" and "免费" not in btn.text and "0元" not in btn.text:
                    break
                engine.backend.click(*btn.center, post_delay=0.7)
                claims += 1
            engine.navigate_to(GameState.MAIN_HUD_HOME, max_steps=4)
            return claims

        return claims
