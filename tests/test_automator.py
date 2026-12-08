"""Unit tests for agent.automator (state machine, daily/event/story/homestead facilities)."""
from __future__ import annotations

import datetime as dt
import json
from pathlib import Path
import sys
import tempfile
import unittest

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
AGENT = ROOT / "agent"
for p in (str(ROOT), str(AGENT)):
    if p not in sys.path:
        sys.path.insert(0, p)

from automator.capabilities import (
    AdbTouchBackend,
    CapabilityError,
    IdleGuardedForegroundBackend,
    InputBackend,
    TransportCapabilities,
    Win32StrictBackgroundBackend,
    describe_transport,
)
from automator.daily_facility import DailyLedger, DailyOrchestrator, server_day_key
from automator.event_facility import EventAutomationFacility, EventTabClassifier, find_safe_claim_button
from automator.homestead import (
    HomesteadBlueprint,
    HomesteadBuilderFacility,
    HomesteadPlanner,
    PlacementSpec,
    TerrainOp,
    ZoneSpec,
    starter_island_blueprint,
)
from automator.state_machine import StateMachineEngine, build_default_state_graph
from automator.states import GameState, OCRBox, QuestHudInfo, ScreenClassifier
from automator.story_facility import DialogueFacility, QuestParser, QuestVerb, StoryQuestFacility
from no_steal import ForegroundRequiredError


class FakeFullBackend(InputBackend):
    """Simulated zero-steal full-capability backend driven by a scripted state callback."""

    def __init__(self, on_action):
        self.on_action = on_action
        self.events: list[tuple] = []
        self.capabilities = TransportCapabilities(
            backend="fake_adb_touch",
            zero_mouse_steal=True,
            zero_focus_steal=True,
            can_screencap=True,
            can_click_ui=True,
            can_mouse_primary=True,
            can_press_key=True,
            can_move_3d=True,
            can_steer_camera=True,
            can_drag_ui=True,
            requires_elevation=False,
        )

    def capture(self):
        return np.full((720, 1280, 3), 120, dtype=np.uint8)

    def click(self, x: int, y: int, *, hold_ms: int = 60, post_delay: float = 0.0) -> bool:
        self.events.append(("click", x, y))
        self.on_action("click", (x, y))
        return True

    def drag(self, x1: int, y1: int, x2: int, y2: int, *, duration_ms: int = 260, post_delay: float = 0.0) -> bool:
        self.events.append(("drag", x1, y1, x2, y2))
        self.on_action("drag", (x1, y1, x2, y2))
        return True

    def press_key(self, key_name: str, *, hold_ms: int = 70, post_delay: float = 0.0) -> bool:
        self.events.append(("press", key_name))
        self.on_action("press", key_name)
        return True

    def move_3d(self, dx: float, dy: float, *, duration_s: float = 0.5, sprint: bool = False) -> bool:
        self.events.append(("move_3d", dx, dy, sprint))
        self.on_action("move_3d", (dx, dy))
        return True

    def steer_camera(self, yaw_px: int, pitch_px: int = 0) -> bool:
        self.events.append(("steer", yaw_px, pitch_px))
        self.on_action("steer", (yaw_px, pitch_px))
        return True


class CapabilitiesTests(unittest.TestCase):
    def test_win32_strict_bg_capabilities_and_refusals(self):
        bg = Win32StrictBackgroundBackend(elevated=True, ui_cursor_unlocked=False)
        self.assertTrue(bg.capabilities.zero_mouse_steal)
        self.assertTrue(bg.capabilities.zero_focus_steal)
        self.assertTrue(bg.capabilities.can_screencap)
        self.assertTrue(bg.capabilities.can_mouse_primary)
        self.assertFalse(bg.capabilities.can_press_key)
        self.assertFalse(bg.capabilities.can_move_3d)
        with self.assertRaises(CapabilityError):
            bg.press_key("phone")
        with self.assertRaises(CapabilityError):
            bg.move_3d(0.0, 1.0)

    def test_adb_touch_capabilities_full_zero_steal(self):
        caps = describe_transport("adb_touch")
        self.assertTrue(caps.zero_mouse_steal)
        self.assertTrue(caps.zero_focus_steal)
        self.assertFalse(caps.requires_elevation)
        for req in ("screencap", "click_ui", "mouse_primary", "press_key", "move_3d", "steer_camera", "drag_ui"):
            self.assertTrue(caps.supports(req), req)

    def test_idle_foreground_refused_under_strict_no_steal(self):
        with self.assertRaises(ForegroundRequiredError):
            IdleGuardedForegroundBackend(armed=True)

    def test_adb_joystick_move_3d(self):
        calls = []

        class _Job:
            succeeded = True

            def wait(self):
                return self

        class _Ctrl:
            def post_swipe(self, x1, y1, x2, y2, dur):
                calls.append(("swipe", x1, y1, x2, y2, dur))
                return _Job()

        adb = AdbTouchBackend(controller=_Ctrl())
        ok = adb.move_3d(1.0, 0.0, duration_s=0.5)
        self.assertTrue(ok)
        self.assertEqual(len(calls), 1)
        self.assertEqual(calls[0][0], "swipe")
        self.assertGreater(calls[0][3], calls[0][1])  # moving right (+X)
        self.assertEqual(calls[0][2], 520)
        self.assertEqual(calls[0][4], 520)
        self.assertEqual(calls[0][5], 500)


class ScreenClassifierTests(unittest.TestCase):
    def setUp(self):
        self.clf = ScreenClassifier()
        self.mid_frame = np.full((720, 1280, 3), 120, dtype=np.uint8)

    def test_classify_live_bazaar_hud_with_quest_and_interact(self):
        # Paint dark charcoal pill behind interact prompt ROI
        frame = self.mid_frame.copy()
        frame[395:435, 830:1060] = (45, 45, 45)
        boxes = [
            OCRBox("Esc", (25, 10, 35, 22)),
            OCRBox("50ms", (32, 65, 45, 18)),
            OCRBox("Alt 显示鼠标", (10, 695, 95, 20)),
            OCRBox("魔发小铺开业", (45, 165, 115, 24)),
            OCRBox("尝试用鲜花染发（0/1）", (52, 198, 175, 24)),
            OCRBox("妮妙", (890, 405, 50, 26)),
            OCRBox("当前无法这么做", (560, 175, 160, 30)),
            OCRBox("离开", (855, 65, 36, 20)),
            OCRBox("活动中心", (915, 65, 58, 20)),
            OCRBox("星海唤舟", (985, 65, 58, 20)),
            OCRBox("街市导览", (1120, 65, 58, 20)),
            OCRBox("F5", (1128, 18, 24, 18)),
            OCRBox("背包", (1205, 65, 36, 20)),
            OCRBox("Tab", (1195, 595, 32, 18)),
        ]
        obs = self.clf.classify(frame, boxes)
        self.assertEqual(obs.state, GameState.MAIN_HUD_BAZAAR)
        self.assertEqual(obs.location, "bazaar")
        self.assertTrue(obs.cursor_locked)
        self.assertEqual(obs.ping_ms, 50)
        self.assertEqual(obs.toast_text, "当前无法这么做")
        self.assertIsNotNone(obs.active_quest)
        self.assertEqual(obs.active_quest.title, "魔发小铺开业")
        self.assertEqual(obs.active_quest.current, 0)
        self.assertEqual(obs.active_quest.total, 1)
        self.assertIsNotNone(obs.interact_prompt)
        self.assertEqual(obs.interact_prompt.target, "妮妙")

    def test_classify_dialogue_and_homestead_and_overlays(self):
        # Warm cream dialogue bubble
        dlg_frame = self.mid_frame.copy()
        dlg_frame[530:685, 355:925] = (195, 232, 242)  # BGR warm cream
        obs_dlg = self.clf.classify(
            dlg_frame,
            [
                OCRBox("妮妙", (370, 488, 54, 32)),
                OCRBox("在施展美丽的魔法之前", (385, 575, 260, 30)),
            ],
        )
        self.assertEqual(obs_dlg.state, GameState.DIALOGUE_TEXT)
        self.assertEqual(obs_dlg.dialogue_speaker, "妮妙")

        obs_build = self.clf.classify(self.mid_frame, ["星球建设", "家园布置", "网格吸附", "区域负荷 120/1000"])
        self.assertEqual(obs_build.state, GameState.HOMESTEAD_BUILD_MODE)

        obs_terrain = self.clf.classify(self.mid_frame, ["地形改造", "铺设道路", "建造桥梁"])
        self.assertEqual(obs_terrain.state, GameState.HOMESTEAD_TERRAIN_MODE)

        obs_phone = self.clf.classify(self.mid_frame, ["奇物商城", "星海唤舟", "络米足迹", "星球建设", "米友家装"])
        self.assertEqual(obs_phone.state, GameState.PHONE_MENU)

        obs_exit = self.clf.classify(self.mid_frame, ["确定退出游戏？", "取消", "确认"])
        self.assertEqual(obs_exit.state, GameState.EXIT_CONFIRM)


class StateMachineTests(unittest.TestCase):
    def test_bfs_routes_and_capability_blocking(self):
        graph = build_default_state_graph()
        adb_caps = describe_transport("adb_touch")
        path = graph.find_path(GameState.MAIN_HUD_HOME, GameState.HOMESTEAD_TERRAIN_MODE, capabilities=adb_caps)
        self.assertIsNotNone(path)
        self.assertEqual([e.dst for e in path], [GameState.PHONE_MENU, GameState.HOMESTEAD_BUILD_MODE, GameState.HOMESTEAD_TERRAIN_MODE])

        win_bg_caps = describe_transport("win32_strict_bg", elevated=True, ui_cursor_unlocked=False)
        blocked = graph.find_path(GameState.MAIN_HUD_HOME, GameState.MAIL_BOX, capabilities=win_bg_caps)
        self.assertIsNone(blocked)

    def test_engine_executes_multi_hop_navigation_and_saves_trace(self):
        state_box = {"cur": GameState.MAIN_HUD_HOME}

        def on_action(kind, arg):
            if state_box["cur"] == GameState.MAIN_HUD_HOME and kind == "press" and arg == "phone":
                state_box["cur"] = GameState.PHONE_MENU
            elif state_box["cur"] == GameState.PHONE_MENU and kind == "click":
                state_box["cur"] = GameState.HOMESTEAD_BUILD_MODE

        def fake_ocr(_frame):
            if state_box["cur"] == GameState.MAIN_HUD_HOME:
                return [OCRBox("Esc"), OCRBox("背包"), OCRBox("星湾")]
            if state_box["cur"] == GameState.PHONE_MENU:
                return [
                    OCRBox("奇物商城", (100, 200, 80, 30)),
                    OCRBox("络米足迹", (200, 200, 80, 30)),
                    OCRBox("星海唤舟", (300, 200, 80, 30)),
                    OCRBox("星球建设", (220, 340, 90, 30)),
                ]
            return [OCRBox("星球建设"), OCRBox("家园布置"), OCRBox("自由摆放")]

        backend = FakeFullBackend(on_action)
        engine = StateMachineEngine(backend, fake_ocr)
        with tempfile.TemporaryDirectory() as td:
            trace = Path(td) / "trace.json"
            res = engine.navigate_to(GameState.HOMESTEAD_BUILD_MODE, max_steps=6, trace_path=trace)
            self.assertTrue(res.ok)
            self.assertEqual(res.final_state, GameState.HOMESTEAD_BUILD_MODE.value)
            self.assertEqual(len(res.steps), 2)
            self.assertTrue(trace.is_file())
            saved = json.loads(trace.read_text(encoding="utf-8"))
            self.assertTrue(saved["ok"])


class GameplayFacilitiesTests(unittest.TestCase):
    def test_daily_ledger_rollover_at_0600_and_plan(self):
        tz = dt.timezone(dt.timedelta(hours=8))
        self.assertEqual(server_day_key(dt.datetime(2026, 12, 7, 5, 59, tzinfo=tz)), "2026-12-06")
        self.assertEqual(server_day_key(dt.datetime(2026, 12, 7, 6, 0, tzinfo=tz)), "2026-12-07")

        with tempfile.TemporaryDirectory() as td:
            ledger = DailyLedger(Path(td) / "daily_ledger.json")
            ledger.mark("claim_mail", status="done", day_key="2026-12-07")
            self.assertTrue(ledger.is_done("claim_mail", day_key="2026-12-07"))
            self.assertFalse(ledger.is_done("claim_mail", day_key="2026-12-08"))

            orch = DailyOrchestrator(ledger=ledger)
            plan_adb = orch.build_plan(describe_transport("adb_touch"), day_key="2026-12-07")
            self.assertGreater(plan_adb["runnable_count"], 5)
            self.assertEqual(plan_adb["blocked_by_backend_count"], 0)

            plan_pc_bg = orch.build_plan(describe_transport("win32_strict_bg", elevated=True), day_key="2026-12-07")
            self.assertGreater(plan_pc_bg["blocked_by_backend_count"], 5)

    def test_event_classifier_and_anti_spend_guard(self):
        clf = EventTabClassifier()
        self.assertEqual(clf.classify("树下七日七盏茶").category, "sign_in")
        self.assertTrue(clf.classify("树下七日七盏茶").safe_to_auto_claim)
        self.assertEqual(clf.classify("首充特惠礼包").category, "paid_or_gacha_skip")
        self.assertFalse(clf.classify("首充特惠礼包").safe_to_auto_claim)

        boxes = [
            OCRBox("补签", (500, 400, 80, 40)),
            OCRBox("购买礼包", (600, 400, 90, 40)),
            OCRBox("已领取", (700, 400, 80, 40)),
            OCRBox("一键领取", (820, 560, 120, 45)),
        ]
        safe = find_safe_claim_button(boxes)
        self.assertIsNotNone(safe)
        self.assertEqual(safe.text, "一键领取")

    def test_story_quest_parser_and_dialogue_safety(self):
        parser = QuestParser()
        obj = parser.parse(QuestHudInfo("魔发小铺开业", "尝试用鲜花染发（0/1）", 0, 1), nearby_interact="妮妙")
        self.assertIsNotNone(obj)
        self.assertEqual(obj.verb, QuestVerb.DYE_OR_DRESS)
        self.assertEqual(obj.target, "妮妙")
        self.assertFalse(obj.completed)

        obj2 = parser.parse(QuestHudInfo("家园扩建", "在庭院摆放 3 件家具（1/3）"))
        self.assertEqual(obj2.verb, QuestVerb.PLACE_FURNITURE)
        self.assertEqual((obj2.current, obj2.total), (1, 3))

        dlg = DialogueFacility()
        picked = dlg.choose_option(
            [OCRBox("先不了", (900, 200, 120, 40)), OCRBox("试试鲜花染发", (900, 260, 140, 40))],
            prefer_keywords=("染发",),
        )
        self.assertIsNotNone(picked)
        self.assertEqual(picked.text, "试试鲜花染发")

    def test_homestead_blueprint_validation_bom_and_resumable_builder(self):
        bp = starter_island_blueprint()
        self.assertEqual(bp.validate(), [])

        # Inject collision and bad rotation to verify validator catches them
        bad = HomesteadBlueprint(
            name="bad-test",
            grid_width=20,
            grid_height=20,
            max_total_load=10,
            zones=[ZoneSpec("z1", "区1", 0, 0, 10, 10, max_load=8)],
            terrain_ops=[TerrainOp("t1", "invalid_kind", 0, 0, 2, 2)],
            placements=[
                PlacementSpec("p1", "暖光路灯", "灯具", 2, 2, 2, 2, 45, "z1", 6),
                PlacementSpec("p2", "花藤长椅", "桌椅", 3, 3, 2, 1, 0, "z1", 6),
            ],
        )
        errs = bad.validate()
        self.assertTrue(any("类型无效" in e for e in errs))
        self.assertTrue(any("不是 90° 倍数" in e for e in errs))
        self.assertTrue(any("网格冲突" in e for e in errs))
        self.assertTrue(any("总负荷" in e for e in errs))

        planner = HomesteadPlanner()
        plan = planner.plan(
            bp,
            describe_transport("adb_touch"),
            owned_inventory={"暖光路灯": 1, "守耕稻草人": 1},
            completed_ids={"path-main-ns"},
        )
        self.assertTrue(plan.valid)
        self.assertTrue(plan.executable_on_backend)
        self.assertEqual(plan.bom_missing["暖光路灯"], 1)  # need 2, own 1
        self.assertNotIn("守耕稻草人", plan.bom_missing)
        self.assertEqual(len(plan.pending_terrain_ops), len(bp.terrain_ops) - 1)

        # End-to-end resumable builder execution on simulated ADB backend
        with tempfile.TemporaryDirectory() as td:
            ckpt = Path(td) / "homestead_ckpt.json"
            tiny_bp = HomesteadBlueprint(
                name="mini-island",
                grid_width=20,
                grid_height=20,
                max_total_load=100,
                zones=[ZoneSpec("z1", "前院", 0, 0, 19, 19, max_load=100)],
                placements=[
                    PlacementSpec("lamp-1", "暖光路灯", "灯具", 4, 4, 1, 1, 90, "z1", 5),
                    PlacementSpec("lamp-2", "暖光路灯", "灯具", 8, 4, 1, 1, 0, "z1", 5),
                ],
            )
            backend = FakeFullBackend(lambda k, a: None)
            engine = StateMachineEngine(
                backend,
                lambda _f: [
                    OCRBox("星球建设", (20, 20, 80, 30)),
                    OCRBox("家园布置", (110, 20, 80, 30)),
                    OCRBox("灯具", (100, 620, 60, 30)),
                    OCRBox("暖光路灯", (260, 620, 90, 30)),
                ],
            )
            builder = HomesteadBuilderFacility(checkpoint_path=ckpt)
            res1 = builder.execute_batch(engine, tiny_bp, max_items=1)
            self.assertTrue(res1["ok"])
            self.assertEqual(res1["placed_now"], ["lamp-1"])
            res2 = builder.execute_batch(engine, tiny_bp, max_items=5)
            self.assertTrue(res2["ok"])
            self.assertEqual(res2["placed_now"], ["lamp-2"])
            self.assertEqual(res2["completed_total"], 2)

    def test_splash_eula_and_mumu_dynamic_adb_resolution(self):
        from unittest.mock import patch
        import headless

        clf = ScreenClassifier()
        splash = clf.classify(
            None,
            [
                OCRBox("抵制不良游戏，拒绝盗版游戏，注意自我保护，谨防受骗上当。", (116, 596, 1038, 19)),
                OCRBox("CNRELAndroid1.0.0_R1661945", (21, 701, 373, 17)),
            ],
        )
        self.assertEqual(splash.state, GameState.LOADING)

        eula = clf.classify(
            None,
            [
                OCRBox("用户协议和隐私政策提示", (460, 158, 360, 32)),
                OCRBox("拒绝", (412, 504, 80, 45)),
                OCRBox("接受", (786, 505, 76, 41)),
            ],
        )
        self.assertEqual(eula.state, GameState.LOGIN_SCREEN)

        # Android 3D Home HUD with quest referencing "星订单" + top-right HUD icons must NOT misclassify as PHONE_MENU
        android_hud = clf.classify(
            None,
            [
                OCRBox("166ms", (33, 72, 61, 19)),
                OCRBox("各种赚钱小妙招", (56, 168, 168, 34)),
                OCRBox("向格连出售生物（(0/10)", (60, 213, 222, 26)),
                OCRBox("完成一次星订单(0/1）", (57, 273, 213, 31)),
                OCRBox("活动中心", (856, 70, 72, 22)),
                OCRBox("星海唤舟", (937, 70, 72, 22)),
                OCRBox("络米足迹", (1104, 70, 72, 22)),
                OCRBox("背包", (1205, 71, 35, 20)),
                OCRBox("UID: 104895187", (1124, 701, 116, 17)),
            ],
        )
        self.assertEqual(android_hud.state, GameState.MAIN_HUD_HOME)
        self.assertIsNotNone(android_hud.active_quest)
        self.assertEqual(android_hud.active_quest.title, "各种赚钱小妙招")
        self.assertEqual(android_hud.active_quest.current, 0)
        self.assertEqual(android_hud.active_quest.total, 10)

        # Live Android 小栖地 screen must classify as HOMESTEAD_BUILD_MODE (NOT MAIN_HUD_HOME)
        xiaoxidi = clf.classify(
            None,
            [
                OCRBox("小栖地", (120, 30, 70, 29)),
                OCRBox("星蓝图", (345, 31, 71, 28)),
                OCRBox("装饰能力", (950, 23, 86, 29)),
                OCRBox("悠然野餐地", (120, 250, 104, 23)),
                OCRBox("UID:104895187", (1124, 700, 118, 18)),
            ],
        )
        self.assertEqual(xiaoxidi.state, GameState.HOMESTEAD_BUILD_MODE)

        # Live Android 备忘录 screen must classify as MEMO_QUEST_LOG (NOT DIALOGUE_CHOICE)
        memo = clf.classify(
            None,
            [
                OCRBox("主要备忘", (120, 35, 90, 28)),
                OCRBox("故事备忘", (25, 150, 75, 25)),
                OCRBox("生活备忘", (25, 260, 75, 25)),
                OCRBox("取消追踪", (1070, 610, 110, 30)),
            ],
        )
        self.assertEqual(memo.state, GameState.MEMO_QUEST_LOG)

        # Live Android HUD rendered over ghosted Phone icons must classify as MAIN_HUD_HOME
        hud_over_ghost_phone = clf.classify(
            None,
            [
                OCRBox("67ms", (34, 72, 55, 19)),
                OCRBox("各种赚钱小妙招", (58, 172, 166, 27)),
                OCRBox("向格连出售生物((0/10))", (58, 209, 224, 30)),
                OCRBox("奇物商城", (160, 310, 70, 20)),
                OCRBox("万象收藏", (160, 420, 70, 20)),
                OCRBox("星海唤舟", (270, 310, 70, 20)),
                OCRBox("活动中心", (856, 70, 72, 22)),
                OCRBox("背包", (1205, 71, 35, 20)),
            ],
        )
        self.assertEqual(hud_over_ghost_phone.state, GameState.MAIN_HUD_HOME)

        # Live Android Backpack over ghosted Phone + HUD must classify as BACKPACK
        backpack_over_ghost = clf.classify(
            None,
            [
                OCRBox("67ms", (34, 72, 55, 19)),
                OCRBox("便携餐食包", (105, 650, 110, 26)),
                OCRBox("默认顺序", (950, 650, 100, 26)),
                OCRBox("奇物商城", (160, 310, 70, 20)),
                OCRBox("万象收藏", (160, 420, 70, 20)),
                OCRBox("星海唤舟", (270, 310, 70, 20)),
            ],
        )
        self.assertEqual(backpack_over_ghost.state, GameState.BACKPACK)

        # Live Android HUD over ghosted Backpack ("默认顺序" still in background while top-right HUD is on top)
        hud_over_ghost_backpack = clf.classify(
            None,
            [
                OCRBox("66ms", (37, 72, 53, 19)),
                OCRBox("各种赚钱小妙招", (26, 166, 204, 35)),
                OCRBox("向格连出售生物((0/10)", (22, 207, 260, 35)),
                OCRBox("活动中心", (853, 67, 76, 26)),
                OCRBox("星海唤舟", (936, 68, 73, 24)),
                OCRBox("络米足迹", (1102, 68, 74, 24)),
                OCRBox("背包", (1204, 72, 37, 20)),
                OCRBox("默认顺序八", (954, 660, 111, 24)),
                OCRBox("04895187", (218, 165, 74, 15)),
                OCRBox("UID:104895187", (1120, 696, 124, 23)),
            ],
        )
        self.assertEqual(hud_over_ghost_backpack.state, GameState.MAIN_HUD_HOME)
        self.assertEqual(hud_over_ghost_backpack.uid, "104895187")

        # Genuine live Android Phone with clock 19:51 classifies as PHONE_MENU
        genuine_phone = clf.classify(
            None,
            [
                OCRBox("19:51", (150, 52, 65, 22)),
                OCRBox("Oxyoda", (150, 95, 95, 24)),
                OCRBox("奇物商城", (160, 220, 70, 20)),
                OCRBox("星海唤舟", (270, 220, 70, 20)),
                OCRBox("活动中心", (380, 220, 70, 20)),
                OCRBox("万象收藏", (160, 350, 70, 20)),
            ],
        )
        self.assertEqual(genuine_phone.state, GameState.PHONE_MENU)

        # Sell quest parsing ("向格连出售生物（0/10）")
        sell_obj = QuestParser().parse(QuestHudInfo("各种赚钱小妙招", "向格连出售生物（0/10）", 0, 10))
        self.assertIsNotNone(sell_obj)
        self.assertEqual(sell_obj.verb, QuestVerb.SELL_TRADE)
        self.assertEqual(sell_obj.target, "格连")

        # Tutorial spotlight "跳过" auto-dismiss during navigate_to
        tut_state = {"dismissed": False, "closed": False}

        def tut_action(kind, arg):
            if kind == "click" and arg[0] > 1100 and arg[1] > 600:
                tut_state["dismissed"] = True
            elif tut_state["dismissed"] and kind in ("click", "press"):
                tut_state["closed"] = True

        def tut_ocr(_frame):
            if tut_state["closed"]:
                return [OCRBox("活动中心", (856, 70, 72, 22)), OCRBox("背包", (1205, 71, 35, 20))]
            boxes = [OCRBox("万象收藏", (60, 40, 90, 26)), OCRBox("当前收藏值", (40, 580, 95, 24))]
            if not tut_state["dismissed"]:
                boxes.append(OCRBox("跳过", (1120, 645, 100, 45)))
            return boxes

        tut_engine = StateMachineEngine(FakeFullBackend(tut_action), tut_ocr)
        tut_res = tut_engine.navigate_to(GameState.MAIN_HUD_HOME, max_steps=4)
        self.assertTrue(tut_res.ok)
        self.assertTrue(tut_state["dismissed"])

        with tempfile.TemporaryDirectory() as td:
            mgr = Path(td) / "nx_main" / "MuMuManager.exe"
            mgr.parent.mkdir(parents=True)
            mgr.write_text("", encoding="utf-8")

            fake_proc = type(
                "P",
                (),
                {
                    "stdout": json.dumps(
                        {
                            "index": "1",
                            "is_android_started": True,
                            "adb_host_ip": "127.0.0.1",
                            "adb_port": 16417,
                        }
                    )
                },
            )()
            with patch.object(headless.subprocess, "run", return_value=fake_proc):
                serial, err = headless.resolve_mumu_adb_serial(td, 1)
            self.assertEqual(serial, "127.0.0.1:16417")
            self.assertEqual(err, "")

    def test_autonomous_facilities_beacon_merchant_farming_and_autopilot(self):
        from automator.farming_facility import parse_wentian_ocr
        from automator.merchant_facility import (
            MerchantAndShopFacility,
            detect_occupied_grid_slots,
            extract_coin_balance,
        )
        from automator.navigator import detect_cyan_beacon, extract_map_pins
        from automator.player_loop import classify_memo_quest

        # 1. Cyan 3D beacon detection with frame-diff ghost suppression
        prev = np.zeros((720, 1280, 3), dtype=np.uint8)
        # Old ghost cyan circle at (500, 200)
        prev[185:215, 485:515] = (235, 220, 40)  # BGR cyan (H~93)
        cur = prev.copy()
        # New live cyan circle moved to (900, 260)
        cur[245:275, 885:915] = (235, 220, 40)
        bcn = detect_cyan_beacon(cur, prev)
        self.assertIsNotNone(bcn)
        self.assertEqual(bcn[2], "fresh")
        self.assertAlmostEqual(bcn[0], 900, delta=6)
        self.assertAlmostEqual(bcn[1], 260, delta=6)

        # 2. Map pin extraction
        pxy, txy = extract_map_pins(
            [OCRBox("Oxyoda", (810, 310, 80, 26)), OCRBox("格连", (610, 305, 55, 26))],
            "格连",
        )
        self.assertEqual(pxy, (850, 323))
        self.assertEqual(txy, (637, 352))

        # 3. Merchant grid slot occupancy + yellow padlock skip + coin balance + safe category guard
        grid_frame = np.full((720, 1280, 3), (222, 232, 236), dtype=np.uint8)  # uniform cream background
        # Paint 1 unlocked colorful creature in slot (875, 115)
        grid_frame[95:135, 855:895] = (40, 130, 220)
        # Paint 1 locked item in slot (955, 115) with yellow padlock at bottom-left
        grid_frame[95:135, 935:975] = (60, 180, 90)
        grid_frame[119:147, 923:951] = (20, 210, 245)  # BGR yellow padlock
        slots = detect_occupied_grid_slots(grid_frame, skip_locked=True)
        self.assertEqual(slots, [(875, 115)])
        self.assertEqual(extract_coin_balance([OCRBox("1,450", (1070, 18, 70, 30))]), 1450)

        # Safety guard refuses selling protected 消耗品 category
        dummy_engine = StateMachineEngine(FakeFullBackend(lambda k, a: None), lambda _f: [])
        guard = MerchantAndShopFacility().sell_category_items(dummy_engine, category="消耗品", max_count=5)
        self.assertFalse(guard.ok)
        self.assertIn("安全护栏", guard.detail)

        # 4. 问田 farming OCR parser
        farm = parse_wentian_ocr(
            [
                OCRBox("种植能力"),
                OCRBox("等级2"),
                OCRBox("星球已种植耕地：17/35"),
                OCRBox("在星球收获20个作物（0/20）"),
                OCRBox("进行中"),
            ]
        )
        self.assertEqual(farm.farming_level, 2)
        self.assertEqual((farm.planted_plots, farm.max_plots, farm.empty_plot_quota), (17, 35, 18))
        self.assertEqual((farm.task_current, farm.task_total), (0, 20))

        # 5. Memo quest autonomous goal classification (actionable vs cross-day deferred)
        q_sell = classify_memo_quest("故事备忘", "各种赚钱小妙招", ["向格连出售生物（0/10）", "完成一次高价收购家具（0/1）"])
        self.assertEqual(q_sell.action_kind, "sell_creatures")
        self.assertEqual(q_sell.target_npc, "格连")
        self.assertEqual(q_sell.remaining_count, 10)

        q_cross = classify_memo_quest("故事备忘", "云果的种植小课堂", ["跨天", "等待明天，收获水稻"])
        self.assertTrue(q_cross.cross_day)
        self.assertEqual(q_cross.action_kind, "deferred_cross_day")

        q_talk = classify_memo_quest("生活备忘", "提升友邻亲密度", ["与莫白聊一聊，已定居的友邻"])
        self.assertEqual(q_talk.action_kind, "talk_npc")
        self.assertEqual(q_talk.target_npc, "莫白")

        # 6. ScreenClassifier new states: MERCHANT_SELL & WENTIAN_FARMING
        clf = ScreenClassifier()
        s_sell = clf.classify(None, [OCRBox("格连商店"), OCRBox("买东西"), OCRBox("选择出售物品"), OCRBox("默认顺序")])
        self.assertEqual(s_sell.state, GameState.MERCHANT_SELL)
        s_farm = clf.classify(None, [OCRBox("种植能力"), OCRBox("种植课题"), OCRBox("星球已种植耕地：17/35")])
        self.assertEqual(s_farm.state, GameState.WENTIAN_FARMING)

        # 7. Live NPC dialogue choice pills drawn over ghosted Merchant Sell must classify as DIALOGUE_CHOICE
        dlg_over_sell = clf.classify(
            None,
            [
                OCRBox("格连商店", (73, 0, 95, 18)),
                OCRBox("选择出售物品", (601, 644, 140, 28)),
                OCRBox("关于友邻服饰。", (920, 97, 145, 28)),
                OCRBox("高价收购家具?", (920, 165, 146, 26)),
                OCRBox("我想买点什么。", (920, 230, 148, 28)),
                OCRBox("我要卖东西。", (918, 292, 128, 30)),
            ],
        )
        self.assertEqual(dlg_over_sell.state, GameState.DIALOGUE_CHOICE)
        self.assertIn("高价收购家具?", dlg_over_sell.dialogue_choices)

        # 8. Live overworld HUD rendered over ghosted dialogue choices must classify as MAIN_HUD_HOME
        hud_over_ghost_dlg = clf.classify(
            None,
            [
                OCRBox("活动中心", (856, 70, 72, 22)),
                OCRBox("星海唤舟", (937, 70, 72, 22)),
                OCRBox("络米足迹", (1104, 70, 72, 22)),
                OCRBox("背包", (1205, 71, 35, 20)),
                OCRBox("高价收购家具?", (920, 165, 146, 26)),
                OCRBox("找你聊聊天！", (918, 360, 123, 27)),
            ],
        )
        self.assertEqual(hud_over_ghost_dlg.state, GameState.MAIN_HUD_HOME)

        # 9. Live overworld HUD with ping_ms + UID when passing speech bubbles occlude top-right HUD icons
        hud_ping_over_ghost_dlg = clf.classify(
            None,
            [
                OCRBox("42ms", (36, 72, 52, 19)),
                OCRBox("高价收", (920, 165, 80, 26)),
                OCRBox("我要卖东西。", (918, 292, 128, 30)),
                OCRBox("UID: 104895187", (1120, 696, 122, 23)),
            ],
        )
        self.assertEqual(hud_ping_over_ghost_dlg.state, GameState.MAIN_HUD_HOME)

        # 10. Day-2 unlocked farming & eco house quests + meter-distance parser + overnight trail immunity
        from automator.states import extract_beacon_distance_m

        self.assertEqual(extract_beacon_distance_m([OCRBox("5米", (540, 537, 45, 13)), OCRBox("18米", (610, 320, 45, 18))]), 5)
        q_harvest = classify_memo_quest("故事备忘", "云果的种植小课堂", ["收获成熟的水稻"])
        self.assertFalse(q_harvest.cross_day)
        self.assertEqual(q_harvest.action_kind, "harvest_crops")
        self.assertEqual(q_harvest.target_npc, "云果")

        q_eco = classify_memo_quest("故事备忘", "生态观察生态屋", ["前往生态屋与墨尔斯对话"])
        self.assertFalse(q_eco.cross_day)
        self.assertEqual(q_eco.action_kind, "talk_npc")
        self.assertEqual(q_eco.target_npc, "墨尔斯")

        # Overnight cream speech trails MUST NOT beat live golden Backpack icon at top-right!
        trail_frame = np.full((720, 1280, 3), (200, 232, 240), dtype=np.uint8)  # warm cream everywhere
        trail_frame[18:68, 1198:1248] = (30, 145, 235)  # BGR bright golden-orange backpack icon (H~17)
        obs_trail = clf.classify(trail_frame, [OCRBox("遥望星空", (634, 573, 84, 23)), OCRBox("UID: 104895187", (1122, 701, 119, 17))])
        self.assertEqual(obs_trail.state, GameState.MAIN_HUD_HOME)

        # 11. Ghosted Phone clock "10:29" + live "68ms" ping -> MAIN_HUD_HOME (never stuck in PHONE_MENU!)
        obs_ghost_phone_clock = clf.classify(
            None,
            [
                OCRBox("68ms", (34, 72, 55, 19)),
                OCRBox("10:29", (150, 52, 65, 22)),
                OCRBox("奇物商城", (160, 220, 70, 20)),
                OCRBox("星海唤舟", (270, 220, 70, 20)),
                OCRBox("万象收藏", (160, 350, 70, 20)),
                OCRBox("小栖地", (485, 455, 65, 20)),
                OCRBox("UID: 104895187", (1122, 701, 119, 17)),
            ],
        )
        self.assertEqual(obs_ghost_phone_clock.state, GameState.MAIN_HUD_HOME)

        # 12. Footprints book recognition via 拾光之路 / 鱼的足迹 + UNKNOWN recovery edge
        obs_fp = clf.classify(None, [OCRBox("01", (215, 112, 30, 24)), OCRBox("鱼的足迹", (300, 108, 90, 24)), OCRBox("拾光之路", (300, 136, 90, 22))])
        self.assertEqual(obs_fp.state, GameState.FOOTPRINTS_BOOK)
        g_unk = build_default_state_graph()
        self.assertIsNotNone(g_unk.find_path(GameState.UNKNOWN, GameState.MAIN_HUD_HOME, capabilities=describe_transport("adb_touch")))

        # 13. click_text@x,y coordinate fallback when OCR misses "问田" label on Phone
        wentian_box = {"opened": False}

        def wt_action(kind, arg):
            if kind == "click" and arg == (200, 455):
                wentian_box["opened"] = True

        def wt_ocr(_f):
            if wentian_box["opened"]:
                return [OCRBox("种植能力", (120, 40, 90, 26)), OCRBox("种植课题", (220, 180, 90, 26))]
            return [
                OCRBox("10:30", (150, 52, 65, 22)),
                OCRBox("奇物商城", (160, 220, 70, 20)),
                OCRBox("星海唤舟", (270, 220, 70, 20)),
                OCRBox("万象收藏", (160, 350, 70, 20)),
            ]

        wt_res = StateMachineEngine(FakeFullBackend(wt_action), wt_ocr).navigate_to(GameState.WENTIAN_FARMING, max_steps=4)
        self.assertTrue(wt_res.ok)
        self.assertTrue(wentian_box["opened"])

        # 14. Zero-spend sign-in card detection (树下七日七盏茶 x1/x2/x3 cards) + anti-spend guard
        from automator.event_facility import find_safe_signin_cards

        free_cards = find_safe_signin_cards(
            [
                OCRBox("树下七日七盏茶", (980, 88, 220, 34)),
                OCRBox("x1", (795, 515, 32, 22)),
                OCRBox("x2", (922, 515, 32, 22)),
                OCRBox("x3", (1165, 650, 32, 22)),
            ]
        )
        self.assertEqual([c.text for c in free_cards], ["x1", "x2", "x3"])
        paid_cards = find_safe_signin_cards([OCRBox("补签", (800, 520, 50, 24)), OCRBox("x2", (922, 515, 32, 22))])
        self.assertEqual(paid_cards, [])

        # 15. Settled neighbor name positioned higher on Map card (y=260) matches MAP_CARD_ROI
        from automator.navigator import MapBeaconNavigator

        nav_chk = MapBeaconNavigator()
        self.assertTrue(nav_chk._matches_card([OCRBox("云果", (1075, 265, 56, 26)), OCRBox("每日闲聊", (1055, 390, 90, 24))], "云果"))

        # 16. 树下七日七盏茶 ("永久" + "02" + "03") MUST classify as ACTIVITY_CENTER (never DIALOGUE_CHOICE!)
        obs_events = clf.classify(
            None,
            [
                OCRBox("活动中心", (84, 15, 88, 30)),
                OCRBox("树下七日七盏茶", (92, 176, 146, 26)),
                OCRBox("永久", (1128, 132, 54, 29)),
                OCRBox("02", (892, 428, 24, 18)),
                OCRBox("03", (1009, 428, 24, 18)),
                OCRBox("x2", (916, 513, 40, 30)),
            ],
        )
        self.assertEqual(obs_events.state, GameState.ACTIVITY_CENTER)

        # 17. Exiting MAP_OVERLAY to MAIN_HUD_HOME MUST use close button (press:menu), NOT click_text:回自己家!
        map_path = build_default_state_graph().find_path(
            GameState.MAP_OVERLAY, GameState.MAIN_HUD_HOME, capabilities=describe_transport("adb_touch")
        )
        self.assertIsNotNone(map_path)
        self.assertEqual(map_path[0].action, "press:menu")

        # 18. Live Phone with active clock header rendered over ghosted Memo ("故事备忘") MUST classify as PHONE_MENU!
        obs_phone_over_memo = clf.classify(
            None,
            [
                OCRBox("22:33", (150, 52, 65, 22)),
                OCRBox("故事备忘", (25, 150, 75, 25)),
                OCRBox("奇物商城", (160, 220, 70, 20)),
                OCRBox("星海唤舟", (270, 220, 70, 20)),
                OCRBox("万象收藏", (160, 350, 70, 20)),
            ],
        )
        self.assertEqual(obs_phone_over_memo.state, GameState.PHONE_MENU)

        # 19. Smeared beacon trails ("9米米米") MUST be ignored by extract_beacon_distance_m!
        self.assertIsNone(extract_beacon_distance_m([OCRBox("9米米米米0米", (750, 540, 120, 22))]))
        self.assertEqual(extract_beacon_distance_m([OCRBox("9米米米米", (750, 540, 120, 22)), OCRBox("11米", (830, 140, 42, 20))]), 11)

        # 20. `N米` distance-anchored beacon overrides unrelated big cyan sky/quest pins!
        sky_pin_frame = np.zeros((720, 1280, 3), dtype=np.uint8)
        sky_pin_frame[95:145, 680:730] = (235, 220, 40)  # huge cyan sky pin at top (no N米)
        bcn_anchor = detect_cyan_beacon(
            sky_pin_frame,
            boxes=[OCRBox("9米", (660, 515, 40, 24))],
        )
        self.assertIsNotNone(bcn_anchor)
        self.assertEqual(bcn_anchor[2], "dist_anchor")
        self.assertEqual((bcn_anchor[0], bcn_anchor[1]), (680, 491))

        # 21. Live NPC golden-tan speaker badge ("莫白" at (336,456)) classifies as DIALOGUE_TEXT
        # when live HUD is not overlaid, while ghosted badge behind live HUD stays MAIN_HUD_HOME!
        dlg_clean = np.full((720, 1280, 3), 60, dtype=np.uint8)
        dlg_clean[442:498, 305:425] = (115, 185, 225)  # live golden-tan NPC speaker pill
        obs_dlg_mobai = clf.classify(
            dlg_clean,
            [
                OCRBox("莫白", (336, 456, 56, 32)),
                OCRBox("关于烹饪台的事记得及时补充。", (520, 532, 260, 30)),
                OCRBox("UID: 104895187", (1124, 701, 116, 17)),
            ],
        )
        self.assertEqual(obs_dlg_mobai.state, GameState.DIALOGUE_TEXT)
        self.assertEqual(obs_dlg_mobai.dialogue_speaker, "莫白")

        dlg_ghost_under_hud = dlg_clean.copy()
        dlg_ghost_under_hud[18:68, 1198:1248] = (30, 145, 235)  # live top-right golden backpack icon
        obs_hud_over_dlg = clf.classify(
            dlg_ghost_under_hud,
            [
                OCRBox("64ms", (34, 67, 63, 28)),
                OCRBox("莫白", (336, 456, 56, 32)),
                OCRBox("UID: 104895187", (1124, 701, 116, 17)),
            ],
        )
        self.assertEqual(obs_hud_over_dlg.state, GameState.MAIN_HUD_HOME)

        # 22. Indexed Map target ("房屋#1") navigates straight via 房屋 slot #1 and arrives when dist_m <= arrive_dist_m
        from automator.navigator import MapBeaconNavigator

        nav_state = {"screen": "hud", "step": 0, "moves": []}

        def nav_action(kind, arg):
            if kind == "press" and arg == "phone":
                nav_state["screen"] = "phone"
            elif kind == "click":
                x, y = arg
                if nav_state["screen"] == "phone" and 240 <= x <= 380 and 500 <= y <= 620:
                    nav_state["screen"] = "map"
                elif x < 140 and y < 100:
                    nav_state["screen"] = "map"
                elif x > 1180 and y < 80 and nav_state["screen"] in ("map", "phone"):
                    nav_state["screen"] = "hud"
            elif kind == "press" and arg in ("map", "m"):
                nav_state["screen"] = "map"
            elif kind == "press" and arg in ("menu", "esc") and nav_state["screen"] in ("map", "phone"):
                nav_state["screen"] = "hud"
            elif kind == "move_3d":
                nav_state["moves"].append(arg)
                nav_state["step"] += 1

        def nav_ocr(_frame):
            if nav_state["screen"] == "phone":
                return [
                    OCRBox("13:15", (40, 20, 60, 24)),
                    OCRBox("奇物商城", (160, 220, 70, 20)),
                    OCRBox("星海唤舟", (270, 220, 70, 20)),
                    OCRBox("万象收藏", (160, 350, 70, 20)),
                    OCRBox("地图", (290, 548, 40, 24)),
                ]
            if nav_state["screen"] == "map":
                return [
                    OCRBox("友邻", (130, 490, 50, 24)),
                    OCRBox("设施", (280, 490, 50, 24)),
                    OCRBox("房屋", (435, 490, 50, 24)),
                    OCRBox("区域负荷显示", (1000, 660, 100, 22)),
                    OCRBox("Oxyoda", (534, 106, 80, 24)),
                    OCRBox("寻找", (1090, 488, 50, 24)),
                ]
            if nav_state["step"] == 0:
                return [
                    OCRBox("活动中心", (856, 70, 72, 22)),
                    OCRBox("背包", (1205, 71, 35, 20)),
                    OCRBox("12米", (660, 520, 40, 22)),
                ]
            return [
                OCRBox("活动中心", (856, 70, 72, 22)),
                OCRBox("背包", (1205, 71, 35, 20)),
                OCRBox("2米", (640, 410, 40, 22)),
            ]

        nav_engine = StateMachineEngine(FakeFullBackend(nav_action), nav_ocr)
        nav_rep = MapBeaconNavigator().walk_to_target(nav_engine, "房屋#1", category="房屋", open_dialogue=False)
        self.assertTrue(nav_rep.ok)
        self.assertEqual(nav_rep.phase, "arrived_near_target")
        self.assertEqual(nav_rep.final_distance_m, 2)

        # 23. Memo quest text containing "打开背包...收集材料" MUST still classify as MEMO_QUEST_LOG (not BACKPACK!)
        obs_memo_bp = clf.classify(
            np.full((720, 1280, 3), 230, dtype=np.uint8),
            [
                OCRBox("主要备忘", (116, 27, 93, 32)),
                OCRBox("故事备忘", (25, 150, 88, 28)),
                OCRBox("生活备忘", (26, 271, 87, 28)),
                OCRBox("打开背包，学习创想卡：粉红工具箱，并收集材料制作。", (658, 292, 460, 19)),
            ],
        )
        self.assertEqual(obs_memo_bp.state, GameState.MEMO_QUEST_LOG)


if __name__ == "__main__":
    unittest.main()
