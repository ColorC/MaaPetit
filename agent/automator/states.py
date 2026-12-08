"""Unified 24-state screen classifier & rich HUD observer for 《星布谷地》(Petit Planet).

Calibrated directly against real 1280x720 launch & live IGO1ZHW captures:
- Recognizes overworld hubs (home planet, Galactic Bazaar, StarSea), NPC dialogue & choices,
  reward/exit modals, Phone apps, daily/event/footprint/map/backpack/memo screens, crafting
  and cooking stations, and Homestead build/terrain/furniture editing modes.
- Extracts structured telemetry from every frame with ZERO input:
  * Active quest title, objective text, and `(current, total)` progress counter
  * Nearby `[F] <Target>` interact prompt
  * Equipped tool hint and cursor-lock state (`Alt 显示鼠标`)
  * Top HUD red-dot/gift notification badges (`Esc 手机`, `F2 活动中心`, `F3 星海唤舟`, `F5 街市导览`)
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, field
from enum import Enum
import re
from typing import Any, Sequence

import cv2
import numpy as np


class GameState(str, Enum):
    UNKNOWN = "unknown"
    LOGIN_SCREEN = "login_screen"
    LOADING = "loading"
    EXIT_CONFIRM = "exit_confirm"
    REWARD_POPUP = "reward_popup"
    DIALOGUE_CHOICE = "dialogue_choice"
    DIALOGUE_TEXT = "dialogue_text"
    MAIN_HUD_HOME = "main_hud_home"
    MAIN_HUD_BAZAAR = "main_hud_bazaar"
    MAIN_HUD_STARSEA = "main_hud_starsea"
    PHONE_MENU = "phone_menu"
    MAIL_BOX = "mail_box"
    ACTIVITY_CENTER = "activity_center"
    FOOTPRINTS_BOOK = "footprints_book"
    ENCYCLOPEDIA = "encyclopedia"
    MAP_OVERLAY = "map_overlay"
    BACKPACK = "backpack"
    MEMO_QUEST_LOG = "memo_quest_log"
    TOOL_WHEEL = "tool_wheel"
    SHOP_CURIO = "shop_curio"
    MERCHANT_SELL = "merchant_sell"
    MERCHANT_BUY = "merchant_buy"
    WENTIAN_FARMING = "wentian_farming"
    PRECISION_FARMING = "precision_farming"
    CROP_MARKET = "crop_market"
    STAR_EXPRESS = "star_express"
    SCARECROW_FARM = "scarecrow_farm"
    BAZAAR_GUIDE = "bazaar_guide"
    CRAFTING_STATION = "crafting_station"
    COOKING_STATION = "cooking_station"
    HOMESTEAD_BUILD_MODE = "homestead_build_mode"
    HOMESTEAD_TERRAIN_MODE = "homestead_terrain_mode"
    HOMESTEAD_CATALOG = "homestead_catalog"


@dataclass(frozen=True)
class OCRBox:
    text: str
    box: tuple[int, int, int, int] = (0, 0, 0, 0)
    score: float = 1.0

    @property
    def x(self) -> int:
        return int(self.box[0])

    @property
    def y(self) -> int:
        return int(self.box[1])

    @property
    def w(self) -> int:
        return int(self.box[2])

    @property
    def h(self) -> int:
        return int(self.box[3])

    @property
    def center(self) -> tuple[int, int]:
        return (self.x + self.w // 2, self.y + self.h // 2)

    def in_roi(self, roi: tuple[int, int, int, int]) -> bool:
        rx, ry, rw, rh = roi
        cx, cy = self.center
        return rx <= cx <= rx + rw and ry <= cy <= ry + rh


@dataclass(frozen=True)
class QuestHudInfo:
    title: str
    objective: str = ""
    current: int | None = None
    total: int | None = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class InteractPrompt:
    target: str
    box: tuple[int, int, int, int] = (0, 0, 0, 0)
    key_hint: str = "F"

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class HudBadges:
    phone_red_dot: bool = False
    events_red_dot: bool = False
    gacha_new: bool = False
    bazaar_red_dot: bool = False
    backpack_red_dot: bool = False

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class WorldObservation:
    state: GameState
    confidence: float
    location: str  # "home" | "bazaar" | "starsea" | "ui" | "unknown"
    cursor_locked: bool
    active_quest: QuestHudInfo | None = None
    interact_prompt: InteractPrompt | None = None
    dialogue_speaker: str = ""
    dialogue_text: str = ""
    dialogue_choices: list[str] = field(default_factory=list)
    toast_text: str = ""
    ping_ms: int | None = None
    uid: str = ""
    badges: HudBadges = field(default_factory=HudBadges)
    ocr_count: int = 0
    matched_signals: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "state": self.state.value,
            "confidence": round(self.confidence, 3),
            "location": self.location,
            "cursor_locked": self.cursor_locked,
            "active_quest": self.active_quest.to_dict() if self.active_quest else None,
            "interact_prompt": self.interact_prompt.to_dict() if self.interact_prompt else None,
            "dialogue_speaker": self.dialogue_speaker,
            "dialogue_text": self.dialogue_text,
            "dialogue_choices": list(self.dialogue_choices),
            "toast_text": self.toast_text,
            "ping_ms": self.ping_ms,
            "uid": self.uid,
            "badges": self.badges.to_dict(),
            "ocr_count": self.ocr_count,
            "matched_signals": list(self.matched_signals),
        }


# Calibrated 1280x720 ROIs (verified against live IGO1ZHW captures)
QUEST_TRACKER_ROI = (10, 145, 360, 155)
INTERACT_PROMPT_ROI = (820, 340, 310, 160)
DIALOGUE_BUBBLE_ROI = (340, 490, 560, 200)
DIALOGUE_SPEAKER_ROI = (340, 470, 220, 65)
DIALOGUE_CHOICE_ROI = (800, 80, 460, 420)
TOP_LEFT_HUD_ROI = (0, 0, 200, 110)
TOP_RIGHT_HUD_ROI = (800, 0, 480, 115)
BOTTOM_LEFT_HUD_ROI = (0, 620, 260, 100)
CENTER_TOAST_ROI = (420, 130, 440, 120)

_PROGRESS_RE = re.compile(r"[（(]+\s*(\d+)\s*/\s*(\d+)\s*[）)]*")
_PING_RE = re.compile(r"(\d{1,4})\s*ms", re.IGNORECASE)
_UID_RE = re.compile(r"(?:UID[:：\s]*)?(\d{8,11})")
_CLOCK_RE = re.compile(r"^\d{1,2}:\d{2}$")
_DISTANCE_M_RE = re.compile(r"(\d{1,3})\s*米")

EXIT_KEYWORDS = ("退出游戏", "返回登录", "确定退出", "离开游戏")
REWARD_KEYWORDS = (
    "点击屏幕继续",
    "点击空白处继续",
    "点击任意位置继续",
    "点击任意处继续",
    "点击继续",
    "获得物品",
    "恭喜获得",
)
PHONE_APP_LABELS = ("奇物商城", "星海唤舟", "星海喚舟", "络米足迹", "万象收藏", "星订单", "小街角", "小栖地", "星球建设", "米友家装", "穿搭", "友呼", "问田", "备忘录")
HOMESTEAD_BUILD_KEYWORDS = ("星球建设", "家园布置", "自由摆放", "回收家具", "批量回收", "网格吸附", "区域负荷", "旋转家具", "高度调节", "小栖地", "星蓝图", "装饰能力")
HOMESTEAD_TERRAIN_KEYWORDS = ("地形改造", "铺设道路", "挖掘河道", "建造桥梁", "抬升地形", "平整地面", "水体编辑")
HOMESTEAD_CATALOG_KEYWORDS = ("米友家装", "家具仓库", "我的家具", "装饰方案", "家园蓝图", "一键布置")
CRAFTING_KEYWORDS = ("创想制造", "创想卡集", "手工台", "开始制作", "批量制作", "所需材料")
COOKING_KEYWORDS = ("烹饪", "开始烹饪", "菜谱", "放入食材", "便携餐食")
MEMO_KEYWORDS = ("备忘录", "故事备忘", "生活备忘", "主要备忘", "友邻备忘", "奖励清单", "主线任务", "支线任务", "星海见闻", "任务追踪", "取消追踪")
TOAST_KEYWORDS = ("当前无法这么做", "背包已满", "材料不足", "今日已达上限", "距离过远", "负荷已达上限")


def _has_warm_cream_dialogue_bubble(frame: np.ndarray | None) -> bool:
    if frame is None or frame.ndim != 3 or frame.shape[0] < 700 or frame.shape[1] < 1000:
        return False
    roi = frame[535:680, 360:920]
    b, g, r = roi[:, :, 0], roi[:, :, 1], roi[:, :, 2]
    cream = (r >= 215) & (g >= 205) & (b >= 170) & (r >= b)
    return float(np.mean(cream)) >= 0.55


def _has_dark_charcoal_choice_pill(frame: np.ndarray | None) -> bool:
    if frame is None or frame.ndim != 3 or frame.shape[0] < 500 or frame.shape[1] < 1200:
        return False
    roi = frame[100:460, 840:1220]
    gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
    dark = (gray >= 25) & (gray <= 75)
    return float(np.mean(dark)) >= 0.06


def _has_red_or_orange_badge(frame: np.ndarray | None, roi: tuple[int, int, int, int]) -> bool:
    if frame is None or frame.ndim != 3:
        return False
    rx, ry, rw, rh = roi
    h, w = frame.shape[:2]
    x0, y0 = max(0, rx), max(0, ry)
    x1, y1 = min(w, rx + rw), min(h, ry + rh)
    if x1 <= x0 or y1 <= y0:
        return False
    patch = frame[y0:y1, x0:x1]
    hsv = cv2.cvtColor(patch, cv2.COLOR_BGR2HSV)
    # Red/orange notification dot or orange gift badge on HUD icons
    m1 = cv2.inRange(hsv, np.array([0, 145, 165], dtype=np.uint8), np.array([18, 255, 255], dtype=np.uint8))
    m2 = cv2.inRange(hsv, np.array([165, 145, 165], dtype=np.uint8), np.array([179, 255, 255], dtype=np.uint8))
    return int(cv2.countNonZero(cv2.bitwise_or(m1, m2))) >= 22


def _has_live_top_right_backpack_icon(frame: np.ndarray | None) -> bool:
    """True when the golden-orange HUD Backpack icon is drawn live at top-right (1198..1248, 18..68).

    Empirically verified across 15 live Android captures:
    - Live Overworld HUD & Phone overlay: 0.714 - 0.869 warm-orange ratio
    - Every closeable overlay (X button at 1214,46: PrecisionFarming/Backpack/Merchant/Memo/Map/Wentian/Mail/Events/Dialogue): 0.000 - 0.291
    """
    if frame is None or frame.ndim != 3 or frame.shape[0] < 70 or frame.shape[1] < 1250:
        return False
    patch = frame[18:68, 1198:1248]
    hsv = cv2.cvtColor(patch, cv2.COLOR_BGR2HSV)
    orange = (
        (hsv[:, :, 0] >= 10)
        & (hsv[:, :, 0] <= 28)
        & (hsv[:, :, 1] >= 100)
        & (hsv[:, :, 2] >= 140)
    )
    return float(np.mean(orange)) >= 0.55


def _extract_quest_hud(boxes: Sequence[OCRBox]) -> QuestHudInfo | None:
    """Extract left-side tracked quest title and objective from HUD boxes."""
    has_boxes = any(b.box != (0, 0, 0, 0) for b in boxes)
    if has_boxes:
        candidates = [b for b in boxes if b.in_roi(QUEST_TRACKER_ROI) and len(b.text.strip()) >= 2]
        candidates.sort(key=lambda b: (b.y, b.x))
    else:
        candidates = [b for b in boxes if _PROGRESS_RE.search(b.text)]
    if not candidates:
        return None
    texts = [c.text.strip() for c in candidates if c.text.strip()]
    if not texts:
        return None

    # Find objective line (typically contains "(0/1)" progress or sits below quest title)
    obj_idx = next((i for i, t in enumerate(texts) if _PROGRESS_RE.search(t)), None)
    if obj_idx is not None:
        obj_text = texts[obj_idx]
        m = _PROGRESS_RE.search(obj_text)
        cur, tot = (int(m.group(1)), int(m.group(2))) if m else (None, None)
        title = texts[obj_idx - 1] if obj_idx > 0 else obj_text
        return QuestHudInfo(title=title, objective=obj_text, current=cur, total=tot)

    if len(texts) >= 2:
        return QuestHudInfo(title=texts[0], objective=texts[1])
    return QuestHudInfo(title=texts[0])


def extract_beacon_distance_m(boxes: Sequence[OCRBox]) -> int | None:
    """Extract live 3D waypoint distance in meters (`5米`, `18米`) printed beneath the cyan beacon."""
    vals: list[int] = []
    for b in boxes:
        if b.box != (0, 0, 0, 0) and not b.in_roi((180, 95, 1020, 560)):
            continue
        if b.text.count("米") > 1:
            # Ignore accumulated ghost trails like "9米米米米" that corrupt digits into false 0米
            continue
        for m in _DISTANCE_M_RE.finditer(b.text):
            v = int(m.group(1))
            if 0 <= v <= 500:
                vals.append(v)
    return min(vals) if vals else None


DIALOGUE_NPC_NAMES = ("莫白", "格连", "艾莎莎尼", "云果", "墨尔斯", "萨飞里", "鹊可", "妮妙", "Oxyoda")


def _detect_live_dialogue_speaker_badge(frame: np.ndarray | None, boxes: Sequence[OCRBox]) -> OCRBox | None:
    """Detect the live golden-tan NPC speaker nameplate pill at bottom-left `(280..500, 430..525)` during dialogue.

    On Android 12, entering NPC dialogue leaves the top-right Backpack icon ghosted behind the scene,
    so a live speaker badge on its golden-tan pill (`H in [15,32], S>=60, V>=165`) uniquely overrides
    ghosted HUD signals without ever firing on overworld HUD or ambient speech trails!
    """
    for b in boxes:
        t = b.text.strip()
        if not t or not any(n == t or (len(t) <= 6 and n in t) for n in DIALOGUE_NPC_NAMES):
            continue
        if b.box == (0, 0, 0, 0) or not b.in_roi((280, 430, 220, 95)):
            continue
        if frame is not None and frame.ndim == 3:
            cx, cy = b.center
            px0, py0 = max(0, b.x - 28), max(0, cy - 18)
            px1, py1 = min(frame.shape[1], b.x + b.w + 28), min(frame.shape[0], cy + 18)
            patch = frame[py0:py1, px0:px1]
            if patch.size > 0:
                hsv = cv2.cvtColor(patch, cv2.COLOR_BGR2HSV)
                tan_gold = (
                    (hsv[:, :, 0] >= 14)
                    & (hsv[:, :, 0] <= 34)
                    & (hsv[:, :, 1] >= 55)
                    & (hsv[:, :, 2] >= 160)
                )
                if float(np.mean(tan_gold)) < 0.25:
                    continue
        return b
    return None


def detect_dark_interact_pills(
    frame: np.ndarray | None,
    boxes: Sequence[OCRBox],
    *,
    roi: tuple[int, int, int, int] = (480, 250, 620, 310),
) -> list[OCRBox]:
    """Detect live right-center dark charcoal interact pills (`[NPC名]` / `[采集]` / `[收获]`)."""
    ignore = {"UID", "背包", "活动中心", "星海唤舟", "星海喚舟", "络米足迹", "星湾", "新", "F", "Tab", "E"}
    hits: list[OCRBox] = []
    for b in sorted(boxes, key=lambda item: (item.y, item.x)):
        txt = b.text.strip()
        if not txt or len(txt) > 14 or txt in ignore or "UID" in txt.upper():
            continue
        if b.box != (0, 0, 0, 0) and not b.in_roi(roi):
            continue
        if frame is not None and frame.ndim == 3 and b.box != (0, 0, 0, 0):
            cx, cy = b.center
            # Interact pills are ~235px wide extending right of the label text; sample rightward so
            # ambient cream speech bubbles overlapping the left edge never mask the dark pill body.
            px0, py0 = max(0, b.x - 16), max(0, cy - 16)
            px1, py1 = min(frame.shape[1], b.x + b.w + 105), min(frame.shape[0], cy + 16)
            patch = frame[py0:py1, px0:px1]
            if patch.size > 0:
                gray = cv2.cvtColor(patch, cv2.COLOR_BGR2GRAY)
                dark_ratio = float(np.mean((gray >= 18) & (gray <= 92)))
                if dark_ratio < 0.24:
                    continue
        hits.append(b)
    return hits


def detect_dialogue_choice_pills(
    frame: np.ndarray | None,
    boxes: Sequence[OCRBox],
    *,
    roi: tuple[int, int, int, int] = (820, 80, 440, 420),
) -> list[OCRBox]:
    """Detect live right-hand dialogue choice pills (yellow highlighted or dark charcoal)."""
    ignore = {
        "活动中心",
        "星海唤舟",
        "星海喚舟",
        "络米足迹",
        "星湾",
        "背包",
        "新",
        "区域负荷显示",
        "寻找",
        "取消寻找",
        "开始追踪",
        "取消追踪",
        "永久",
        "推荐",
        "限时",
        "活动说明",
        "树下七日七盏茶",
        "种星成长礼",
    }
    pills: list[OCRBox] = []
    for b in sorted(boxes, key=lambda item: (item.y, item.x)):
        txt = b.text.strip()
        cjk_count = sum(1 for ch in txt if "\u4e00" <= ch <= "\u9fff")
        if len(txt) < 2 or len(txt) > 20 or cjk_count < 2 or txt in ignore or "UID" in txt.upper():
            continue
        if b.box != (0, 0, 0, 0) and not b.in_roi(roi):
            continue
        if frame is not None and frame.ndim == 3 and b.box != (0, 0, 0, 0):
            cx, cy = b.center
            px0, py0 = max(0, b.x - 24), max(0, cy - 18)
            px1, py1 = min(frame.shape[1], b.x + b.w + 24), min(frame.shape[0], cy + 18)
            patch = frame[py0:py1, px0:px1]
            if patch.size > 0:
                gray = cv2.cvtColor(patch, cv2.COLOR_BGR2GRAY)
                hsv = cv2.cvtColor(patch, cv2.COLOR_BGR2HSV)
                dark = float(np.mean((gray >= 18) & (gray <= 92)))
                yellow = float(np.mean((hsv[:, :, 0] >= 16) & (hsv[:, :, 0] <= 34) & (hsv[:, :, 1] >= 90) & (hsv[:, :, 2] >= 170)))
                if dark < 0.25 and yellow < 0.25:
                    continue
        pills.append(b)
    return pills


def _extract_interact_prompt(boxes: Sequence[OCRBox], frame: np.ndarray | None) -> InteractPrompt | None:
    """Detect right-center `[F] <Target>` dark interaction pill."""
    has_boxes = any(b.box != (0, 0, 0, 0) for b in boxes)
    if not has_boxes:
        return None
    in_zone = [b for b in boxes if b.in_roi(INTERACT_PROMPT_ROI) and len(b.text.strip()) >= 1]
    in_zone.sort(key=lambda b: (b.y, b.x))
    for b in in_zone:
        txt = b.text.strip()
        if txt in ("F", "Tab", "E", "离开", "背包"):
            continue
        # Verify the pill behind or to the left of text is dark charcoal when frame is available
        if frame is not None and frame.ndim == 3:
            cx, cy = b.center
            px0, py0 = max(0, b.x - 45), max(0, cy - 16)
            px1, py1 = min(frame.shape[1], b.x + b.w + 20), min(frame.shape[0], cy + 16)
            patch = frame[py0:py1, px0:px1]
            if patch.size > 0:
                gray = cv2.cvtColor(patch, cv2.COLOR_BGR2GRAY)
                if float(np.mean(gray < 95)) < 0.35:
                    continue
        cleaned = re.sub(r"^[Ff]\s*", "", txt).strip()
        if cleaned:
            return InteractPrompt(target=cleaned, box=b.box, key_hint="F")
    return None


class ScreenClassifier:
    """Deterministic multi-signal classifier for 1280x720 《星布谷地》 frames."""

    def classify(
        self,
        frame: np.ndarray | None,
        ocr_boxes: Sequence[OCRBox | str],
    ) -> WorldObservation:
        boxes: list[OCRBox] = [
            b if isinstance(b, OCRBox) else OCRBox(text=str(b))
            for b in ocr_boxes
            if (b.text if isinstance(b, OCRBox) else str(b)).strip()
        ]
        all_text = " | ".join(b.text for b in boxes)
        signals: list[str] = []

        # Telemetry common across screens
        ping_ms: int | None = None
        uid = ""
        toast = ""
        cursor_locked = False
        for b in boxes:
            t = b.text.strip()
            if ping_ms is None:
                pm = _PING_RE.search(t)
                if pm:
                    ping_ms = int(pm.group(1))
            if "UID" in t.upper():
                um = _UID_RE.search(t)
                if um:
                    uid = um.group(1)
            elif not uid and t.isdigit() and len(t) >= 8:
                um = _UID_RE.search(t)
                if um:
                    uid = um.group(1)
            if "Alt" in t and "鼠标" in t:
                cursor_locked = True
            if not toast and any(kw in t for kw in TOAST_KEYWORDS):
                toast = t

        # 1. Blank / loading screen check
        if frame is not None and frame.ndim == 3:
            non_black = float((frame > 10).any(axis=2).mean())
            if non_black < 0.03:
                return WorldObservation(
                    state=GameState.LOADING,
                    confidence=0.95,
                    location="ui",
                    cursor_locked=False,
                    ocr_count=len(boxes),
                    matched_signals=["near_black_frame"],
                )

        # 2. High-priority modal dialogs (Exit confirmation / Reward overlay)
        if any(kw in all_text for kw in EXIT_KEYWORDS):
            signals.append("exit_dialog_kw")
            return WorldObservation(
                state=GameState.EXIT_CONFIRM,
                confidence=0.96,
                location="ui",
                cursor_locked=False,
                ping_ms=ping_ms,
                uid=uid,
                ocr_count=len(boxes),
                matched_signals=signals,
            )

        if any(kw in all_text for kw in REWARD_KEYWORDS):
            signals.append("reward_popup_kw")
            return WorldObservation(
                state=GameState.REWARD_POPUP,
                confidence=0.94,
                location="ui",
                cursor_locked=False,
                ping_ms=ping_ms,
                uid=uid,
                ocr_count=len(boxes),
                matched_signals=signals,
            )

        # 3. Startup splash / health notice / epilepsy warning & Login / EULA / title screen
        if any(kw in all_text for kw in ("抵制不良游戏", "适度游戏益脑", "防沉迷自律公约", "警告：游戏前详阅", "癫痫", "数据加载中")):
            return WorldObservation(
                state=GameState.LOADING,
                confidence=0.95,
                location="ui",
                cursor_locked=False,
                ocr_count=len(boxes),
                matched_signals=["splash_health_notice"],
            )
        if any(
            kw in all_text
            for kw in (
                "进入游戏",
                "点击进入",
                "登录账号",
                "切换账号",
                "开始游戏",
                "用户协议和隐私政策提示",
                "手机号注册/登录",
                "账号密码",
                "断开连接",
                "重新连接",
                "连接已断开",
            )
        ):
            return WorldObservation(
                state=GameState.LOGIN_SCREEN,
                confidence=0.93,
                location="ui",
                cursor_locked=False,
                ocr_count=len(boxes),
                matched_signals=["login_kw"],
            )

        # 3.4 Pre-compute live HUD / Phone clock / Backpack / Memo signals
        # (Protects against un-cleared Android 12 ghost buffers behind live HUD / Backpack!)
        has_coords = any(b.box != (0, 0, 0, 0) for b in boxes)
        top_right_hud_text = (
            " | ".join(b.text for b in boxes if b.in_roi(TOP_RIGHT_HUD_ROI))
            if has_coords
            else all_text
        )
        top_right_hud_hits = sum(
            1 for kw in ("活动中心", "星海唤舟", "星海喚舟", "络米足迹", "街市导览", "背包")
            if kw in top_right_hud_text
        )
        phone_clock_present = any(
            _CLOCK_RE.match(b.text.strip()) and (not has_coords or b.in_roi((110, 30, 180, 85)))
            for b in boxes
        )
        # On live PHONE_MENU, the opaque dark close 'X' at (78,70) physically clips the HUD ping area (33..94,72..91);
        # when Phone closes back to MAIN_HUD_HOME, live `ping_ms` renders on top while the Phone clock can stay ghosted!
        phone_header_live = phone_clock_present and ping_ms is None
        tracked_quest_early = _extract_quest_hud(boxes)
        quest_has_progress = bool(
            tracked_quest_early is not None
            and tracked_quest_early.current is not None
            and tracked_quest_early.total is not None
        )
        live_hud_backpack_icon = _has_live_top_right_backpack_icon(frame)
        live_hud_over_ghost = (
            (quest_has_progress and not phone_header_live)
            or (ping_ms is not None and not phone_header_live)
            or (live_hud_backpack_icon and not phone_header_live)
        )
        overlay_blocked_by_hud = live_hud_backpack_icon or (has_coords and top_right_hud_hits >= 2)

        # Live NPC dialogue speaker badge (`莫白`/`格连`/`艾莎莎尼`... on golden-tan pill at bottom-left)
        # Active when NOT overlaid by live overworld HUD (`not live_hud_backpack_icon` and `ping_ms is None`),
        # so ghosted speaker pills left in Android 12's background buffer never hijack MAIN_HUD_HOME!
        live_speaker_badge = _detect_live_dialogue_speaker_badge(frame, boxes) if has_coords else None
        live_choice_pills = detect_dialogue_choice_pills(frame, boxes) if has_coords else []
        fullscreen_non_dialogue = any(
            kw in all_text
            for kw in ("树下七日七盏茶", "种星成长礼", "致种星人的一封信", "好星友就这么搭", "足迹手册", "飞件箱")
        )
        if (
            live_speaker_badge is not None
            and not fullscreen_non_dialogue
            and not phone_header_live
            and not live_hud_backpack_icon
            and ping_ms is None
        ):
            if len(live_choice_pills) >= 1:
                return WorldObservation(
                    state=GameState.DIALOGUE_CHOICE,
                    confidence=0.96,
                    location="ui",
                    cursor_locked=False,
                    dialogue_speaker=live_speaker_badge.text.strip(),
                    dialogue_choices=[p.text.strip() for p in live_choice_pills],
                    ping_ms=ping_ms,
                    uid=uid,
                    ocr_count=len(boxes),
                    matched_signals=["live_speaker_badge_choice"],
                )
            body_parts = [
                b.text.strip()
                for b in sorted(boxes, key=lambda item: (item.y, item.x))
                if b.box != (0, 0, 0, 0) and b.in_roi(DIALOGUE_BUBBLE_ROI) and "UID" not in b.text.upper()
            ]
            return WorldObservation(
                state=GameState.DIALOGUE_TEXT,
                confidence=0.95,
                location="ui",
                cursor_locked=False,
                dialogue_speaker=live_speaker_badge.text.strip(),
                dialogue_text=" ".join(body_parts),
                ping_ms=ping_ms,
                uid=uid,
                ocr_count=len(boxes),
                matched_signals=["live_speaker_badge_text"],
            )

        # Live right-side NPC dialogue choice pills (hidden when top-right HUD, live ping HUD, or fullscreen Activity/Footprints/Mail is active!)
        if (
            len(live_choice_pills) >= 2
            and not cursor_locked
            and not live_hud_over_ghost
            and not overlay_blocked_by_hud
            and not fullscreen_non_dialogue
        ):
            return WorldObservation(
                state=GameState.DIALOGUE_CHOICE,
                confidence=0.95,
                location="ui",
                cursor_locked=False,
                dialogue_choices=[p.text.strip() for p in live_choice_pills],
                ping_ms=ping_ms,
                uid=uid,
                ocr_count=len(boxes),
                matched_signals=["live_dialogue_choice_pills"],
            )

        # 3.45 Live Phone overlay WITH active clock header (`phone_header_live`) sits on top of ghosted Memo/Wentian
        # right after closing a Phone app (`05_after_memo.png`), so check it before Memo/Wentian/Backpack!
        if has_coords:
            phone_roi_text = " | ".join(b.text for b in boxes if b.in_roi((100, 100, 520, 560)))
            phone_hits = [lbl for lbl in PHONE_APP_LABELS if lbl in phone_roi_text]
        else:
            phone_hits = [lbl for lbl in PHONE_APP_LABELS if lbl in all_text]
        if phone_header_live and len(phone_hits) >= 3 and not cursor_locked:
            return WorldObservation(
                state=GameState.PHONE_MENU,
                confidence=0.95,
                location="ui",
                cursor_locked=False,
                ping_ms=ping_ms,
                uid=uid,
                ocr_count=len(boxes),
                matched_signals=["live_phone_header:" + ",".join(phone_hits[:4])],
            )

        # Merchant Sell / Buy panel (格连商店 / 买东西 / 选择出售物品 — must precede generic Backpack!)
        if not overlay_blocked_by_hud and (
            any(kw in all_text for kw in ("选择出售物品", "确认出售", "全部出售"))
            or ("格连商店" in all_text and "买东西" in all_text)
        ):
            return WorldObservation(
                state=GameState.MERCHANT_SELL,
                confidence=0.95,
                location="ui",
                cursor_locked=False,
                ping_ms=ping_ms,
                uid=uid,
                ocr_count=len(boxes),
                matched_signals=["merchant_sell_kw"],
            )
        if not overlay_blocked_by_hud and (
            "格连商店" in all_text and any(kw in all_text for kw in ("卖东西", "购买", "今日货品", "货品"))
        ):
            return WorldObservation(
                state=GameState.MERCHANT_BUY,
                confidence=0.93,
                location="ui",
                cursor_locked=False,
                ping_ms=ping_ms,
                uid=uid,
                ocr_count=len(boxes),
                matched_signals=["merchant_buy_kw"],
            )

        # Precision Farming overlay (精准种植模式 — has top-right X close button at (1214,46), never shows golden Backpack icon!)
        if not live_hud_backpack_icon and any(kw in all_text for kw in ("精准种植", "只挖掘")):
            return WorldObservation(
                state=GameState.PRECISION_FARMING,
                confidence=0.95,
                location="home",
                cursor_locked=False,
                ping_ms=ping_ms,
                uid=uid,
                ocr_count=len(boxes),
                matched_signals=["precision_farming_kw"],
            )

        # 问田 Farming Ability / Task App (must precede Dialogue because of cream notebook page!)
        if any(kw in all_text for kw in ("种植能力", "种植课题", "星球已种植耕地")) and not live_hud_over_ghost and not live_hud_backpack_icon:
            return WorldObservation(
                state=GameState.WENTIAN_FARMING,
                confidence=0.95,
                location="ui",
                cursor_locked=False,
                ping_ms=ping_ms,
                uid=uid,
                ocr_count=len(boxes),
                matched_signals=["wentian_kw"],
            )

        # Memo / Quest Log (uses cream paper background; must precede Backpack & Phone because quest text can mention "打开背包/收集材料"!)
        if (
            any(kw in all_text for kw in ("故事备忘", "生活备忘", "主要备忘", "友邻备忘"))
            or sum(1 for kw in MEMO_KEYWORDS if kw in all_text) >= 2
        ) and not live_hud_over_ghost:
            return WorldObservation(
                state=GameState.MEMO_QUEST_LOG,
                confidence=0.92,
                location="ui",
                cursor_locked=False,
                ping_ms=ping_ms,
                uid=uid,
                ocr_count=len(boxes),
                matched_signals=["memo_kw"],
            )

        # Backpack panel (covers TOP_RIGHT_HUD_ROI when genuinely open; never triggers when top-right HUD is on top)
        if not overlay_blocked_by_hud and (
            any(kw in all_text for kw in ("默认顺序", "便携餐食包"))
            or ("背包" in all_text and any(kw in all_text for kw in ("全部", "工具", "家具", "材料", "整理", "消耗品")))
        ):
            return WorldObservation(
                state=GameState.BACKPACK,
                confidence=0.92,
                location="ui",
                cursor_locked=False,
                ping_ms=ping_ms,
                uid=uid,
                ocr_count=len(boxes),
                matched_signals=["backpack_kw"],
            )

        # 3.5 Phone overlay fallback (when clock wasn't OCR'd but >=3 phone app icons are visible without live HUD)
        if len(phone_hits) >= 3 and not cursor_locked and not live_hud_over_ghost:
            return WorldObservation(
                state=GameState.PHONE_MENU,
                confidence=0.94,
                location="ui",
                cursor_locked=False,
                ping_ms=ping_ms,
                uid=uid,
                ocr_count=len(boxes),
                matched_signals=["phone_apps:" + ",".join(phone_hits[:4])],
            )

        # 4. Homestead edit / terrain / furniture catalog modes (checked before generic UI!)
        if any(kw in all_text for kw in HOMESTEAD_TERRAIN_KEYWORDS) and not live_hud_over_ghost:
            return WorldObservation(
                state=GameState.HOMESTEAD_TERRAIN_MODE,
                confidence=0.92,
                location="home",
                cursor_locked=False,
                ping_ms=ping_ms,
                uid=uid,
                toast_text=toast,
                ocr_count=len(boxes),
                matched_signals=["homestead_terrain_kw"],
            )
        if any(kw in all_text for kw in HOMESTEAD_CATALOG_KEYWORDS) and not any(
            kw in all_text for kw in ("区域负荷显示", "友邻")
        ) and not live_hud_over_ghost:
            return WorldObservation(
                state=GameState.HOMESTEAD_CATALOG,
                confidence=0.90,
                location="home",
                cursor_locked=False,
                ping_ms=ping_ms,
                uid=uid,
                toast_text=toast,
                ocr_count=len(boxes),
                matched_signals=["homestead_catalog_kw"],
            )
        if sum(1 for kw in HOMESTEAD_BUILD_KEYWORDS if kw in all_text) >= 2 and not live_hud_over_ghost:
            return WorldObservation(
                state=GameState.HOMESTEAD_BUILD_MODE,
                confidence=0.92,
                location="home",
                cursor_locked=False,
                ping_ms=ping_ms,
                uid=uid,
                toast_text=toast,
                ocr_count=len(boxes),
                matched_signals=["homestead_build_kw"],
            )

        # 5. Fullscreen UI overlays (Mail, Activity Center, Footprints, Encyclopedia, Map, Memo, Shops, Stations)
        if any(kw in all_text for kw in ("飞件箱", "日常飞件", "系统飞件")) and not live_hud_over_ghost:
            return WorldObservation(
                state=GameState.MAIL_BOX,
                confidence=0.95,
                location="ui",
                cursor_locked=False,
                ping_ms=ping_ms,
                uid=uid,
                ocr_count=len(boxes),
                matched_signals=["mail_kw"],
            )
        if (any(kw in all_text for kw in ("树下七日七盏茶", "暖冬集雪签", "种星成长礼", "每日签到")) or (
            "活动中心" in all_text and not cursor_locked and "背包" not in all_text
        )) and not live_hud_over_ghost:
            return WorldObservation(
                state=GameState.ACTIVITY_CENTER,
                confidence=0.91,
                location="ui",
                cursor_locked=False,
                ping_ms=ping_ms,
                uid=uid,
                ocr_count=len(boxes),
                matched_signals=["activity_center_kw"],
            )
        if (
            any(kw in all_text for kw in ("足迹手册", "每日足迹", "拾光之路", "鱼的足迹", "虫的足迹", "足迹任务", "今日足迹"))
            or ("络米足迹" in all_text and not cursor_locked and "背包" not in all_text)
        ) and not live_hud_over_ghost:
            return WorldObservation(
                state=GameState.FOOTPRINTS_BOOK,
                confidence=0.91,
                location="ui",
                cursor_locked=False,
                ping_ms=ping_ms,
                uid=uid,
                ocr_count=len(boxes),
                matched_signals=["footprints_kw"],
            )
        if any(kw in all_text for kw in ("万象收藏", "当前收藏值", "拾光收藏")) and not cursor_locked and not live_hud_over_ghost:
            return WorldObservation(
                state=GameState.ENCYCLOPEDIA,
                confidence=0.91,
                location="ui",
                cursor_locked=False,
                ping_ms=ping_ms,
                uid=uid,
                ocr_count=len(boxes),
                matched_signals=["encyclopedia_kw"],
            )
        if ("区域负荷显示" in all_text or all(kw in all_text for kw in ("友邻", "设施", "房屋"))) and not live_hud_over_ghost:
            return WorldObservation(
                state=GameState.MAP_OVERLAY,
                confidence=0.94,
                location="ui",
                cursor_locked=False,
                ping_ms=ping_ms,
                uid=uid,
                ocr_count=len(boxes),
                matched_signals=["map_overlay_kw"],
            )
        if any(kw in all_text for kw in ("格连菜市", "今日菜价", "收购次数")) and not live_hud_over_ghost:
            return WorldObservation(
                state=GameState.CROP_MARKET,
                confidence=0.93,
                location="ui",
                cursor_locked=False,
                ping_ms=ping_ms,
                uid=uid,
                ocr_count=len(boxes),
                matched_signals=["crop_market_kw"],
            )
        if any(kw in all_text for kw in ("本星订单", "宇宙订单", "立即配送", "开始配送", "剩余可接订单", "配送能力", "速递费")) and not live_hud_over_ghost:
            return WorldObservation(
                state=GameState.STAR_EXPRESS,
                confidence=0.93,
                location="ui",
                cursor_locked=False,
                ping_ms=ping_ms,
                uid=uid,
                ocr_count=len(boxes),
                matched_signals=["star_express_kw"],
            )
        if any(kw in all_text for kw in ("守耕稻草人", "田地管理", "作物园管理", "邀请云果")) and not live_hud_over_ghost:
            return WorldObservation(
                state=GameState.SCARECROW_FARM,
                confidence=0.93,
                location="home",
                cursor_locked=False,
                ping_ms=ping_ms,
                uid=uid,
                ocr_count=len(boxes),
                matched_signals=["scarecrow_kw"],
            )
        if any(kw in all_text for kw in ("每日交游", "街乐果冻")) and not live_hud_over_ghost:
            return WorldObservation(
                state=GameState.BAZAAR_GUIDE,
                confidence=0.92,
                location="bazaar",
                cursor_locked=False,
                ping_ms=ping_ms,
                uid=uid,
                ocr_count=len(boxes),
                matched_signals=["bazaar_guide_kw"],
            )
        if sum(1 for kw in MEMO_KEYWORDS if kw in all_text) >= 2:
            return WorldObservation(
                state=GameState.MEMO_QUEST_LOG,
                confidence=0.91,
                location="ui",
                cursor_locked=False,
                ping_ms=ping_ms,
                uid=uid,
                ocr_count=len(boxes),
                matched_signals=["memo_kw"],
            )
        if sum(1 for kw in CRAFTING_KEYWORDS if kw in all_text) >= 2:
            return WorldObservation(
                state=GameState.CRAFTING_STATION,
                confidence=0.90,
                location="home",
                cursor_locked=False,
                ping_ms=ping_ms,
                uid=uid,
                ocr_count=len(boxes),
                matched_signals=["crafting_kw"],
            )
        if sum(1 for kw in COOKING_KEYWORDS if kw in all_text) >= 2:
            return WorldObservation(
                state=GameState.COOKING_STATION,
                confidence=0.90,
                location="home",
                cursor_locked=False,
                ping_ms=ping_ms,
                uid=uid,
                ocr_count=len(boxes),
                matched_signals=["cooking_kw"],
            )

        # 7. NPC / Story Dialogue bubble (visual warm-cream bubble OR dialogue box layout without HUD)
        bubble_visual = _has_warm_cream_dialogue_bubble(frame)
        tracked_quest_preview = _extract_quest_hud(boxes)
        has_hud_anchors = (
            tracked_quest_preview is not None
            or any(kw in all_text for kw in ("背包", "星湾", "街市导览", "Alt 显示鼠标", "Tab", "络米足迹", "星海唤舟", "星海喚舟"))
        )
        dialogue_roi_boxes = [
            b for b in boxes
            if b.box != (0, 0, 0, 0) and b.in_roi(DIALOGUE_BUBBLE_ROI) and len(b.text.strip()) >= 2
        ]
        if not live_hud_backpack_icon and (
            bubble_visual or (not has_hud_anchors and len(dialogue_roi_boxes) >= 1 and len(boxes) >= 2)
        ):
            has_boxes = any(b.box != (0, 0, 0, 0) for b in boxes)
            speaker = ""
            body_parts: list[str] = []
            choices: list[str] = []
            if has_boxes:
                for b in sorted(boxes, key=lambda item: (item.y, item.x)):
                    t = b.text.strip()
                    if not t or "UID" in t.upper():
                        continue
                    if b.in_roi(DIALOGUE_SPEAKER_ROI) and not speaker and len(t) <= 12:
                        speaker = t
                    elif b.in_roi(DIALOGUE_CHOICE_ROI) and not b.in_roi(DIALOGUE_BUBBLE_ROI):
                        choices.append(t)
                    elif b.in_roi(DIALOGUE_BUBBLE_ROI):
                        body_parts.append(t)
            else:
                non_uid = [b.text.strip() for b in boxes if "UID" not in b.text.upper() and len(b.text.strip()) > 1]
                if non_uid:
                    speaker = non_uid[0] if len(non_uid[0]) <= 10 else ""
                    body_parts = non_uid[1:] if speaker else non_uid
            has_choices = bool(choices) or _has_dark_charcoal_choice_pill(frame)
            state = GameState.DIALOGUE_CHOICE if has_choices else GameState.DIALOGUE_TEXT
            return WorldObservation(
                state=state,
                confidence=0.93 if bubble_visual else 0.80,
                location="ui",
                cursor_locked=False,
                dialogue_speaker=speaker,
                dialogue_text=" ".join(body_parts),
                dialogue_choices=choices,
                ping_ms=ping_ms,
                uid=uid,
                ocr_count=len(boxes),
                matched_signals=["warm_cream_bubble" if bubble_visual else "dialogue_roi_text"],
            )

        # 8. Main 3D Overworld HUD (Bazaar vs Home vs StarSea)
        hud_anchors = sum(
            1
            for kw in ("Esc", "背包", "Tab", "Enter", "Alt 显示鼠标", "星湾", "活动中心", "街市导览", "回自己家", "星海唤舟", "星海喚舟", "络米足迹")
            if kw in all_text
        )
        hud_score = hud_anchors
        if tracked_quest_preview is not None and (hud_anchors >= 1 or (quest_has_progress and ping_ms is not None)):
            hud_score += 2
        if (ping_ms is not None and uid and not phone_header_live) or (live_hud_backpack_icon and not phone_header_live):
            hud_score += 2
        if hud_score >= 2 or cursor_locked:
            in_bazaar = ("街市导览" in all_text) or ("离开" in all_text and "F5" in all_text)
            in_starsea = "返回星球" in all_text or "星海航行" in all_text
            if in_bazaar:
                state = GameState.MAIN_HUD_BAZAAR
                location = "bazaar"
                signals.append("hud_bazaar")
            elif in_starsea:
                state = GameState.MAIN_HUD_STARSEA
                location = "starsea"
                signals.append("hud_starsea")
            else:
                state = GameState.MAIN_HUD_HOME
                location = "home"
                signals.append("hud_home")

            badges = HudBadges(
                phone_red_dot=_has_red_or_orange_badge(frame, (55, 0, 42, 42)),
                events_red_dot=_has_red_or_orange_badge(frame, (945, 0, 48, 38)),
                gacha_new=("新" in all_text and "星海唤舟" in all_text),
                bazaar_red_dot=_has_red_or_orange_badge(frame, (1158, 0, 48, 38)),
                backpack_red_dot=_has_red_or_orange_badge(frame, (1228, 0, 48, 38)),
            )
            return WorldObservation(
                state=state,
                confidence=min(0.98, 0.72 + 0.05 * hud_score),
                location=location,
                cursor_locked=cursor_locked,
                active_quest=_extract_quest_hud(boxes),
                interact_prompt=_extract_interact_prompt(boxes, frame),
                toast_text=toast,
                ping_ms=ping_ms,
                uid=uid,
                badges=badges,
                ocr_count=len(boxes),
                matched_signals=signals,
            )

        # 9. Generic Backpack / Curio Shop / Loading fallback
        if "背包" in all_text and any(kw in all_text for kw in ("全部", "工具", "家具", "材料", "整理")):
            return WorldObservation(
                state=GameState.BACKPACK,
                confidence=0.88,
                location="ui",
                cursor_locked=False,
                ping_ms=ping_ms,
                uid=uid,
                ocr_count=len(boxes),
                matched_signals=["backpack_kw"],
            )
        if "奇物商城" in all_text and any(kw in all_text for kw in ("推荐", "每日", "礼包", "兑换", "新人福利", "适度娱乐", "充值")) and not live_hud_over_ghost:
            return WorldObservation(
                state=GameState.SHOP_CURIO,
                confidence=0.88,
                location="ui",
                cursor_locked=False,
                ping_ms=ping_ms,
                uid=uid,
                ocr_count=len(boxes),
                matched_signals=["curio_shop_kw"],
            )
        if any(kw in all_text for kw in ("加载中", "正在前往", "连接中")):
            return WorldObservation(
                state=GameState.LOADING,
                confidence=0.88,
                location="ui",
                cursor_locked=False,
                ocr_count=len(boxes),
                matched_signals=["loading_kw"],
            )

        return WorldObservation(
            state=GameState.UNKNOWN,
            confidence=0.2,
            location="unknown",
            cursor_locked=cursor_locked,
            toast_text=toast,
            ping_ms=ping_ms,
            uid=uid,
            ocr_count=len(boxes),
            matched_signals=["unmatched"],
        )
