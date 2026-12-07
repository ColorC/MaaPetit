"""Full-gameplay state machine and facilities for 《星布谷地》(Petit Planet).

Extends MaaPetit beyond launch-day claim tasks with:
- Pluggable zero-steal input capability abstraction (`capabilities.py`)
- Unified 24-state screen classifier & rich HUD/quest/interact observer (`states.py`)
- Capability-aware BFS state router & audited state machine engine (`state_machine.py`)
- Resumable Daily Orchestrator with 06:00 server-clock ledger (`daily_facility.py`)
- Dynamic Event Center discovery & safe reward facility (`event_facility.py`)
- Main/Side Story Quest state machine & dialogue resolver (`story_facility.py`)
- Declarative Custom Homestead Blueprint planner, BOM, and build state machine (`homestead.py`)
"""
from __future__ import annotations

from .capabilities import (
    AdbTouchBackend,
    CapabilityError,
    IdleGuardedForegroundBackend,
    InputBackend,
    TransportCapabilities,
    Win32StrictBackgroundBackend,
    describe_transport,
)
from .daily_facility import DailyLedger, DailyOrchestrator, DailyPlanItem
from .event_facility import EventAutomationFacility, EventTabClassifier, EventTabInfo
from .farming_facility import FarmingFacility, FarmingStatus, parse_wentian_ocr
from .homestead import (
    HomesteadBlueprint,
    HomesteadBuilderFacility,
    HomesteadPlan,
    HomesteadPlanner,
    PlacementSpec,
    TerrainOp,
    ZoneSpec,
    starter_island_blueprint,
)
from .merchant_facility import (
    MerchantActionReport,
    MerchantAndShopFacility,
    detect_occupied_grid_slots,
    extract_coin_balance,
)
from .navigator import (
    MapBeaconNavigator,
    NavigationReport,
    detect_cyan_beacon,
    extract_map_pins,
)
from .player_loop import AutonomousPlayerAgent, MemoQuestEntry, classify_memo_quest
from .state_machine import (
    StateGraph,
    StateMachineEngine,
    StateMachineResult,
    StepEvidence,
    TransitionEdge,
    build_default_state_graph,
)
from .states import (
    GameState,
    HudBadges,
    InteractPrompt,
    OCRBox,
    QuestHudInfo,
    ScreenClassifier,
    WorldObservation,
)
from .story_facility import (
    DialogueFacility,
    QuestObjective,
    QuestParser,
    QuestVerb,
    StoryQuestFacility,
)

__all__ = [
    "AdbTouchBackend",
    "AutonomousPlayerAgent",
    "CapabilityError",
    "DailyLedger",
    "DailyOrchestrator",
    "DailyPlanItem",
    "DialogueFacility",
    "EventAutomationFacility",
    "EventTabClassifier",
    "EventTabInfo",
    "FarmingFacility",
    "FarmingStatus",
    "GameState",
    "HomesteadBlueprint",
    "HomesteadBuilderFacility",
    "HomesteadPlan",
    "HomesteadPlanner",
    "HudBadges",
    "IdleGuardedForegroundBackend",
    "InputBackend",
    "InteractPrompt",
    "MapBeaconNavigator",
    "MemoQuestEntry",
    "MerchantActionReport",
    "MerchantAndShopFacility",
    "NavigationReport",
    "OCRBox",
    "PlacementSpec",
    "QuestHudInfo",
    "QuestObjective",
    "QuestParser",
    "QuestVerb",
    "ScreenClassifier",
    "StateGraph",
    "StateMachineEngine",
    "StateMachineResult",
    "StepEvidence",
    "StoryQuestFacility",
    "TerrainOp",
    "TransitionEdge",
    "TransportCapabilities",
    "Win32StrictBackgroundBackend",
    "WorldObservation",
    "ZoneSpec",
    "build_default_state_graph",
    "classify_memo_quest",
    "describe_transport",
    "detect_cyan_beacon",
    "detect_occupied_grid_slots",
    "extract_coin_balance",
    "extract_map_pins",
    "parse_wentian_ocr",
    "starter_island_blueprint",
]
