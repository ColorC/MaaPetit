"""Declarative Custom Homestead Blueprint planner & resumable builder for 《星布谷地》.

Supports full-island customization beyond upstream MaaPetit:
- Declarative JSON blueprint schema defining:
  * Named island zones (`farm`, `orchard`, `courtyard`, `plaza`, `waterfront`, `decor`)
  * Terrain & infrastructure ops (`flatten`, `elevate`, `water`, `path_tile`, `bridge`)
  * Furniture & facility placements (`item_name`, `category`, `grid_x`, `grid_y`, `rotation_deg`,
    `zone`, `craft_if_missing`, `buy_if_missing`, `priority`)
- Static validation (grid bounds, footprint collisions, rotation multiples of 90°, load budget)
- Supply-chain BOM planner (diffs blueprint against owned inventory + checkpointed placements ->
  ordered crafting / shopping / terrain / placement build plan)
- Resumable build state machine with atomic per-item checkpointing and load-cap guard
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, field
import datetime as dt
import json
from pathlib import Path
from typing import Any

from .capabilities import CapabilityError, TransportCapabilities
from .state_machine import StateMachineEngine
from .states import GameState


@dataclass(frozen=True)
class ZoneSpec:
    zone_id: str
    label: str
    x0: int
    y0: int
    x1: int
    y1: int
    max_load: int = 200

    def contains(self, x: int, y: int) -> bool:
        return self.x0 <= x <= self.x1 and self.y0 <= y <= self.y1

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class TerrainOp:
    op_id: str
    kind: str  # "flatten" | "elevate" | "water" | "path_tile" | "bridge"
    x0: int
    y0: int
    x1: int
    y1: int
    material: str = ""
    priority: int = 10

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class PlacementSpec:
    placement_id: str
    item_name: str
    category: str  # "农牧" | "设施" | "桌椅" | "灯具" | "绿植" | "围栏" | "建筑" | "装饰"
    grid_x: int
    grid_y: int
    width: int = 1
    height: int = 1
    rotation_deg: int = 0
    zone: str = ""
    load_cost: int = 5
    craft_if_missing: bool = True
    buy_if_missing: bool = False
    priority: int = 50
    notes: str = ""

    def footprint_cells(self) -> set[tuple[int, int]]:
        w, h = (self.height, self.width) if (self.rotation_deg % 180) == 90 else (self.width, self.height)
        return {(self.grid_x + dx, self.grid_y + dy) for dx in range(max(1, w)) for dy in range(max(1, h))}

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class HomesteadBlueprint:
    name: str
    version: str = "1.0"
    grid_width: int = 64
    grid_height: int = 64
    max_total_load: int = 1000
    description: str = ""
    zones: list[ZoneSpec] = field(default_factory=list)
    terrain_ops: list[TerrainOp] = field(default_factory=list)
    placements: list[PlacementSpec] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "version": self.version,
            "grid_width": self.grid_width,
            "grid_height": self.grid_height,
            "max_total_load": self.max_total_load,
            "description": self.description,
            "zones": [z.to_dict() for z in self.zones],
            "terrain_ops": [t.to_dict() for t in self.terrain_ops],
            "placements": [p.to_dict() for p in self.placements],
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "HomesteadBlueprint":
        return cls(
            name=str(data["name"]),
            version=str(data.get("version", "1.0")),
            grid_width=int(data.get("grid_width", 64)),
            grid_height=int(data.get("grid_height", 64)),
            max_total_load=int(data.get("max_total_load", 1000)),
            description=str(data.get("description", "")),
            zones=[ZoneSpec(**z) for z in data.get("zones", [])],
            terrain_ops=[TerrainOp(**t) for t in data.get("terrain_ops", [])],
            placements=[PlacementSpec(**p) for p in data.get("placements", [])],
        )

    @classmethod
    def load(cls, path: Path) -> "HomesteadBlueprint":
        raw = json.loads(path.read_text(encoding="utf-8-sig"))
        if not isinstance(raw, dict):
            raise ValueError("家园蓝图文件顶层必须为 JSON 对象")
        return cls.from_dict(raw)

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(self.to_dict(), ensure_ascii=False, indent=2), encoding="utf-8")

    def validate(self) -> list[str]:
        """Validate blueprint geometry, unique IDs, collisions, rotations, and load limits."""
        errors: list[str] = []
        zone_map: dict[str, ZoneSpec] = {}
        for z in self.zones:
            if z.zone_id in zone_map:
                errors.append(f"重复区域 ID：{z.zone_id}")
            zone_map[z.zone_id] = z
            if not (0 <= z.x0 <= z.x1 < self.grid_width and 0 <= z.y0 <= z.y1 < self.grid_height):
                errors.append(f"区域 {z.zone_id} 超出网格范围 {self.grid_width}x{self.grid_height}")

        seen_ops: set[str] = set()
        valid_kinds = {"flatten", "elevate", "water", "path_tile", "bridge"}
        for op in self.terrain_ops:
            if op.op_id in seen_ops:
                errors.append(f"重复地形操作 ID：{op.op_id}")
            seen_ops.add(op.op_id)
            if op.kind not in valid_kinds:
                errors.append(f"地形操作 {op.op_id} 类型无效：{op.kind}")
            if not (0 <= op.x0 <= op.x1 < self.grid_width and 0 <= op.y0 <= op.y1 < self.grid_height):
                errors.append(f"地形操作 {op.op_id} 坐标越界")

        seen_place: set[str] = set()
        occupied: dict[tuple[int, int], str] = {}
        zone_load: dict[str, int] = {}
        total_load = 0

        for p in self.placements:
            if p.placement_id in seen_place:
                errors.append(f"重复摆放 ID：{p.placement_id}")
            seen_place.add(p.placement_id)
            if p.rotation_deg % 90 != 0:
                errors.append(f"摆放项 {p.placement_id} 旋转角 {p.rotation_deg} 不是 90° 倍数")
            if p.zone and p.zone not in zone_map:
                errors.append(f"摆放项 {p.placement_id} 引用未定义区域：{p.zone}")
            for cx, cy in p.footprint_cells():
                if not (0 <= cx < self.grid_width and 0 <= cy < self.grid_height):
                    errors.append(f"摆放项 {p.placement_id} 占格 ({cx},{cy}) 超出岛屿网格")
                    continue
                if p.zone and p.zone in zone_map and not zone_map[p.zone].contains(cx, cy):
                    errors.append(f"摆放项 {p.placement_id} 占格 ({cx},{cy}) 超出所属区域 {p.zone}")
                if (cx, cy) in occupied:
                    errors.append(f"网格冲突 ({cx},{cy})：{p.placement_id} 与 {occupied[(cx, cy)]} 重叠")
                else:
                    occupied[(cx, cy)] = p.placement_id
            total_load += max(0, p.load_cost)
            if p.zone:
                zone_load[p.zone] = zone_load.get(p.zone, 0) + max(0, p.load_cost)

        if total_load > self.max_total_load:
            errors.append(f"总负荷 {total_load} 超出上限 {self.max_total_load}")
        for zid, used in zone_load.items():
            z = zone_map.get(zid)
            if z and used > z.max_load:
                errors.append(f"区域 {zid} 负荷 {used} 超出上限 {z.max_load}")
        return errors


@dataclass
class HomesteadPlan:
    blueprint_name: str
    valid: bool
    validation_errors: list[str]
    backend: str
    executable_on_backend: bool
    missing_capabilities: list[str]
    total_load: int
    max_total_load: int
    bom_required: dict[str, int]
    bom_missing: dict[str, int]
    craft_queue: list[dict[str, Any]]
    buy_queue: list[dict[str, Any]]
    pending_terrain_ops: list[dict[str, Any]]
    pending_placements: list[dict[str, Any]]
    completed_count: int

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


class HomesteadPlanner:
    """Computes validated BOM, procurement queues, and build steps from a blueprint."""

    REQUIRED_CAPS = ("press_key", "click_ui", "drag_ui")

    def plan(
        self,
        blueprint: HomesteadBlueprint,
        capabilities: TransportCapabilities,
        *,
        owned_inventory: dict[str, int] | None = None,
        completed_ids: set[str] | None = None,
    ) -> HomesteadPlan:
        errors = blueprint.validate()
        done = set(completed_ids or ())
        inv = dict(owned_inventory or {})

        pending_terrain = sorted(
            [op for op in blueprint.terrain_ops if op.op_id not in done],
            key=lambda x: (x.priority, x.op_id),
        )
        pending_place = sorted(
            [p for p in blueprint.placements if p.placement_id not in done],
            key=lambda x: (x.priority, x.grid_y, x.grid_x, x.placement_id),
        )

        bom_req: dict[str, int] = {}
        item_policy: dict[str, tuple[bool, bool]] = {}
        for p in pending_place:
            bom_req[p.item_name] = bom_req.get(p.item_name, 0) + 1
            prev_c, prev_b = item_policy.get(p.item_name, (False, False))
            item_policy[p.item_name] = (prev_c or p.craft_if_missing, prev_b or p.buy_if_missing)

        bom_missing: dict[str, int] = {}
        craft_queue: list[dict[str, Any]] = []
        buy_queue: list[dict[str, Any]] = []
        for item, need in sorted(bom_req.items()):
            have = max(0, int(inv.get(item, 0)))
            deficit = max(0, need - have)
            if deficit > 0:
                bom_missing[item] = deficit
                can_craft, can_buy = item_policy[item]
                if can_craft:
                    craft_queue.append({"item_name": item, "count": deficit, "station": "创想台/创想卡集"})
                elif can_buy:
                    buy_queue.append({"item_name": item, "count": deficit, "shop": "格连商店/米友家装"})

        missing_caps = [c for c in self.REQUIRED_CAPS if not capabilities.supports(c)]
        total_load = sum(max(0, p.load_cost) for p in blueprint.placements)

        return HomesteadPlan(
            blueprint_name=blueprint.name,
            valid=len(errors) == 0,
            validation_errors=errors,
            backend=capabilities.backend,
            executable_on_backend=len(missing_caps) == 0 and len(errors) == 0,
            missing_capabilities=missing_caps,
            total_load=total_load,
            max_total_load=blueprint.max_total_load,
            bom_required=bom_req,
            bom_missing=bom_missing,
            craft_queue=craft_queue,
            buy_queue=buy_queue,
            pending_terrain_ops=[t.to_dict() for t in pending_terrain],
            pending_placements=[p.to_dict() for p in pending_place],
            completed_count=len(done),
        )


class HomesteadBuilderFacility:
    """Resumable custom-homestead build state machine with per-item checkpoints."""

    def __init__(self, checkpoint_path: Path | None = None, planner: HomesteadPlanner | None = None) -> None:
        self.checkpoint_path = checkpoint_path
        self.planner = planner or HomesteadPlanner()

    def _load_completed(self) -> set[str]:
        if self.checkpoint_path is None or not self.checkpoint_path.is_file():
            return set()
        try:
            raw = json.loads(self.checkpoint_path.read_text(encoding="utf-8"))
            return set(raw.get("completed_ids", []))
        except Exception:
            return set()

    def _save_checkpoint(self, blueprint_name: str, completed_ids: set[str], last_item: str) -> None:
        if self.checkpoint_path is None:
            return
        self.checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "blueprint_name": blueprint_name,
            "updated_at": dt.datetime.now().astimezone().isoformat(timespec="seconds"),
            "last_item": last_item,
            "completed_ids": sorted(completed_ids),
        }
        tmp = self.checkpoint_path.with_suffix(".tmp")
        tmp.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
        tmp.replace(self.checkpoint_path)

    def execute_batch(
        self,
        engine: StateMachineEngine,
        blueprint: HomesteadBlueprint,
        *,
        owned_inventory: dict[str, int] | None = None,
        max_items: int = 10,
        dry_run: bool = False,
    ) -> dict[str, Any]:
        completed = self._load_completed()
        plan = self.planner.plan(
            blueprint,
            engine.backend.capabilities,
            owned_inventory=owned_inventory,
            completed_ids=completed,
        )
        if not plan.valid:
            return {"ok": False, "state": "invalid_blueprint", "plan": plan.to_dict()}
        if dry_run:
            return {"ok": True, "state": "planned", "plan": plan.to_dict()}
        if not plan.executable_on_backend:
            return {
                "ok": False,
                "state": "blocked_capability",
                "missing_capabilities": plan.missing_capabilities,
                "plan": plan.to_dict(),
            }

        placed_now: list[str] = []
        # Step 1: Terrain ops (if any)
        if plan.pending_terrain_ops:
            nav_t = engine.navigate_to(GameState.HOMESTEAD_TERRAIN_MODE, max_steps=6)
            if not nav_t.ok:
                return {"ok": False, "state": "terrain_mode_failed", "nav": nav_t.to_dict(), "plan": plan.to_dict()}
            for op in plan.pending_terrain_ops[:max_items]:
                # Drag across terrain rectangle in normalized build viewport
                sx = 280 + int((op["x0"] / max(1, blueprint.grid_width)) * 720)
                sy = 140 + int((op["y0"] / max(1, blueprint.grid_height)) * 440)
                ex = 280 + int((op["x1"] / max(1, blueprint.grid_width)) * 720)
                ey = 140 + int((op["y1"] / max(1, blueprint.grid_height)) * 440)
                engine.backend.drag(sx, sy, ex, ey, duration_ms=350, post_delay=0.6)
                completed.add(op["op_id"])
                placed_now.append(op["op_id"])
                self._save_checkpoint(blueprint.name, completed, op["op_id"])

        # Step 2: Furniture / facility placements
        remaining_budget = max(0, max_items - len(placed_now))
        if remaining_budget > 0 and plan.pending_placements:
            nav_b = engine.navigate_to(GameState.HOMESTEAD_BUILD_MODE, max_steps=6)
            if not nav_b.ok:
                return {
                    "ok": False,
                    "state": "build_mode_failed",
                    "placed_now": placed_now,
                    "nav": nav_b.to_dict(),
                    "plan": plan.to_dict(),
                }
            for item in plan.pending_placements[:remaining_budget]:
                try:
                    _, boxes, obs = engine.observe()
                    if "负荷已达上限" in obs.toast_text:
                        return {
                            "ok": False,
                            "state": "load_cap_reached",
                            "placed_now": placed_now,
                            "plan": plan.to_dict(),
                        }
                    cat_hit = next((b for b in boxes if item["category"] in b.text), None)
                    if cat_hit is not None:
                        engine.backend.click(*cat_hit.center, post_delay=0.45)
                    _, boxes2, _ = engine.observe()
                    item_hit = next((b for b in boxes2 if item["item_name"] in b.text), None)
                    if item_hit is None:
                        return {
                            "ok": False,
                            "state": "item_not_in_catalog",
                            "missing_item": item["item_name"],
                            "placed_now": placed_now,
                            "plan": plan.to_dict(),
                        }
                    engine.backend.click(*item_hit.center, post_delay=0.5)
                    tx = 280 + int((item["grid_x"] / max(1, blueprint.grid_width)) * 720)
                    ty = 140 + int((item["grid_y"] / max(1, blueprint.grid_height)) * 440)
                    engine.backend.drag(640, 360, tx, ty, duration_ms=300, post_delay=0.4)
                    rot_steps = (int(item["rotation_deg"]) % 360) // 90
                    for _ in range(rot_steps):
                        engine.backend.click(1080, 560, post_delay=0.25)
                    engine.backend.click(1160, 620, post_delay=0.6)  # Confirm placement
                    completed.add(item["placement_id"])
                    placed_now.append(item["placement_id"])
                    self._save_checkpoint(blueprint.name, completed, item["placement_id"])
                except CapabilityError as err:
                    return {
                        "ok": False,
                        "state": "blocked_capability",
                        "error": str(err),
                        "placed_now": placed_now,
                    }

        return {
            "ok": True,
            "state": "batch_completed",
            "placed_now": placed_now,
            "completed_total": len(completed),
            "plan": plan.to_dict(),
        }


def starter_island_blueprint() -> HomesteadBlueprint:
    """Reference modular full-island homestead blueprint (ready for user customization)."""
    return HomesteadBlueprint(
        name="efficiency-cozy-island-v1",
        version="1.0",
        grid_width=64,
        grid_height=64,
        max_total_load=1000,
        description="高效日常动线 + 观景家园示例蓝图：农田稻草人区、手工烹饪工坊区、迎宾广场与滨海垂钓栈道",
        zones=[
            ZoneSpec("farm_zone", "高效农田与稻草人区", 4, 4, 24, 24, max_load=260),
            ZoneSpec("craft_courtyard", "手工台与烹饪工坊院", 26, 4, 44, 22, max_load=240),
            ZoneSpec("plaza_zone", "中心迎宾广场与飞件箱区", 20, 26, 44, 44, max_load=260),
            ZoneSpec("waterfront", "滨海休闲与垂钓区", 4, 46, 58, 60, max_load=240),
        ],
        terrain_ops=[
            TerrainOp("path-main-ns", "path_tile", 31, 6, 33, 45, material="石板小路", priority=1),
            TerrainOp("path-farm-ew", "path_tile", 10, 14, 31, 16, material="木栈道", priority=2),
            TerrainOp("water-pond-01", "water", 48, 48, 56, 56, material="景观荷塘", priority=3),
            TerrainOp("bridge-pond-01", "bridge", 51, 48, 53, 56, material="木拱桥", priority=4),
        ],
        placements=[
            PlacementSpec("farm-scarecrow-01", "守耕稻草人", "设施", 14, 14, 2, 2, 0, "farm_zone", 15, True, False, 10, "覆盖核心农田自动浇水"),
            PlacementSpec("farm-plot-01", "肥沃农田", "农牧", 8, 8, 4, 4, 0, "farm_zone", 10, True, False, 11),
            PlacementSpec("farm-plot-02", "肥沃农田", "农牧", 18, 8, 4, 4, 0, "farm_zone", 10, True, False, 12),
            PlacementSpec("farm-flowerbed-01", "鲜花花圃", "农牧", 8, 18, 4, 3, 0, "farm_zone", 8, True, False, 13, "稳定产出染发与赠礼鲜花"),
            PlacementSpec("craft-bench-01", "创想手工台", "设施", 30, 10, 2, 2, 0, "craft_courtyard", 12, True, False, 20),
            PlacementSpec("craft-stove-01", "田园烹饪灶", "设施", 36, 10, 2, 2, 90, "craft_courtyard", 12, True, False, 21),
            PlacementSpec("craft-storage-01", "大容量储物箱", "设施", 40, 10, 2, 1, 0, "craft_courtyard", 8, True, False, 22),
            PlacementSpec("plaza-fountain-01", "星光喷泉", "装饰", 30, 33, 4, 4, 0, "plaza_zone", 25, False, True, 30),
            PlacementSpec("plaza-lamp-01", "暖光路灯", "灯具", 28, 32, 1, 1, 0, "plaza_zone", 5, True, True, 31),
            PlacementSpec("plaza-lamp-02", "暖光路灯", "灯具", 36, 32, 1, 1, 180, "plaza_zone", 5, True, True, 32),
            PlacementSpec("plaza-bench-01", "花藤长椅", "桌椅", 26, 36, 3, 1, 90, "plaza_zone", 8, True, True, 33),
            PlacementSpec("waterfront-chair-01", "海风躺椅", "桌椅", 14, 52, 2, 2, 0, "waterfront", 8, True, True, 40),
            PlacementSpec("waterfront-parasol-01", "遮阳花伞", "装饰", 17, 52, 2, 2, 0, "waterfront", 8, False, True, 41),
        ],
    )
