"""VLABench benchmark node configuration.

Shared fields come from `_core.config.BaseBenchmarkConfig`; VLABench-specific
suites, camera routing, control/gripper semantics, and asset path resolution
live here.
"""

from __future__ import annotations

import os
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, ClassVar

import yaml


def _import_core(name: str):
    """Import `_core.<name>` without keeping the parent directory on sys.path."""
    import importlib

    try:
        return importlib.import_module("_core." + name)
    except ImportError:
        p = str(Path(__file__).resolve().parents[1])
        sys.path.insert(0, p)
        try:
            return importlib.import_module("_core." + name)
        finally:
            if p in sys.path:
                sys.path.remove(p)


_m = _import_core("config")
BaseBenchmarkConfig = _m.BaseBenchmarkConfig
fill_base = _m.fill_base
read_yaml = _m.read_yaml
derive_episode_seed = _m.derive_episode_seed
resolve_and_validate_plan = _m.resolve_and_validate_plan

# 7D proprio state joint names: robot-base XYZ (m) + extrinsic 'xyz' Euler (rad) + gripper.
# Policy configs (e.g. lerobot_infer state_joints) must match these names verbatim.
STATE_JOINTS: list[str] = [
    "eef_pos_x",
    "eef_pos_y",
    "eef_pos_z",
    "eef_euler_x",
    "eef_euler_y",
    "eef_euler_z",
    "gripper",
]

STATE_SEMANTICS: list[str] = [
    "eef_pos_robot_x_m",
    "eef_pos_robot_y_m",
    "eef_pos_robot_z_m",
    "eef_euler_xyz_rx_rad",
    "eef_euler_xyz_ry_rad",
    "eef_euler_xyz_rz_rad",
    "gripper_state",
]

# Official VLABench deterministic evaluation tracks (JSON files under
# VLABench/configs/evaluation/tracks/<track>.json).
TRACK_SUITES: tuple[str, ...] = (
    "track_1_in_distribution",
    "track_2_cross_category",
    "track_3_common_sense",
    "track_4_semantic_instruction",
    "track_6_unseen_texture",
)

# LeRobot VLABench integration suites (seed-driven random_init=True).
PRIMITIVE_TASKS: tuple[str, ...] = (
    "select_fruit",
    "select_toy",
    "select_chemistry_tube",
    "add_condiment",
    "select_book",
    "select_painting",
    "select_drink",
    "insert_flower",
    "select_billiards",
    "select_ingredient",
    "select_mahjong",
    "select_poker",
    # Physical-reasoning tasks
    "density_qa",
    "friction_qa",
    "magnetism_qa",
    "reflection_qa",
    "simple_cuestick_usage",
    "simple_seesaw_usage",
    "sound_speed_qa",
    "thermal_expansion_qa",
    "weight_qa",
)

COMPOSITE_TASKS: tuple[str, ...] = (
    "cluster_billiards",
    "cluster_book",
    "cluster_drink",
    "cluster_toy",
    "cook_dishes",
    "cool_drink",
    "find_unseen_object",
    "get_coffee",
    "hammer_nail",
    "heat_food",
    "make_juice",
    "play_mahjong",
    "play_math_game",
    "play_poker",
    "play_snooker",
    "rearrange_book",
    "rearrange_chemistry_tube",
    "set_dining_table",
    "set_study_table",
    "store_food",
    "take_chemistry_experiment",
    "use_seesaw_complex",
)

SEED_SUITES: dict[str, tuple[str, ...]] = {
    "primitive": PRIMITIVE_TASKS,
    "composite": COMPOSITE_TASKS,
}

ALL_KNOWN_SUITES: tuple[str, ...] = (*TRACK_SUITES, *SEED_SUITES.keys())

# VLABench dm_env renders 4 cameras in fixed order:
#   rgb[0] = right, rgb[1] = left, rgb[2] = front, rgb[3] = wrist.
# (Verified against VLABench/evaluation/model/policy/openpi.py:63 and
# VLABench/scripts/convert_to_lerobot.py:82-84.)
CAMERA_NAME_TO_INDEX: dict[str, int] = {
    "right": 0,
    "left": 1,
    "front": 2,
    "wrist": 3,
}

DEFAULT_CAMERA_MAP: dict[str, str] = {
    "image/camera1": "right",
    "image/camera2": "left",
    "image/camera3": "front",
    "image/wrist": "wrist",
}

CONTROL_MODES: tuple[str, ...] = ("eef_abs", "eef_delta")
GRIPPER_MODES: tuple[str, ...] = ("continuous", "threshold")


def _read_benchmarks_yaml(path: Path | None = None) -> dict[str, Any]:
    target = path or (Path.home() / ".PhyAgentOS" / "benchmarks.yaml")
    if not target.is_file():
        return {}
    try:
        data = yaml.safe_load(target.read_text(encoding="utf-8")) or {}
        return data if isinstance(data, dict) else {}
    except Exception:
        return {}


def resolve_assets_dir(configured: str | None = None) -> str | None:
    """Resolve VLABench external assets directory (containing `obj/` and `scenes/`).

    Priority: explicit config -> `VLABENCH_ASSETS_DIR` env -> `~/.PhyAgentOS/benchmarks.yaml`
    `vlabench.assets_dir` -> default `~/.PhyAgentOS/cache/vlabench/assets` (if present).
    """
    candidates: list[str] = []
    if configured:
        candidates.append(configured)
    env_dir = os.environ.get("VLABENCH_ASSETS_DIR", "").strip()
    if env_dir:
        candidates.append(env_dir)
    bench_cfg = _read_benchmarks_yaml()
    vb_cfg = bench_cfg.get("vlabench")
    if isinstance(vb_cfg, dict) and vb_cfg.get("assets_dir"):
        candidates.append(str(vb_cfg["assets_dir"]))

    for cand in candidates:
        expanded = str(Path(os.path.expandvars(cand)).expanduser().resolve())
        return expanded

    default_cache = Path.home() / ".PhyAgentOS" / "cache" / "vlabench" / "assets"
    if default_cache.is_dir():
        return str(default_cache.resolve())
    return None


def _normalize_camera_map(raw: Any) -> dict[str, int]:
    """Validate and resolve `camera_map` ({dora_channel: name_or_index}) to {channel: int}."""
    if raw is None:
        raw = DEFAULT_CAMERA_MAP
    if not isinstance(raw, dict) or not raw:
        raise ValueError(f"camera_map must be a non-empty mapping, got {raw!r}")
    resolved: dict[str, int] = {}
    for channel, target in raw.items():
        ch = str(channel).strip()
        if not ch:
            raise ValueError("camera_map contains an empty channel name")
        if isinstance(target, bool):
            raise ValueError(f"camera_map[{ch!r}] cannot be bool: {target!r}")
        if isinstance(target, int):
            if not 0 <= target <= 3:
                raise ValueError(
                    f"camera_map[{ch!r}] index must be in 0..3, got {target}"
                )
            resolved[ch] = target
        elif isinstance(target, str):
            key = target.strip().lower()
            if key in CAMERA_NAME_TO_INDEX:
                resolved[ch] = CAMERA_NAME_TO_INDEX[key]
            elif key.isdigit() and 0 <= int(key) <= 3:
                resolved[ch] = int(key)
            else:
                raise ValueError(
                    f"camera_map[{ch!r}] unknown camera {target!r}; "
                    f"expected one of {sorted(CAMERA_NAME_TO_INDEX)} or 0..3"
                )
        else:
            raise ValueError(
                f"camera_map[{ch!r}] must be camera name or int index, got {target!r}"
            )
    return resolved


@dataclass
class VLABenchConfig(BaseBenchmarkConfig):
    benchmark: str = "vlabench"
    suite: str = "primitive"
    robot: str = "franka"
    # Action semantics:
    # - eef_abs:   7D [x, y, z (robot frame), rx, ry, rz (extrinsic xyz rad), gripper]
    # - eef_delta: 7D delta added to current robot-frame EEF pose + absolute gripper
    control_mode: str = "eef_abs"
    # Gripper mapping to Franka finger qpos (open=0.04, closed=0.0):
    # - continuous: clip(g, 0, 1) * 0.04   (matches huggingface/lerobot vlabench.py)
    # - threshold:  0.04 if g >= gripper_open_threshold else 0.0  (matches OpenPI)
    gripper_mode: str = "continuous"
    gripper_open_threshold: float = 0.1
    # Rendering & cameras
    camera_height: int = 480
    camera_width: int = 480
    camera_map: dict[str, int] = field(
        default_factory=lambda: _normalize_camera_map(DEFAULT_CAMERA_MAP)
    )
    # Episode / physics parameters
    reset_wait_step: int = 10
    max_substeps: int = 1
    qpos_tolerance: float = 1e-2
    ik_max_steps: int = 100
    max_reset_attempts: int = 20
    # Seed-based suite episode count per task (default 10, matching LeRobot docs)
    episodes_per_task: int = 10
    # Optional custom task list when suite == "custom"
    custom_tasks: list[str] = field(default_factory=list)
    # Evaluation flags
    eval_unseen: bool | None = None
    intention_score_threshold: float = 0.1
    # External asset root (containing `obj/` and `scenes/`) and optional tracks dir
    assets_dir: str | None = None
    tracks_dir: str | None = None
    overlay_dir: str | None = None
    policy_id: str = "smolvla_vlabench"

    BUILTIN_MAX_STEPS: ClassVar[dict[str, int]] = {
        "primitive": 500,
        "composite": 500,
        "track_1_in_distribution": 200,
        "track_2_cross_category": 200,
        "track_3_common_sense": 200,
        "track_4_semantic_instruction": 200,
        "track_6_unseen_texture": 200,
    }


def load_config(path: str | Path) -> VLABenchConfig:
    data = read_yaml(path)
    cfg = VLABenchConfig()
    fill_base(cfg, data)

    cfg.robot = str(data.get("robot", cfg.robot)).strip()
    if not cfg.robot:
        raise ValueError("robot must be a non-empty string")

    cfg.control_mode = str(data.get("control_mode", cfg.control_mode)).strip().lower()
    if cfg.control_mode not in CONTROL_MODES:
        raise ValueError(
            f"control_mode must be one of {CONTROL_MODES}, got {cfg.control_mode!r}"
        )

    cfg.gripper_mode = str(data.get("gripper_mode", cfg.gripper_mode)).strip().lower()
    if cfg.gripper_mode not in GRIPPER_MODES:
        raise ValueError(
            f"gripper_mode must be one of {GRIPPER_MODES}, got {cfg.gripper_mode!r}"
        )
    cfg.gripper_open_threshold = float(
        data.get("gripper_open_threshold", cfg.gripper_open_threshold)
    )

    cfg.camera_height = int(data.get("camera_height", cfg.camera_height))
    cfg.camera_width = int(data.get("camera_width", cfg.camera_width))
    if cfg.camera_height < 1 or cfg.camera_width < 1:
        raise ValueError(
            f"camera dimensions must be >= 1, got {cfg.camera_height}x{cfg.camera_width}"
        )
    cfg.camera_map = _normalize_camera_map(data.get("camera_map"))

    cfg.reset_wait_step = int(data.get("reset_wait_step", cfg.reset_wait_step))
    cfg.max_substeps = int(data.get("max_substeps", cfg.max_substeps))
    cfg.qpos_tolerance = float(data.get("qpos_tolerance", cfg.qpos_tolerance))
    cfg.ik_max_steps = int(data.get("ik_max_steps", cfg.ik_max_steps))
    cfg.max_reset_attempts = int(data.get("max_reset_attempts", cfg.max_reset_attempts))
    cfg.episodes_per_task = int(data.get("episodes_per_task", cfg.episodes_per_task))
    cfg.intention_score_threshold = float(
        data.get("intention_score_threshold", cfg.intention_score_threshold)
    )
    if cfg.reset_wait_step < 0:
        raise ValueError(f"reset_wait_step must be >= 0, got {cfg.reset_wait_step}")
    if cfg.max_substeps < 1:
        raise ValueError(f"max_substeps must be >= 1, got {cfg.max_substeps}")
    if cfg.ik_max_steps < 1:
        raise ValueError(f"ik_max_steps must be >= 1, got {cfg.ik_max_steps}")
    if cfg.max_reset_attempts < 1:
        raise ValueError(f"max_reset_attempts must be >= 1, got {cfg.max_reset_attempts}")
    if cfg.episodes_per_task < 1:
        raise ValueError(f"episodes_per_task must be >= 1, got {cfg.episodes_per_task}")

    raw_custom = data.get("custom_tasks") or []
    if isinstance(raw_custom, str):
        raw_custom = [t.strip() for t in raw_custom.split(",") if t.strip()]
    cfg.custom_tasks = [str(t).strip() for t in raw_custom if str(t).strip()]

    if "eval_unseen" in data and data["eval_unseen"] is not None:
        cfg.eval_unseen = bool(data["eval_unseen"])

    cfg.assets_dir = resolve_assets_dir(data.get("assets_dir"))
    if data.get("tracks_dir"):
        cfg.tracks_dir = str(
            Path(os.path.expandvars(str(data["tracks_dir"]))).expanduser().resolve()
        )
    if data.get("overlay_dir"):
        cfg.overlay_dir = str(
            Path(os.path.expandvars(str(data["overlay_dir"]))).expanduser().resolve()
        )

    # Resolve relative output paths against config file directory so serve-mode
    # callers running from another cwd get stable artifact paths.
    cfg_dir = Path(path).expanduser().resolve().parent
    for field_name in ("result_dir", "record_dir"):
        val = getattr(cfg, field_name)
        if isinstance(val, str) and val and not os.path.isabs(val):
            setattr(cfg, field_name, str((cfg_dir / val).resolve()))

    if cfg.suite == "custom" and not cfg.custom_tasks:
        raise ValueError("suite='custom' requires a non-empty custom_tasks list")

    return cfg


BenchmarkNodeConfig = VLABenchConfig
