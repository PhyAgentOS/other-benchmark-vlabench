"""VLABench benchmark adapter: env lifecycle, camera routing, IK, and multi-suite support.

All VLABench / MuJoCo / dm_control details are isolated here; `_core` remains
completely simulator-agnostic.
"""

from __future__ import annotations

import contextlib
import copy
import json
import math
import os
import random
import sys
from pathlib import Path
from typing import Any, Callable

import numpy as np


def _import_core(name: str):
    """Import `_core.<name>` without keeping parent dir permanently on sys.path."""
    import importlib

    try:
        return importlib.import_module("_core." + name)
    except ImportError:
        p = str(Path(__file__).resolve().parents[2])
        sys.path.insert(0, p)
        try:
            return importlib.import_module("_core." + name)
        finally:
            if p in sys.path:
                sys.path.remove(p)


_m = _import_core("adapter")
StepOutcome = _m.StepOutcome

# Default Franka base world position in VLABench/configs/robot_config.json.
DEFAULT_ROBOT_BASE_XYZ = np.array([0.0, -0.4, 0.78], dtype=np.float64)
FRANKA_FINGER_OPEN = 0.04


# ------------------------------------------------------------ orientation math


def euler_to_quaternion_wxyz(roll: float, pitch: float, yaw: float) -> np.ndarray:
    """Convert scipy extrinsic 'xyz' Euler angles (rad) to `(w, x, y, z)` quaternion.

    Matches `VLABench.utils.utils.euler_to_quaternion` and
    `scipy.spatial.transform.Rotation.from_euler('xyz', [roll, pitch, yaw])`.
    """
    cy = math.cos(yaw * 0.5)
    sy = math.sin(yaw * 0.5)
    cp = math.cos(pitch * 0.5)
    sp = math.sin(pitch * 0.5)
    cr = math.cos(roll * 0.5)
    sr = math.sin(roll * 0.5)

    qw = cr * cp * cy + sr * sp * sy
    qx = sr * cp * cy - cr * sp * sy
    qy = cr * sp * cy + sr * cp * sy
    qz = cr * cp * sy - sr * sp * cy
    return np.array([qw, qx, qy, qz], dtype=np.float64)


def quaternion_wxyz_to_euler(quat: np.ndarray) -> np.ndarray:
    """Convert `(w, x, y, z)` quaternion to scipy extrinsic 'xyz' Euler angles (rad).

    Uses scipy when available (matching VLABench's `quaternion_to_euler`), with an
    exact analytical fallback so unit tests run identically without scipy.
    """
    q = np.asarray(quat, dtype=np.float64).reshape(4)
    norm = float(np.linalg.norm(q))
    if norm < 1e-12:
        return np.zeros(3, dtype=np.float64)
    qw, qx, qy, qz = (q / norm).tolist()

    try:
        from scipy.spatial.transform import Rotation

        return np.asarray(
            Rotation.from_quat([qx, qy, qz, qw]).as_euler("xyz", degrees=False),
            dtype=np.float64,
        )
    except ImportError:
        pass

    sinp = 2.0 * (qw * qy - qz * qx)
    if abs(sinp) >= 1.0 - 1e-7:
        pitch = math.copysign(math.pi * 0.5, sinp)
        roll = math.atan2(2.0 * (qx * qy - qw * qz), 1.0 - 2.0 * (qx * qx + qz * qz))
        yaw = 0.0
    else:
        pitch = math.asin(sinp)
        roll = math.atan2(2.0 * (qw * qx + qy * qz), 1.0 - 2.0 * (qx * qx + qy * qy))
        yaw = math.atan2(2.0 * (qw * qz + qx * qy), 1.0 - 2.0 * (qy * qy + qz * qz))
    return np.array([roll, pitch, yaw], dtype=np.float64)


# ---------------------------------------------------------- VLABENCH_ROOT overlay


def _sync_symlink(link_path: Path, target: Path) -> None:
    if link_path.is_symlink():
        if link_path.resolve() == target.resolve():
            return
        link_path.unlink()
    elif link_path.exists():
        raise RuntimeError(
            f"Overlay path {link_path} already exists as a non-symlink; "
            "cannot bind VLABench external assets safely"
        )
    link_path.symlink_to(target.resolve())


def prepare_vlabench_root(
    package_root: Path,
    assets_dir: Path | None,
    overlay_dir: Path | None = None,
) -> Path:
    """Resolve a VLABENCH_ROOT directory that has `configs/` plus full `assets/`.

    Upstream `VLABench/__init__.py` overwrites `os.environ['VLABENCH_ROOT']` to
    `package_root` on Linux, while large mesh/scene assets (`obj/` and `scenes/`,
    ~12 GB) must live outside the immutable Forge Node bundle. When external
    `assets_dir` is provided, we build a lightweight symlink overlay combining
    the installed package's `configs/`, `assets/base`, and `assets/robots` with
    the external `assets_dir/obj` and `assets_dir/scenes`, leaving site-packages
    strictly untouched.
    """
    pkg = package_root.resolve()
    pkg_assets = pkg / "assets"

    if assets_dir is None:
        missing = [d for d in ("obj", "scenes") if not (pkg_assets / d).is_dir()]
        if missing:
            raise FileNotFoundError(
                f"VLABench assets missing under {pkg_assets}: {missing}. "
                "Download `lerobot/vlabench-assets` and set VLABENCH_ASSETS_DIR "
                "(or `assets_dir` in benchmark.yaml / `~/.PhyAgentOS/benchmarks.yaml`)."
            )
        return pkg

    ext = assets_dir.resolve()
    # Support both `assets_dir/{obj,scenes}` and `assets_dir/assets/{obj,scenes}`.
    if not (ext / "obj").is_dir() and (ext / "assets" / "obj").is_dir():
        ext = ext / "assets"

    obj_src = ext / "obj"
    scenes_src = ext / "scenes"
    if not scenes_src.is_dir() and (ext / "scene").is_dir():
        scenes_src = ext / "scene"

    missing = []
    if not obj_src.is_dir():
        missing.append(str(obj_src))
    if not scenes_src.is_dir():
        missing.append(str(scenes_src))
    if missing:
        raise FileNotFoundError(
            "VLABench external assets directory is incomplete; missing: "
            + ", ".join(missing)
        )

    if ext == pkg_assets:
        return pkg

    overlay = (
        overlay_dir.resolve()
        if overlay_dir is not None
        else (Path.home() / ".PhyAgentOS" / "cache" / "vlabench" / "root_overlay").resolve()
    )
    (overlay / "assets").mkdir(parents=True, exist_ok=True)
    _sync_symlink(overlay / "configs", pkg / "configs")
    if (pkg_assets / "base").is_dir():
        _sync_symlink(overlay / "assets" / "base", pkg_assets / "base")
    if (pkg_assets / "robots").is_dir():
        _sync_symlink(overlay / "assets" / "robots", pkg_assets / "robots")
    _sync_symlink(overlay / "assets" / "obj", obj_src)
    _sync_symlink(overlay / "assets" / "scenes", scenes_src)
    return overlay


# --------------------------------------------------------------- image helper


def _coerce_rgb_hwc(frame: np.ndarray, height: int, width: int) -> np.ndarray:
    """Coerce raw camera array to contiguous `(height, width, 3)` uint8."""
    arr = np.asarray(frame)
    while arr.ndim > 3 and arr.shape[0] == 1:
        arr = arr[0]
    if arr.ndim == 3 and arr.shape[0] in (1, 3, 4) and arr.shape[-1] not in (1, 3, 4):
        arr = np.transpose(arr, (1, 2, 0))
    if arr.ndim == 2:
        arr = np.stack([arr, arr, arr], axis=-1)
    if arr.ndim != 3:
        raise ValueError(f"Unexpected VLABench camera frame shape: {arr.shape}")
    if arr.shape[-1] == 1:
        arr = np.repeat(arr, 3, axis=-1)
    elif arr.shape[-1] == 4:
        arr = arr[..., :3]
    elif arr.shape[-1] != 3:
        raise ValueError(f"Unexpected VLABench camera channel count: {arr.shape}")

    if arr.dtype != np.uint8:
        if np.issubdtype(arr.dtype, np.floating) and arr.size and float(np.max(arr)) <= 1.0:
            arr = np.clip(arr * 255.0, 0.0, 255.0).astype(np.uint8)
        else:
            arr = np.clip(arr, 0, 255).astype(np.uint8)

    if arr.shape[:2] != (height, width):
        arr = _resize_rgb(arr, height, width)
    return np.ascontiguousarray(arr, dtype=np.uint8)


def _resize_rgb(arr: np.ndarray, height: int, width: int) -> np.ndarray:
    try:
        import cv2

        return cv2.resize(arr, (width, height), interpolation=cv2.INTER_AREA)
    except ImportError:
        pass
    try:
        from PIL import Image as PILImage

        return np.asarray(
            PILImage.fromarray(arr).resize((width, height), PILImage.BILINEAR),
            dtype=np.uint8,
        )
    except ImportError:
        # Pure-numpy nearest-neighbor fallback for minimal unit-test envs.
        ys = np.linspace(0, arr.shape[0] - 1, height).astype(np.int64)
        xs = np.linspace(0, arr.shape[1] - 1, width).astype(np.int64)
        return arr[np.ix_(ys, xs)]


# --------------------------------------------------------------- suite specs


class _SuiteSpec:
    """In-memory task/episode catalog for a single VLABench suite."""

    def __init__(
        self,
        name: str,
        tasks: list[str],
        episode_configs: dict[str, list[dict[str, Any]]] | None,
        episodes_per_task: int,
    ) -> None:
        self.name = name
        self.tasks = tasks
        self.episode_configs = episode_configs
        self.episodes_per_task = episodes_per_task

    @property
    def is_track(self) -> bool:
        return self.episode_configs is not None

    @property
    def num_tasks(self) -> int:
        return len(self.tasks)

    def task_name(self, task_id: int) -> str:
        return self.tasks[task_id]

    def num_init_states(self, task_id: int) -> int:
        if self.episode_configs is not None:
            return len(self.episode_configs[self.tasks[task_id]])
        return self.episodes_per_task

    def episode_config_for(self, task_id: int, init_state_id: int) -> dict[str, Any] | None:
        if self.episode_configs is None:
            return None
        return copy.deepcopy(self.episode_configs[self.tasks[task_id]][init_state_id])

    def instruction_hint(self, task_id: int, init_state_id: int | None = None) -> str:
        name = self.tasks[task_id]
        if self.episode_configs is not None:
            configs = self.episode_configs[name]
            idx = 0 if init_state_id is None else init_state_id
            if 0 <= idx < len(configs):
                task_block = configs[idx].get("task", {})
                instrs = task_block.get("instructions") or task_block.get("instruction")
                if isinstance(instrs, list) and instrs:
                    return str(instrs[0])
                if isinstance(instrs, str) and instrs:
                    return instrs
        return name.replace("_", " ")


# -------------------------------------------------------------------- adapter


class VLABenchAdapter:
    """In-process VLABench adapter implementing Forge's `_core.adapter.BenchmarkAdapter`."""

    SUCCESS_SOURCE = "env.task.should_terminate_episode"
    RECORD_FPS = 10.0
    ACTION_DIM = 7
    # Seed-based suites (`primitive` / `composite`) generate episode-specific instructions
    # inside `load_env` / `reset_episode`; instruct `_core.runner` to fetch the exact
    # instruction after reset before issuing `set_instruction`.
    INSTRUCTION_AFTER_RESET = True

    @property
    def action_dim(self) -> int:
        return self.ACTION_DIM

    def __init__(
        self,
        cfg: Any,
        *,
        env_factory: Callable[..., Any] | None = None,
        tracks_dir: Path | None = None,
        skip_runtime_import: bool = False,
    ) -> None:
        os.environ.setdefault("MUJOCO_GL", "egl")
        os.environ.setdefault("PYOPENGL_PLATFORM", "egl")

        self.cfg = cfg
        self._env_factory = env_factory
        self._vlabench_root: Path | None = None
        self._physics_error_cls: type[BaseException] = RuntimeError
        self._orig_task_config: dict[str, Any] | None = None
        self._orig_robot_config: dict[str, Any] | None = None
        self._envs_module: Any = None

        if not skip_runtime_import and env_factory is None:
            self._bootstrap_vlabench_runtime()

        if tracks_dir is not None:
            self._tracks_dir: Path | None = Path(tracks_dir).resolve()
        elif getattr(cfg, "tracks_dir", None):
            self._tracks_dir = Path(cfg.tracks_dir).resolve()
        elif self._vlabench_root is not None:
            self._tracks_dir = self._vlabench_root / "configs" / "evaluation" / "tracks"
        else:
            self._tracks_dir = None

        self._suites: dict[str, _SuiteSpec] = {}
        allowed = getattr(cfg, "allowed_suites", None)
        for name in allowed() if callable(allowed) else [cfg.suite]:
            self._load_suite(name)

        self._env: Any = None
        self._robot_base_xyz: np.ndarray = DEFAULT_ROBOT_BASE_XYZ.copy()
        self._last_obs: dict[str, Any] | None = None
        self._last_ee_robot_pos: np.ndarray | None = None
        self._last_ee_euler: np.ndarray | None = None
        self._current_instruction: str = ""
        self._current_task_name: str = ""

    def _bootstrap_vlabench_runtime(self) -> None:
        """Import VLABench safely, apply external assets overlay, and snapshot global dicts."""
        import VLABench  # noqa: F401  (sets VLABENCH_ROOT on Linux)

        from config import resolve_assets_dir

        pkg_root = Path(VLABench.__file__).resolve().parent
        resolved_assets = resolve_assets_dir(self.cfg.assets_dir)
        if resolved_assets:
            self.cfg.assets_dir = resolved_assets
        assets_dir = Path(resolved_assets) if resolved_assets else None
        overlay_dir = Path(self.cfg.overlay_dir) if self.cfg.overlay_dir else None
        resolved_root = prepare_vlabench_root(pkg_root, assets_dir, overlay_dir)
        os.environ["VLABENCH_ROOT"] = str(resolved_root)
        self._vlabench_root = resolved_root

        import VLABench.envs as vlabench_envs
        import VLABench.robots  # noqa: F401
        import VLABench.tasks  # noqa: F401
        from dm_control.rl.control import PhysicsError

        self._envs_module = vlabench_envs
        self._env_factory = vlabench_envs.load_env
        self._physics_error_cls = PhysicsError
        # Upstream `load_env` mutates TASK_CONFIG["default"] and ROBOT_CONFIG[robot]
        # in place; snapshot clean originals so multi-task runs stay isolated.
        self._orig_task_config = copy.deepcopy(getattr(vlabench_envs, "TASK_CONFIG", None))
        self._orig_robot_config = copy.deepcopy(getattr(vlabench_envs, "ROBOT_CONFIG", None))

    # ---- suite catalog ----

    def _load_suite(self, name: str) -> _SuiteSpec:
        if name in self._suites:
            return self._suites[name]

        from config import ALL_KNOWN_SUITES, SEED_SUITES, TRACK_SUITES

        if name == "custom":
            tasks = list(getattr(self.cfg, "custom_tasks", []) or [])
            if not tasks:
                raise ValueError("suite='custom' requires non-empty custom_tasks")
            spec = _SuiteSpec(name, tasks, None, int(self.cfg.episodes_per_task))
        elif name in SEED_SUITES:
            spec = _SuiteSpec(
                name,
                list(SEED_SUITES[name]),
                None,
                int(self.cfg.episodes_per_task),
            )
        elif name in TRACK_SUITES:
            if self._tracks_dir is None:
                raise FileNotFoundError(
                    f"Track suite {name!r} requires tracks_dir or installed VLABench configs"
                )
            track_path = self._tracks_dir / f"{name}.json"
            if not track_path.is_file():
                raise FileNotFoundError(
                    f"VLABench track config not found: {track_path}"
                )
            raw = json.loads(track_path.read_text(encoding="utf-8"))
            if not isinstance(raw, dict) or not raw:
                raise ValueError(f"Invalid VLABench track JSON: {track_path}")
            tasks = list(raw.keys())
            spec = _SuiteSpec(name, tasks, raw, int(self.cfg.episodes_per_task))
        else:
            raise ValueError(
                f"Unknown VLABench suite {name!r}; expected one of {(*ALL_KNOWN_SUITES, 'custom')}"
            )

        self._suites[name] = spec
        return spec

    @property
    def suite_spec(self) -> _SuiteSpec:
        return self._load_suite(self.cfg.suite)

    def suite_view(self, name: str) -> "_SuiteView":
        """Read-only view for `describe` and plan validation without starting MuJoCo."""
        return _SuiteView(self, name)

    # ---- metadata & hooks ----

    @property
    def tasks(self) -> list[str]:
        return list(self.suite_spec.tasks)

    @property
    def num_tasks(self) -> int:
        return self.suite_spec.num_tasks

    def num_init_states(self, task_id: int) -> int:
        return self.suite_spec.num_init_states(task_id)

    def task_language(self, task_id: int) -> str:
        return self.suite_spec.instruction_hint(task_id)

    def episode_instruction(
        self, task_id: int, init_state_id: int, run_index: int
    ) -> str:
        return self.suite_spec.instruction_hint(task_id, init_state_id)

    def current_instruction(self) -> str:
        return self._current_instruction

    def state_joint_names(self) -> list[str]:
        from config import STATE_JOINTS

        return list(STATE_JOINTS)

    def camera_ids(self) -> list[str]:
        return sorted(self.cfg.camera_map.keys())

    def reproducibility(self) -> dict[str, Any]:
        return {
            "robot": self.cfg.robot,
            "control_mode": self.cfg.control_mode,
            "gripper_mode": self.cfg.gripper_mode,
            "camera": [self.cfg.camera_height, self.cfg.camera_width],
            "camera_map": dict(self.cfg.camera_map),
            "max_substeps": self.cfg.max_substeps,
            "reset_wait_step": self.cfg.reset_wait_step,
            "suite_type": "track" if self.suite_spec.is_track else "seed",
        }

    # ---- env lifecycle ----

    def _restore_upstream_globals(self) -> None:
        if self._envs_module is None:
            return
        if self._orig_task_config is not None:
            self._envs_module.TASK_CONFIG = copy.deepcopy(self._orig_task_config)
        if self._orig_robot_config is not None:
            self._envs_module.ROBOT_CONFIG = copy.deepcopy(self._orig_robot_config)

    def _resolve_eval_unseen(self) -> bool:
        if self.cfg.eval_unseen is not None:
            return bool(self.cfg.eval_unseen)
        return self.cfg.suite == "track_2_cross_category"

    def _read_robot_base(self, env: Any) -> np.ndarray:
        getter = getattr(env, "get_robot_frame_position", None)
        if callable(getter):
            try:
                return np.asarray(getter(), dtype=np.float64).reshape(3)
            except Exception:
                pass
        return DEFAULT_ROBOT_BASE_XYZ.copy()

    def _read_env_instruction(self, env: Any, fallback: str) -> str:
        task_obj = getattr(env, "task", None)
        getter = getattr(task_obj, "get_instruction", None)
        if callable(getter):
            try:
                text = getter()
                if isinstance(text, list) and text:
                    text = text[0]
                if isinstance(text, str) and text.strip():
                    return text.strip()
            except Exception:
                pass
        return fallback

    def _fetch_obs(self, env: Any) -> dict[str, Any]:
        try:
            return env.get_observation(require_pcd=False)
        except TypeError:
            return env.get_observation()

    def reset_episode(
        self, task_id: int, init_state_id: int, run_index: int, episode_seed: int
    ) -> dict[str, Any]:
        if self._env_factory is None:
            raise RuntimeError("VLABench runtime is not initialized")

        spec = self.suite_spec
        task_name = spec.task_name(task_id)
        episode_config = spec.episode_config_for(task_id, init_state_id)
        eval_unseen = self._resolve_eval_unseen()

        self.close()
        last_exc: BaseException | None = None
        max_attempts = int(self.cfg.max_reset_attempts)

        for attempt in range(max_attempts):
            attempt_seed = int(episode_seed) + attempt * 7919
            if episode_config is None:
                np.random.seed(attempt_seed & 0x7FFF_FFFF)
                random.seed(attempt_seed)
            self._restore_upstream_globals()
            env = None
            try:
                load_kwargs: dict[str, Any] = {
                    "task": task_name,
                    "robot": self.cfg.robot,
                    "reset_wait_step": int(self.cfg.reset_wait_step),
                    "episode_config": copy.deepcopy(episode_config),
                    "random_init": episode_config is None,
                    "eval": eval_unseen,
                    "run_mode": "eval",
                }
                env = self._env_factory(**load_kwargs)
                if hasattr(env, "render_options") and isinstance(env.render_options, dict):
                    env.render_options["height"] = int(self.cfg.camera_height)
                    env.render_options["width"] = int(self.cfg.camera_width)
                self._env = env
                break
            except self._physics_error_cls as exc:
                last_exc = exc
                if env is not None:
                    with contextlib.suppress(Exception):
                        env.close()
                self._env = None
                if episode_config is not None:
                    # Deterministic episode config: still allow a small retry in case
                    # MuJoCo warmup had transient numerical jitter, then fail cleanly.
                    continue

        if self._env is None:
            raise RuntimeError(
                f"VLABench task {task_name!r} failed to initialize after "
                f"{max_attempts} attempts due to physics divergence: {last_exc}"
            ) from last_exc

        self._robot_base_xyz = self._read_robot_base(self._env)
        self._current_task_name = task_name
        fallback_instr = spec.instruction_hint(task_id, init_state_id)
        self._current_instruction = self._read_env_instruction(self._env, fallback_instr)

        obs = self._fetch_obs(self._env)
        self._last_obs = obs
        # Seed cached robot-frame EEF state for eef_delta mode.
        self._update_cached_ee(obs)
        return obs

    # ---- action adaptation (7D EEF -> 9D Franka ctrl via IK) ----

    def _gripper_to_finger_qpos(self, gripper_val: float) -> float:
        if self.cfg.gripper_mode == "threshold":
            return (
                FRANKA_FINGER_OPEN
                if gripper_val >= float(self.cfg.gripper_open_threshold)
                else 0.0
            )
        return float(np.clip(gripper_val, 0.0, 1.0)) * FRANKA_FINGER_OPEN

    def _solve_ik_qpos(
        self, env: Any, target_pos_world: np.ndarray, target_quat_wxyz: np.ndarray
    ) -> np.ndarray:
        robot = getattr(env, "robot", None) or getattr(getattr(env, "task", None), "robot", None)
        physics = env.physics
        if robot is not None and callable(getattr(robot, "get_qpos_from_ee_pos", None)):
            _ok, qpos = robot.get_qpos_from_ee_pos(
                physics=physics,
                pos=target_pos_world,
                quat=target_quat_wxyz,
                inplace=False,
                max_steps=int(self.cfg.ik_max_steps),
            )
            return np.asarray(qpos, dtype=np.float64).reshape(-1)

        from dm_control.utils.inverse_kinematics import qpos_from_site_pose

        site_name = robot.end_effector_site.full_identifier
        ik_result = qpos_from_site_pose(
            physics,
            site_name=site_name,
            target_pos=target_pos_world,
            target_quat=target_quat_wxyz,
            inplace=False,
            max_steps=int(self.cfg.ik_max_steps),
        )
        n_dof = int(getattr(robot, "n_dof", 7))
        return np.asarray(ik_result.qpos[:n_dof], dtype=np.float64)

    def _build_ctrl(self, env: Any, action: np.ndarray) -> tuple[np.ndarray, int]:
        pos_cmd = np.asarray(action[:3], dtype=np.float64)
        euler_cmd = np.asarray(action[3:6], dtype=np.float64)
        gripper_cmd = float(action[6])

        if self.cfg.control_mode == "eef_delta":
            if self._last_ee_robot_pos is None or self._last_ee_euler is None:
                raise RuntimeError("eef_delta requires an initial observation from reset_episode")
            pos_robot = self._last_ee_robot_pos + pos_cmd
            euler_xyz = self._last_ee_euler + euler_cmd
        else:
            pos_robot = pos_cmd
            euler_xyz = euler_cmd

        pos_world = pos_robot + self._robot_base_xyz
        quat_wxyz = euler_to_quaternion_wxyz(
            float(euler_xyz[0]), float(euler_xyz[1]), float(euler_xyz[2])
        )
        arm_qpos = self._solve_ik_qpos(env, pos_world, quat_wxyz)
        n_dof = int(arm_qpos.size)
        finger_qpos = self._gripper_to_finger_qpos(gripper_cmd)

        ctrl_dim = int(env.physics.data.ctrl.shape[0])
        if ctrl_dim < n_dof:
            raise RuntimeError(f"ctrl_dim {ctrl_dim} < arm n_dof {n_dof}")
        ctrl = np.zeros(ctrl_dim, dtype=np.float64)
        ctrl[:n_dof] = arm_qpos
        ctrl[n_dof:] = finger_qpos
        return ctrl, n_dof

    def _check_success(self, env: Any, timestep: Any) -> bool:
        task_obj = getattr(env, "task", None)
        checker = getattr(task_obj, "should_terminate_episode", None)
        if callable(checker):
            return bool(checker(env.physics))
        last_fn = getattr(timestep, "last", None)
        if callable(last_fn):
            return bool(last_fn())
        return False

    def _read_aux_scores(self, env: Any) -> dict[str, float]:
        scores: dict[str, float] = {}
        for key, fn_name, kwargs in (
            (
                "intention_score",
                "get_intention_score",
                {"threshold": float(self.cfg.intention_score_threshold)},
            ),
            ("progress_score", "get_task_progress", {}),
        ):
            fn = getattr(env, fn_name, None)
            if callable(fn):
                with contextlib.suppress(Exception):
                    val = fn(**kwargs)
                    if val is not None:
                        scores[key] = float(val)
        return scores

    def step(self, action: np.ndarray) -> StepOutcome:
        env = self._require_env()
        act = np.asarray(action, dtype=np.float64).reshape(-1)
        if act.size != self.ACTION_DIM or not np.all(np.isfinite(act)):
            raise ValueError(
                f"VLABench action must contain exactly {self.ACTION_DIM} finite values, "
                f"got size={act.size}"
            )

        ctrl, n_dof = self._build_ctrl(env, act)
        reward = 0.0
        success = False
        max_substeps = int(self.cfg.max_substeps)
        tol = float(self.cfg.qpos_tolerance)

        try:
            for _ in range(max_substeps):
                timestep = env.step(ctrl)
                if getattr(timestep, "reward", None) is not None:
                    reward = float(timestep.reward)
                if self._check_success(env, timestep):
                    success = True
                    break
                if max_substeps > 1:
                    robot = getattr(env, "robot", None) or getattr(env.task, "robot", None)
                    if robot is not None and callable(getattr(robot, "get_qpos", None)):
                        cur_qpos = np.asarray(robot.get_qpos(env.physics), dtype=np.float64).reshape(-1)
                        if cur_qpos.size >= n_dof and float(np.max(np.abs(cur_qpos[:n_dof] - ctrl[:n_dof]))) < tol:
                            break
        except self._physics_error_cls as exc:
            # Mirror huggingface/lerobot vlabench.py: treat MuJoCo divergence as a
            # graceful failed termination so subsequent episodes keep running.
            fallback_obs = self._last_obs or {}
            scores = self._read_aux_scores(env)
            self.close()
            return StepOutcome(
                obs=fallback_obs,
                reward=0.0,
                done=True,
                success=False,
                metrics={
                    "task": self._current_task_name,
                    "success": False,
                    "physics_error": True,
                    "physics_error_detail": str(exc),
                    **scores,
                },
            )

        obs = self._fetch_obs(env)
        self._last_obs = obs
        self._update_cached_ee(obs)

        metrics: dict[str, Any] = {
            "task": self._current_task_name,
            "success": success,
        }
        if success:
            metrics.update(self._read_aux_scores(env))

        return StepOutcome(
            obs=obs,
            reward=reward,
            done=success,
            success=success,
            metrics=metrics,
        )

    def close(self) -> None:
        if self._env is not None:
            with contextlib.suppress(Exception):
                self._env.close()
        self._env = None

    def _require_env(self) -> Any:
        if self._env is None:
            raise RuntimeError("VLABench env is not initialized; call reset_episode() first")
        return self._env

    # ---- observation conversion ----

    def _update_cached_ee(self, obs: dict[str, Any]) -> None:
        state = self.to_state(obs)
        self._last_ee_robot_pos = state[:3].copy()
        self._last_ee_euler = state[3:6].copy()

    def to_state(self, obs: dict[str, Any]) -> np.ndarray:
        """7D proprio: `[pos_robot(3), euler_xyz(3), gripper(1)]`.

        Matches `VLABench/scripts/convert_to_lerobot.py`, `openpi.py`, and
        `huggingface/lerobot` `vlabench.py`. Raw `obs['ee_state']` is 8D
        `[pos_world(3), quat_wxyz(4), gripper_open(1)]`.
        """
        raw = np.asarray(obs.get("ee_state", np.zeros(8)), dtype=np.float64).ravel()
        pos_world = raw[:3] if raw.size >= 3 else np.zeros(3, dtype=np.float64)
        quat_wxyz = (
            raw[3:7]
            if raw.size >= 7
            else np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float64)
        )
        gripper = float(raw[7]) if raw.size >= 8 else 0.0

        pos_robot = pos_world - self._robot_base_xyz
        euler_xyz = quaternion_wxyz_to_euler(quat_wxyz)
        return np.concatenate([pos_robot, euler_xyz, [gripper]]).astype(np.float64)

    def to_images(self, obs: dict[str, Any]) -> dict[str, np.ndarray]:
        """Extract configured Dora image channels from VLABench's multi-view `obs['rgb']`."""
        h = int(self.cfg.camera_height)
        w = int(self.cfg.camera_width)
        rgb = obs.get("rgb")
        if rgb is None:
            raise KeyError("VLABench observation missing 'rgb' array")

        arr = np.asarray(rgb)
        if arr.ndim == 4:
            frames = [arr[i] for i in range(arr.shape[0])]
        elif arr.ndim == 3:
            frames = [arr]
        else:
            raise ValueError(f"Unexpected VLABench obs['rgb'] shape: {arr.shape}")

        out: dict[str, np.ndarray] = {}
        for channel, cam_idx in self.cfg.camera_map.items():
            if cam_idx >= len(frames):
                raise IndexError(
                    f"camera_map[{channel!r}] requested camera index {cam_idx}, "
                    f"but VLABench returned only {len(frames)} camera(s)"
                )
            out[channel] = _coerce_rgb_hwc(frames[cam_idx], h, w)
        return out

    # ---- metrics aggregation ----

    def aggregate(
        self, episode_metrics: list[dict[str, Any]]
    ) -> tuple[dict[str, Any], dict[str, Any]]:
        total = max(len(episode_metrics), 1)
        successes = sum(1 for m in episode_metrics if m.get("success"))
        per_task_counts: dict[str, list[bool]] = {}
        intentions: list[float] = []
        progresses: list[float] = []
        physics_errors = 0

        for m in episode_metrics:
            task = str(m.get("task") or "")
            if task:
                per_task_counts.setdefault(task, []).append(bool(m.get("success")))
            if "intention_score" in m:
                intentions.append(float(m["intention_score"]))
            if "progress_score" in m:
                progresses.append(float(m["progress_score"]))
            if m.get("physics_error"):
                physics_errors += 1

        extra: dict[str, Any] = {
            "per_task": {
                t: {
                    "successes": sum(vals),
                    "total": len(vals),
                    "success_rate": sum(vals) / len(vals),
                }
                for t, vals in per_task_counts.items()
            },
            "physics_errors": physics_errors,
        }
        if intentions:
            extra["mean_intention_score"] = sum(intentions) / len(intentions)
        if progresses:
            extra["mean_progress_score"] = sum(progresses) / len(progresses)

        return (
            {"name": "success_rate", "value": successes / total, "max": 1.0},
            extra,
        )


class _SuiteView:
    """Read-only per-suite catalog view for `describe` and plan validation."""

    def __init__(self, adapter: VLABenchAdapter, suite: str) -> None:
        self._spec = adapter._load_suite(suite)
        self._adapter = adapter
        self.suite_name = suite

    @property
    def tasks(self) -> list[str]:
        return list(self._spec.tasks)

    @property
    def num_tasks(self) -> int:
        return self._spec.num_tasks

    def num_init_states(self, task_id: int) -> int:
        return self._spec.num_init_states(task_id)

    def task_language(self, task_id: int) -> str:
        return self._spec.instruction_hint(task_id)

    def __getattr__(self, name: str) -> Any:
        return getattr(self._adapter, name)
