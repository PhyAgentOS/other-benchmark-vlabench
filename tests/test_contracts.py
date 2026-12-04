"""Contract tests for VLABenchAdapter: math, state, cameras, IK, gripper, PhysicsError, overlay."""

from __future__ import annotations

import json
import math
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest

from adapters.vlabench_adapter import (
    DEFAULT_ROBOT_BASE_XYZ,
    FRANKA_FINGER_OPEN,
    VLABenchAdapter,
    euler_to_quaternion_wxyz,
    prepare_vlabench_root,
    quaternion_wxyz_to_euler,
)
from config import STATE_JOINTS, VLABenchConfig, _normalize_camera_map


class FakePhysicsError(RuntimeError):
    """Test stand-in for dm_control.rl.control.PhysicsError."""


class FakeTimestep:
    def __init__(self, reward: float = 0.0, is_last: bool = False) -> None:
        self.reward = reward
        self._last = is_last

    def last(self) -> bool:
        return self._last


class FakeRobot:
    n_dof = 7

    def __init__(self) -> None:
        self.ik_calls: list[tuple[np.ndarray, np.ndarray, bool, int]] = []
        self.current_qpos = np.zeros(7, dtype=np.float64)

    def get_qpos_from_ee_pos(
        self,
        physics: Any,
        pos: np.ndarray,
        quat: np.ndarray | None = None,
        inplace: bool = False,
        max_steps: int = 100,
    ) -> tuple[bool, np.ndarray]:
        pos_arr = np.asarray(pos, dtype=np.float64).copy()
        quat_arr = np.asarray(quat, dtype=np.float64).copy()
        self.ik_calls.append((pos_arr, quat_arr, inplace, max_steps))
        # Deterministic synthetic 7-DOF qpos derived from target pos so tests can inspect it.
        qpos = np.array(
            [pos_arr[0], pos_arr[1], pos_arr[2], quat_arr[0], quat_arr[1], quat_arr[2], quat_arr[3]],
            dtype=np.float64,
        )
        return True, qpos

    def get_qpos(self, physics: Any) -> np.ndarray:
        return self.current_qpos.copy()


class FakeTask:
    def __init__(self, instruction: str, robot: FakeRobot, succeed_at: int = 2) -> None:
        self._instruction = instruction
        self.robot = robot
        self.succeed_at = succeed_at
        self.steps = 0

    def get_instruction(self) -> str:
        return self._instruction

    def should_terminate_episode(self, physics: Any) -> bool:
        return self.steps >= self.succeed_at


class FakeVLABenchEnv:
    def __init__(
        self,
        task_name: str,
        instruction: str = "Pick up the red apple",
        succeed_at: int = 2,
        fail_step_with_physics_error: bool = False,
        robot_base: np.ndarray | None = None,
        cam_res: tuple[int, int] = (480, 480),
    ) -> None:
        self.task_name = task_name
        self.robot = FakeRobot()
        self.task = FakeTask(instruction, self.robot, succeed_at=succeed_at)
        self.physics = SimpleNamespace(data=SimpleNamespace(ctrl=np.zeros(9, dtype=np.float64)))
        self.render_options = {"height": 480, "width": 480}
        self._robot_base = (
            DEFAULT_ROBOT_BASE_XYZ.copy() if robot_base is None else np.asarray(robot_base, dtype=np.float64)
        )
        self._cam_res = cam_res
        self._fail_step = fail_step_with_physics_error
        self.step_ctrls: list[np.ndarray] = []
        self.obs_calls: list[bool] = []
        self.closed = False
        # Distinct per-camera RGB marker values so camera routing is unambiguously testable.
        self._ee_pos_world = self._robot_base + np.array([0.2, 0.1, 0.3], dtype=np.float64)
        self._ee_quat_wxyz = euler_to_quaternion_wxyz(0.1, -0.2, 0.3)
        self._ee_gripper = 1.0

    def get_robot_frame_position(self) -> np.ndarray:
        return self._robot_base.copy()

    def get_observation(self, require_pcd: bool = True) -> dict[str, Any]:
        self.obs_calls.append(require_pcd)
        h, w = self._cam_res
        rgb = np.zeros((4, h, w, 3), dtype=np.uint8)
        for cam_i, val in enumerate((10, 60, 140, 220)):
            rgb[cam_i, :, :, :] = val
        ee_state = np.concatenate(
            [self._ee_pos_world, self._ee_quat_wxyz, [self._ee_gripper]]
        ).astype(np.float64)
        return {"rgb": rgb, "ee_state": ee_state}

    def step(self, ctrl: np.ndarray) -> FakeTimestep:
        if self._fail_step:
            raise FakePhysicsError("mjWARN_BADQACC")
        self.step_ctrls.append(np.asarray(ctrl, dtype=np.float64).copy())
        self.task.steps += 1
        self.robot.current_qpos = np.asarray(ctrl[:7], dtype=np.float64).copy()
        done = self.task.steps >= self.task.succeed_at
        return FakeTimestep(reward=1.0 if done else 0.0, is_last=done)

    def get_intention_score(self, threshold: float = 0.1) -> float:
        return 1.0 if self.task.steps >= self.task.succeed_at else 0.5

    def get_task_progress(self) -> float:
        return min(1.0, self.task.steps / max(self.task.succeed_at, 1))

    def close(self) -> None:
        self.closed = True


def _make_cfg(**overrides: Any) -> VLABenchConfig:
    cfg = VLABenchConfig(
        suite="primitive",
        camera_height=64,
        camera_width=64,
        max_steps=10,
        episodes_per_task=4,
    )
    for k, v in overrides.items():
        setattr(cfg, k, v)
    return cfg


def test_euler_quaternion_round_trip() -> None:
    rng = np.random.default_rng(42)
    for _ in range(50):
        # Avoid gimbal singularity (+/- pi/2 pitch) for unique round-trip.
        euler = np.array(
            [
                rng.uniform(-math.pi + 0.05, math.pi - 0.05),
                rng.uniform(-math.pi * 0.45, math.pi * 0.45),
                rng.uniform(-math.pi + 0.05, math.pi - 0.05),
            ]
        )
        quat = euler_to_quaternion_wxyz(*euler.tolist())
        assert abs(float(np.linalg.norm(quat)) - 1.0) < 1e-12
        recovered = quaternion_wxyz_to_euler(quat)
        np.testing.assert_allclose(recovered, euler, atol=1e-9)


def test_state_and_camera_mapping_lerobot_and_openpi() -> None:
    created: list[FakeVLABenchEnv] = []

    def factory(**kwargs: Any) -> FakeVLABenchEnv:
        env = FakeVLABenchEnv(kwargs["task"], cam_res=(32, 32))
        created.append(env)
        return env

    # 1) Default 4-camera layout (matching SmolVLA camera1..3 + wrist)
    cfg = _make_cfg(camera_height=16, camera_width=16)
    adapter = VLABenchAdapter(cfg, env_factory=factory, skip_runtime_import=True)
    obs = adapter.reset_episode(task_id=0, init_state_id=0, run_index=0, episode_seed=123)

    assert created[-1].obs_calls == [False], "must pass require_pcd=False for speed"
    assert created[-1].render_options == {"height": 16, "width": 16}

    state = adapter.to_state(obs)
    assert state.shape == (7,)
    assert adapter.state_joint_names() == STATE_JOINTS
    np.testing.assert_allclose(state[:3], [0.2, 0.1, 0.3], atol=1e-9)
    np.testing.assert_allclose(state[3:6], [0.1, -0.2, 0.3], atol=1e-9)
    assert state[6] == pytest.approx(1.0)

    imgs = adapter.to_images(obs)
    assert sorted(imgs) == ["image/camera1", "image/camera2", "image/camera3", "image/wrist"]
    assert imgs["image/camera1"].shape == (16, 16, 3) and imgs["image/camera1"].dtype == np.uint8
    assert int(imgs["image/camera1"][0, 0, 0]) == 10   # right -> rgb[0]
    assert int(imgs["image/camera2"][0, 0, 0]) == 60   # left  -> rgb[1]
    assert int(imgs["image/camera3"][0, 0, 0]) == 140  # front -> rgb[2]
    assert int(imgs["image/wrist"][0, 0, 0]) == 220    # wrist -> rgb[3]

    # 2) OpenPI 2-camera mapping (front + wrist)
    cfg_pi = _make_cfg(
        camera_height=24,
        camera_width=24,
        camera_map=_normalize_camera_map({"image/main": "front", "image/wrist": "wrist"}),
    )
    adapter_pi = VLABenchAdapter(cfg_pi, env_factory=factory, skip_runtime_import=True)
    obs_pi = adapter_pi.reset_episode(task_id=0, init_state_id=0, run_index=0, episode_seed=123)
    imgs_pi = adapter_pi.to_images(obs_pi)
    assert sorted(imgs_pi) == ["image/main", "image/wrist"]
    assert int(imgs_pi["image/main"][0, 0, 0]) == 140
    assert int(imgs_pi["image/wrist"][0, 0, 0]) == 220


def test_action_dim_strict_seven_and_ik_ctrl_abs_vs_delta() -> None:
    created: list[FakeVLABenchEnv] = []

    def factory(**kwargs: Any) -> FakeVLABenchEnv:
        env = FakeVLABenchEnv(kwargs["task"], succeed_at=3)
        created.append(env)
        return env

    # Absolute mode + continuous gripper
    cfg = _make_cfg(control_mode="eef_abs", gripper_mode="continuous")
    adapter = VLABenchAdapter(cfg, env_factory=factory, skip_runtime_import=True)
    assert adapter.action_dim == 7
    adapter.reset_episode(0, 0, 0, 10)

    with pytest.raises(ValueError, match="exactly 7"):
        adapter.step(np.zeros(8, dtype=np.float32))
    with pytest.raises(ValueError, match="exactly 7"):
        adapter.step(np.zeros(6, dtype=np.float32))
    with pytest.raises(ValueError, match="finite"):
        adapter.step(np.array([0.0, 0.0, 0.0, 0.0, 0.0, 0.0, np.nan]))

    act = np.array([0.25, 0.05, 0.35, 0.1, 0.2, -0.1, 0.5], dtype=np.float32)
    outcome = adapter.step(act)
    assert not outcome.done and not outcome.success
    env = created[-1]
    assert len(env.step_ctrls) == 1
    ctrl = env.step_ctrls[0]
    assert ctrl.shape == (9,)
    # IK target pos = robot_pos + DEFAULT_ROBOT_BASE_XYZ
    ik_pos, ik_quat, inplace, _ = env.robot.ik_calls[-1]
    assert inplace is False
    np.testing.assert_allclose(ik_pos, act[:3] + DEFAULT_ROBOT_BASE_XYZ, atol=1e-6)
    np.testing.assert_allclose(ik_quat, euler_to_quaternion_wxyz(0.1, 0.2, -0.1), atol=1e-6)
    # Continuous gripper: 0.5 * 0.04 = 0.02 on both finger joints
    np.testing.assert_allclose(ctrl[7:], [0.02, 0.02], atol=1e-6)

    # Delta mode + threshold gripper
    cfg_d = _make_cfg(
        control_mode="eef_delta", gripper_mode="threshold", gripper_open_threshold=0.1
    )
    adapter_d = VLABenchAdapter(cfg_d, env_factory=factory, skip_runtime_import=True)
    adapter_d.reset_episode(0, 0, 0, 10)
    delta = np.array([0.05, -0.05, 0.02, 0.0, 0.1, 0.0, 0.05], dtype=np.float32)
    adapter_d.step(delta)
    env_d = created[-1]
    ik_pos_d, ik_quat_d, _, _ = env_d.robot.ik_calls[-1]
    # Initial robot-frame pos was [0.2, 0.1, 0.3], euler was [0.1, -0.2, 0.3]
    np.testing.assert_allclose(
        ik_pos_d, np.array([0.25, 0.05, 0.32]) + DEFAULT_ROBOT_BASE_XYZ, atol=1e-6
    )
    np.testing.assert_allclose(
        ik_quat_d, euler_to_quaternion_wxyz(0.1, -0.1, 0.3), atol=1e-6
    )
    # 0.05 < 0.1 -> closed (0.0)
    np.testing.assert_allclose(env_d.step_ctrls[0][7:], [0.0, 0.0], atol=1e-9)

    # 0.2 >= 0.1 -> open (0.04)
    adapter_d.step(np.array([0, 0, 0, 0, 0, 0, 0.2], dtype=np.float32))
    np.testing.assert_allclose(
        env_d.step_ctrls[1][7:], [FRANKA_FINGER_OPEN, FRANKA_FINGER_OPEN], atol=1e-9
    )


def test_physics_error_retry_on_reset_and_graceful_termination_on_step() -> None:
    attempts = {"count": 0}

    def flaky_factory(**kwargs: Any) -> FakeVLABenchEnv:
        attempts["count"] += 1
        if attempts["count"] < 3:
            raise FakePhysicsError("mjWARN_BADQACC during warmup")
        return FakeVLABenchEnv(kwargs["task"], fail_step_with_physics_error=True)

    cfg = _make_cfg(max_reset_attempts=5)
    adapter = VLABenchAdapter(cfg, env_factory=flaky_factory, skip_runtime_import=True)
    adapter._physics_error_cls = FakePhysicsError

    adapter.reset_episode(0, 0, 0, 42)
    assert attempts["count"] == 3

    outcome = adapter.step(np.zeros(7, dtype=np.float32))
    assert outcome.done is True
    assert outcome.success is False
    assert outcome.metrics["physics_error"] is True
    assert adapter._env is None, "diverged env must be closed and cleared"


def test_prepare_vlabench_root_overlay_keeps_site_packages_clean(tmp_path: Path) -> None:
    pkg = tmp_path / "site_packages" / "VLABench"
    (pkg / "configs").mkdir(parents=True)
    (pkg / "configs" / "task_config.json").write_text("{}", encoding="utf-8")
    (pkg / "assets" / "base").mkdir(parents=True)
    (pkg / "assets" / "robots").mkdir(parents=True)

    # Missing external assets fails fast with actionable message.
    with pytest.raises(FileNotFoundError, match="VLABench assets missing"):
        prepare_vlabench_root(pkg, assets_dir=None)

    ext = tmp_path / "external_assets"
    (ext / "obj" / "meshes").mkdir(parents=True)
    (ext / "scenes").mkdir(parents=True)
    overlay = tmp_path / "overlay"

    root = prepare_vlabench_root(pkg, assets_dir=ext, overlay_dir=overlay)
    assert root == overlay.resolve()
    assert (root / "configs" / "task_config.json").is_file()
    assert (root / "assets" / "base").is_dir()
    assert (root / "assets" / "robots").is_dir()
    assert (root / "assets" / "obj" / "meshes").is_dir()
    assert (root / "assets" / "scenes").is_dir()
    # Package assets dir must remain untouched (no symlinks created inside site-packages).
    assert not (pkg / "assets" / "obj").exists()
    assert not (pkg / "assets" / "scenes").exists()


def test_aggregate_metrics() -> None:
    adapter = VLABenchAdapter(_make_cfg(), env_factory=lambda **kw: FakeVLABenchEnv(kw["task"]), skip_runtime_import=True)
    primary, extra = adapter.aggregate(
        [
            {"task": "select_fruit", "success": True, "intention_score": 1.0, "progress_score": 1.0},
            {"task": "select_fruit", "success": False, "intention_score": 0.5, "progress_score": 0.4, "physics_error": True},
            {"task": "select_toy", "success": True, "intention_score": 1.0, "progress_score": 1.0},
        ]
    )
    assert primary == {"name": "success_rate", "value": pytest.approx(2 / 3), "max": 1.0}
    assert extra["per_task"]["select_fruit"]["success_rate"] == pytest.approx(0.5)
    assert extra["per_task"]["select_toy"]["success_rate"] == pytest.approx(1.0)
    assert extra["physics_errors"] == 1
    assert extra["mean_intention_score"] == pytest.approx(2.5 / 3)
    assert extra["mean_progress_score"] == pytest.approx(2.4 / 3)
