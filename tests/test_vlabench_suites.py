"""Multi-suite, config validation, and INSTRUCTION_AFTER_RESET tests for VLABench."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from adapters.vlabench_adapter import VLABenchAdapter
from config import COMPOSITE_TASKS, PRIMITIVE_TASKS, VLABenchConfig, load_config
from tests.test_contracts import FakeVLABenchEnv


def _write_fake_tracks(tracks_dir: Path) -> None:
    tracks_dir.mkdir(parents=True, exist_ok=True)
    t1 = {
        "select_fruit": [
            {"task": {"instructions": [f"Put fruit {i} on the plate"]}} for i in range(3)
        ],
        "select_book": [
            {"task": {"instructions": [f"Pick book {i}"]}} for i in range(2)
        ],
    }
    t2 = {
        "select_fruit": [
            {"task": {"instructions": [f"Cross-category fruit {i}"]}} for i in range(2)
        ],
        "insert_flower": [
            {"task": {"instructions": [f"Insert flower {i}"]}} for i in range(1)
        ],
    }
    (tracks_dir / "track_1_in_distribution.json").write_text(
        json.dumps(t1), encoding="utf-8"
    )
    (tracks_dir / "track_2_cross_category.json").write_text(
        json.dumps(t2), encoding="utf-8"
    )


def test_suite_views_across_tracks_and_seed_suites(tmp_path: Path) -> None:
    tracks_dir = tmp_path / "tracks"
    _write_fake_tracks(tracks_dir)

    cfg = VLABenchConfig(
        suite="primitive",
        suites=["primitive", "composite", "track_1_in_distribution", "track_2_cross_category"],
        episodes_per_task=10,
    )
    seen_calls: list[dict[str, Any]] = []

    def factory(**kwargs: Any) -> FakeVLABenchEnv:
        seen_calls.append(kwargs)
        return FakeVLABenchEnv(kwargs["task"], instruction=f"Dynamic instr for {kwargs['task']}")

    adapter = VLABenchAdapter(
        cfg, env_factory=factory, tracks_dir=tracks_dir, skip_runtime_import=True
    )

    assert adapter.num_tasks == len(PRIMITIVE_TASKS) == 21
    assert adapter.num_init_states(0) == 10

    comp = adapter.suite_view("composite")
    assert comp.num_tasks == len(COMPOSITE_TASKS) == 22

    t1 = adapter.suite_view("track_1_in_distribution")
    assert t1.tasks == ["select_fruit", "select_book"]
    assert t1.num_init_states(0) == 3
    assert t1.num_init_states(1) == 2
    assert t1.task_language(0) == "Put fruit 0 on the plate"

    t2 = adapter.suite_view("track_2_cross_category")
    assert t2.num_init_states(0) == 2
    assert t2.num_init_states(1) == 1

    # Switch adapter.cfg to track_2 and verify eval=True and episode_config is passed.
    adapter.cfg = VLABenchConfig(suite="track_2_cross_category", episodes_per_task=10)
    adapter.reset_episode(task_id=1, init_state_id=0, run_index=0, episode_seed=0)
    assert seen_calls[-1]["task"] == "insert_flower"
    assert seen_calls[-1]["random_init"] is False
    assert seen_calls[-1]["eval"] is True
    assert seen_calls[-1]["episode_config"] == {
        "task": {"instructions": ["Insert flower 0"]}
    }
    assert adapter.current_instruction() == "Dynamic instr for insert_flower"


def test_load_config_validation(tmp_path: Path) -> None:
    cfg_file = tmp_path / "benchmark.yaml"
    cfg_file.write_text(
        """
suite: track_1_in_distribution
suites: [track_1_in_distribution, primitive]
control_mode: eef_abs
gripper_mode: threshold
camera_height: 224
camera_width: 224
camera_map:
  image/main: front
  image/wrist: wrist
policy_id: pi05_vlabench
serve: true
result_dir: out/results
""",
        encoding="utf-8",
    )
    cfg = load_config(cfg_file)
    assert cfg.suite == "track_1_in_distribution"
    assert cfg.suites == ["track_1_in_distribution", "primitive"]
    assert cfg.camera_map == {"image/main": 2, "image/wrist": 3}
    assert cfg.default_max_steps("track_1_in_distribution") == 300  # default max_steps
    assert cfg.default_max_steps("primitive") == 500  # BUILTIN_MAX_STEPS
    assert Path(cfg.result_dir).is_absolute()

    bad_cfg = tmp_path / "bad.yaml"
    bad_cfg.write_text("control_mode: joint_velocity\n", encoding="utf-8")
    with pytest.raises(ValueError, match="control_mode"):
        load_config(bad_cfg)


def test_runner_instruction_after_reset_hook(tmp_path: Path) -> None:
    """Verify `_core.runner.BenchmarkRunner` sends post-reset instruction when flagged."""
    from forge_msgs import JointCommand, PolicyCommand

    from _core.runner import BenchmarkRunner
    from _core.tests.conftest import FakeNode

    order: list[str] = []

    def factory(**kwargs: Any) -> FakeVLABenchEnv:
        order.append("reset_episode")
        return FakeVLABenchEnv(
            kwargs["task"], instruction=f"Live instruction for {kwargs['task']}", succeed_at=1
        )

    cfg = VLABenchConfig(
        suite="primitive",
        task_ids=[0],
        init_state_ids=[0],
        num_runs=1,
        max_steps=5,
        policy_id="smolvla_vlabench",
        result_dir=str(tmp_path / "res"),
    )
    adapter = VLABenchAdapter(cfg, env_factory=factory, skip_runtime_import=True)
    node = FakeNode()

    orig_send = node.send_output

    def traced_send(output_id: str, value: Any) -> None:
        if output_id == "policy_command":
            cmd = PolicyCommand.from_arrow(value)
            order.append(f"policy_command:{cmd.command}")
        orig_send(output_id, value)

    node.send_output = traced_send  # type: ignore[method-assign]

    runner = BenchmarkRunner(node, cfg, adapter, log=lambda _: None)
    runner.policy_command("start")
    runner.advance()

    # reset_episode must run before the episode's set_instruction / reset_scene commands
    # (ignoring the initial "start" command sent before advance()).
    assert order[:4] == [
        "policy_command:start",
        "reset_episode",
        "policy_command:set_instruction",
        "policy_command:reset_scene",
    ]
    cmds = [
        (PolicyCommand.from_arrow(arr).command, PolicyCommand.from_arrow(arr).inputs())
        for arr in node.outputs("policy_command")
    ]
    assert ("set_instruction", {"instruction": "Live instruction for select_fruit"}) in cmds

    # Action with wrong dim (8 != 7) aborts the run with action_dim_mismatch.
    bad_names = [f"a{i}" for i in range(8)]
    runner.on_action(JointCommand.from_np(np.zeros(8), bad_names, "position"))
    assert runner.finished is True
    assert runner.result.status == "failed"
    assert runner.result.error_code == "action_dim_mismatch"
    assert runner.result.episodes[0].task_description == "Live instruction for select_fruit"
