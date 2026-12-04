# VLABench Benchmark Node (Forge 1.x)

[English](README.md) | [简体中文](README_zh.md)

A standalone PhyAgentOS (PAOS) Forge 1.x Dora Node wrapping
[OpenMOSS/VLABench](https://github.com/OpenMOSS/VLABench) (MuJoCo / `dm_control`,
Franka Panda) in a single process, supporting both LeRobot seed-driven suites
(`primitive`, `composite`) and official VLABench deterministic evaluation tracks
(`track_1_in_distribution` through `track_6_unseen_texture`).

```text
vlabench_benchmark (this repository)              Policy Node (e.g. lerobot_infer)
  own VLABench dm_control env in-process
  proprio_state (7D) / image/camera1..3 / wrist -> observation cache + inference
  action <---------------------------------------- 7D JointCommand (EEF + gripper)
  policy_command --------------------------------> start / reset_scene / set_instruction / stop
  score via env.get_intention_score() & env.get_task_progress()
  benchmark_status / benchmark_result + Forge tool_in / tool_out
```

---

## Node, Endpoint and Tool API

| Item | Current implementation |
| --- | --- |
| Production Nodes | 1: `vlabench_benchmark`; source [`main.py`](main.py), packaged entrypoint `vlabench_benchmark/vlabench_benchmark` |
| Tool support | Direct Endpoint provider when `serve: true`; `serve: false` (autorun) registers no Endpoint |
| Endpoints | 1 in serve mode: `benchmark.controller` |
| Operations | 2: `describe` (Query, optional `suite`), `run` (Session, stoppable at episode boundary, max concurrency 1) |
| Direct HTTP Tool API | 0; Dora `tool_in` / `tool_out` connect to `gateway` |
| Gateway Tools | Configured in Skill / Gateway `tools.specs` (e.g. `vlabench.benchmark.describe`, `vlabench.benchmark.run`) |

| Tool ID (Skill example) | Endpoint / Operation | Provider |
| --- | --- | --- |
| `vlabench.benchmark.describe` | `benchmark.controller / describe` (Query) | `vlabench_benchmark` (`serve: true`) |
| `vlabench.benchmark.run` | `benchmark.controller / run` (Session) | `vlabench_benchmark` (`serve: true`) |

Implementation: [`main.py`](main.py), [`config.py`](config.py),
[`adapters/vlabench_adapter.py`](adapters/vlabench_adapter.py),
[`bench_tool/descriptor.py`](bench_tool/descriptor.py),
[`bench_tool/endpoints.py`](bench_tool/endpoints.py),
[`bench_tool/node.py`](bench_tool/node.py).

Compatibility: Forge 1.x dependency line (`dora-rs==0.4.1`, `forge-msgs==1.2.0`,
`forge-tool[dora]==1.0.0`, Python 3.12). See [`pyproject.toml`](pyproject.toml)
and [`nodes/vlabench_benchmark/pyproject.toml`](nodes/vlabench_benchmark/pyproject.toml).

> **PAOS Platform Release**: Published as Node `vlabench_benchmark 0.1.0` (`node_type: other`,
> `repository: other-benchmark-vlabench`, Forge 1.x) and Skill `vlabench 0.1.0` (`smolvla`, `pi05`)
> on PAOS Resource Platform.

---

## Supported Suites & Task Coverage

| Suite | Kind | Tasks | Init States / Episodes per Task | Default `max_steps` |
| --- | --- | ---: | --- | ---: |
| `primitive` | Seed-driven (`random_init=True`, matches `huggingface/lerobot`) | 21 | `episodes_per_task` (default 10) | 500 |
| `composite` | Seed-driven (`random_init=True`, matches `huggingface/lerobot`) | 22 | `episodes_per_task` (default 10) | 500 |
| `track_1_in_distribution` | Official VLABench track JSON (`episode_config`) | 10 | 50 per task | 200 |
| `track_2_cross_category` | Official VLABench track JSON (`episode_config`) | 10 | 10–50 per task (task-specific) | 200 |
| `track_3_common_sense` | Official VLABench track JSON (`episode_config`) | 10 | 50 per task | 200 |
| `track_4_semantic_instruction` | Official VLABench track JSON (`episode_config`) | 10 | 50 per task | 200 |
| `track_6_unseen_texture` | Official VLABench track JSON (`episode_config`) | 10 | 50 per task | 200 |
| `custom` | Seed-driven subset via `custom_tasks: [...]` | custom | `episodes_per_task` | 500 |

---

## State, Action, and Camera Contract

### Proprioception (`proprio_state`, 7D `JointState`)

| Index | Joint Name (`STATE_JOINTS`) | Semantics |
| ---: | --- | --- |
| 0..2 | `eef_pos_x`, `eef_pos_y`, `eef_pos_z` | End-effector XYZ in **robot-base frame** (m): `ee_pos_world - robot_base_xyz` |
| 3..5 | `eef_euler_x`, `eef_euler_y`, `eef_euler_z` | Extrinsic `'xyz'` Euler orientation (rad) from `ee_state[3:7]` (`wxyz`) |
| 6 | `gripper` | Raw `ee_state[7]` scalar (preserved verbatim to match LeRobot / VLABench training data) |

### Action (`action`, 7D `JointCommand`, `ACTION_DIM = 7`)

- `control_mode: eef_abs` (default): `[x, y, z (robot frame), rx, ry, rz (extrinsic 'xyz' rad), gripper]`.
- `control_mode: eef_delta`: delta added to current robot-frame EEF pose + absolute gripper.
- `gripper_mode`:
  - `continuous` (default, matches `huggingface/lerobot` & `lerobot/smolvla_vlabench`): `clip(g, 0, 1) * 0.04` for both Franka fingers.
  - `threshold` (matches OpenPI / `VLABench/pi05-primitive-10task`): `0.04 if g >= gripper_open_threshold else 0.0`.
- Inverse kinematics: `env.robot.get_qpos_from_ee_pos(physics, pos=pos_world, quat=quat_wxyz, inplace=False, max_steps=ik_max_steps)` produces 9D Franka `ctrl` (`7 arm qpos + 2 finger qpos`).

### Cameras (`camera_map`)

VLABench `dm_env` renders 4 views in fixed order (`obs["rgb"][0..3]`):

| Index | View Name | Default Dora Channel | `lerobot/smolvla_vlabench` Key | OpenPI / LeRobot `pi05` Key |
| ---: | --- | --- | --- | --- |
| 0 | `right` | `image/camera1` | `observation.images.camera2` (`image/right`) | `observation.images.second_image` (`left_wrist_0_rgb`) |
| 1 | `left` | `image/camera2` | (unused) | (unused) |
| 2 | `front` | `image/camera3` | `observation.images.camera1` (`image/front`) | `observation.images.image` (`base_0_rgb`) |
| 3 | `wrist` | `image/wrist` | `observation.images.camera3` (`image/wrist`) | `observation.images.wrist_image` (`right_wrist_0_rgb`) |

Change `camera_map` in `benchmark.yaml` to bind any subset or channel naming without code changes.

---

## External Assets & Overlay Mechanism

VLABench requires ~12.02 GB of external MuJoCo meshes and scenes (`obj/` and `scenes/`), hosted at
[`lerobot/vlabench-assets`](https://huggingface.co/datasets/lerobot/vlabench-assets)
(pinned commit `08d7a4479a55c8fbb89ac0fd6fcf06e53d65b4a4`). These assets are **never**
bundled inside the Node artifact.

Asset directory resolution priority (`config.py:resolve_assets_dir`):
1. `assets_dir` in `benchmark.yaml`
2. `VLABENCH_ASSETS_DIR` environment variable
3. `~/.PhyAgentOS/benchmarks.yaml` -> `vlabench.assets_dir`
4. Default `~/.PhyAgentOS/cache/vlabench/assets` (if present)

Because upstream `VLABench/__init__.py` unconditionally overwrites `os.environ["VLABENCH_ROOT"]`
to the installed `site-packages/VLABench` directory, [`adapters/vlabench_adapter.py`](adapters/vlabench_adapter.py)
builds a lightweight symlink overlay (`configs/`, `assets/base`, `assets/robots` from the installed
package + `assets/obj`, `assets/scenes` from `assets_dir`) and points `VLABENCH_ROOT` to it after
`import VLABench` and before importing `VLABench.envs` / `VLABench.tasks` / `VLABench.robots`.

---

## Linux x86_64 Build, Packaging & Smoke Verification

Run the following on a Linux x86_64 machine with `uv` and NVIDIA EGL (or OSMesa):

```bash
# 1) Unit & contract tests with full Forge 1.x deps
uv sync --all-groups
uv run pytest -q

# 2) Lock and build the self-contained PAOS directory_tar_gz Node bundle
uv lock --project nodes/vlabench_benchmark
python3 scripts/build_node_bundle.py \
  --version 0.1.0 \
  --bundle-env \
  --output-dir dist

# 3) Verify the extracted Node runtime on Linux x86_64
mkdir -p /tmp/check_vlabench
tar -xzf dist/vlabench_benchmark-0.1.0-linux-x86_64.tar.gz -C /tmp/check_vlabench
/tmp/check_vlabench/vlabench_benchmark/vlabench_benchmark --check-env

# 4) Prepare external VLABench assets & SmolVLA checkpoint (for Skill e2e smoke)
HF_ENDPOINT=https://hf-mirror.com \
  python3 skill-template/scripts/prepare.py --profile smolvla

# 5) After filling the built Node SHA256 into skill-template/skill.yaml, package the flat Skill bundle
python3 scripts/package_skill.py --output-dir dist
```

---

## Current Verification Status

Verified on Linux x86_64 (Ubuntu, Python 3.12, NVIDIA RTX PRO 6000 Blackwell EGL + NVIDIA H200 CUDA):

- **Unit & contract test suite**: `uv run pytest -q` — **114 passed** (covering `tests/`, `_core/tests/`, and `bench_tool/tests/` against real `dora-rs==0.4.1`, `forge-msgs==1.2.0`, `forge-tool==1.0.0`).
- **Self-contained Node artifact (`directory_tar_gz`)**:
  - `vlabench_benchmark-0.1.0-linux-x86_64.tar.gz` — 870,358,069 bytes (~830 MiB), 27,139 members (`<= 50,000`), `artifact_facts.py` `node_archive_valid: true, errors: []`.
  - Relocated extraction `--check-env --require-assets`: `ok: true, errors: []` across all 26 runtime modules (including `VLABench.tasks`, `VLABench.tasks.components.specific_entities`, `rrt_algorithms.rrt.rrt`).
- **Flat Skill bundle (`vlabench-0.1.0.tar.gz`)**: 12 files, `archive-manifest.json` verified, `forge validate` returned `ok: true, issues: []`.
- **Full 3-Node Forge 1.x end-to-end smoke** (`gateway 1.1.0` + packaged `vlabench_benchmark 0.1.0` on GPU 6 EGL + `lerobot_infer 1.3.4` with `lerobot/smolvla_vlabench` on GPU 3 CUDA):
  - `GET /tools` ready with all 3 tools; `describe` verified on both `primitive` (21 tasks, `action_dim=7`) and `track_1_in_distribution` (10 tasks, 50 init states).
  - Same resident session executed `primitive / select_fruit` (500 steps, `mean_policy_latency_ms = 58.4 ms`, `status = succeeded`, `success_rate = 0.0`, 9.0 MB `1920x480` 4-view MP4 with verified motion) and `track_1_in_distribution / select_painting` (200 steps, `mean_policy_latency_ms = 47.1 ms`, `status = succeeded`, `success_rate = 0.0`, 5.0 MB `1920x480` 4-view MP4 with verified motion), followed by clean `policy` stop.
- **Note on mixed-GPU hosts**: On servers mixing compute-only GPUs (e.g. H200 NVL) with graphics-capable GPUs (e.g. RTX PRO 6000), set `MUJOCO_EGL_DEVICE_ID` to a graphics-capable GPU to avoid black EGL frames.
- **Not yet performed**: GitHub repository push, PAOS Resource Platform Node/Skill registration, and full multi-task accuracy evaluation (`success_rate` benchmark scoring across all tasks/seeds).
