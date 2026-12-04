---
name: vlabench
description: Run the VLABench benchmark (MuJoCo/dm_control, Franka Panda) through Forge Query/Session tools with LeRobot policies (SmolVLA, Pi0.5) and report benchmark-owned results.
metadata: {"PhyAgentOS":{"always":false,"requires":{"runtime":["vlabench"]}}}
---

# VLABench Benchmark

Run bounded VLABench evaluation batches in MuJoCo/dm_control and report
benchmark-owned results.

Available profiles (all share `vlabench_benchmark 0.1.0` + `lerobot_infer 1.3.4`):
- `smolvla` (default): Official HuggingFace `lerobot/smolvla_vlabench` (224x224, `front/right/wrist` -> `camera1/2/3`, `chunk_size=50`, `n_action_steps=50`).
- `pi05`: Official `VLABench/pi05-primitive-10task` converted from OpenPI Orbax to LeRobot 0.7 Pi0.5 (`480x480`, `front/right/wrist` -> `image/second_image/wrist_image`, relative actions excluding gripper, `QUANTILES`, `chunk_size=10`, `n_action_steps=5`).

Supported suites exposed by `vlabench_benchmark`:
- LeRobot seed-driven suites: `primitive` (21 tasks), `composite` (22 tasks)
- Official VLABench deterministic tracks: `track_1_in_distribution`,
  `track_2_cross_category`, `track_3_common_sense`,
  `track_4_semantic_instruction`, `track_6_unseen_texture`

## First-run resource preparation (DSH / Forge)

DSH Forge does not invoke `start.sh` automatically and enforces a 120 s gateway
readiness timeout. On a cold machine (first download of ~12 GB
`jirufengyu/VLABench_assets` meshes/scenes plus profile weights), run `start.sh`
once before `forge start`:

```bash
PAOS_SKILL_PROFILE=smolvla bash "${DSH_FORGE_HOME:-$HOME/.dsh/forge}/skills/vlabench/start.sh"
```

For `pi05`, point `VLABENCH_PI05_MODEL_DIR` to the converted LeRobot Pi0.5 directory
containing `model.safetensors`, `config.json`, `policy_preprocessor.json`,
`policy_postprocessor.json`, and local PaliGemma tokenizer files (see
`scripts/convert_vlabench_pi05.py`).

If VLABench assets (`obj/` and `scenes/`) are already present on disk, point
`VLABENCH_ASSETS_DIR` to that directory (or record `vlabench.assets_dir` in
`~/.PhyAgentOS/benchmarks.yaml`) to skip downloading assets.

Optional multi-GPU placement: set `CUDA_DEVICE_ORDER=PCI_BUS_ID` plus
`CUDA_VISIBLE_DEVICES` / `MUJOCO_EGL_DEVICE_ID` for MuJoCo EGL (on mixed
compute + workstation servers such as H200 + RTX PRO 6000, point
`MUJOCO_EGL_DEVICE_ID` to a graphics-capable GPU) and
`POLICY_CUDA_VISIBLE_DEVICES` (honored by `scripts/launch_policy.sh`) for
`lerobot_infer`.

## Tools

- `vlabench.benchmark.describe`: Query (`benchmark.controller/describe`). Accepts
  optional `{"suite": "<suite_name>"}` and returns the live task table,
  `suites` whitelist, `joint_names`, `action_dim` (`7`), `camera_ids`, defaults,
  and limits.
- `vlabench.policy`: Session (`policy.runner/serve`). Holds the resident
  `lerobot_infer` policy service (`smolvla` / `pi05`). Start before
  `vlabench.benchmark.run` and stop when evaluation completes.
- `vlabench.benchmark.run`: Session (`benchmark.controller/run`). Runs one
  bounded batch; stop takes effect at episode boundaries.

## Required order

1. Start `vlabench.policy` session and wait until its phase is `running`.
2. Query `vlabench.benchmark.describe` (optionally passing `suite`). Never guess
   task IDs, init-state IDs, or step limits.
3. Start `vlabench.benchmark.run` with explicit arguments (`suite`, `task_ids`,
   `init_state_ids`, `num_runs`, `seed`, `max_steps`).
4. Poll status until terminal (`completed` / `failed` / `stopped`), fetch the
   terminal result, and stop `vlabench.policy`.

## Scoring ownership

Scoring belongs solely to `vlabench_benchmark` (`env.task.should_terminate_episode`,
`env.get_intention_score()`, and `env.get_task_progress()`). Never infer, average
across runs, or fabricate `success_rate`.
