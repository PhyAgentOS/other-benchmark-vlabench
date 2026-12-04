# VLABench Benchmark Node（Forge 1.x）

[English](README.md) | [简体中文](README_zh.md)

面向 PhyAgentOS（PAOS）Forge 1.x 的独立 Dora Benchmark 节点，单进程封装
[OpenMOSS/VLABench](https://github.com/OpenMOSS/VLABench)（MuJoCo / `dm_control`、Franka Panda），
同时支持 LeRobot 随机种子评测集（`primitive`、`composite`）与 VLABench 官方确定性 Track 评测集
（`track_1_in_distribution` 至 `track_6_unseen_texture`）。

```text
vlabench_benchmark（本仓库）                      Policy Node（如 lerobot_infer）
  进程内持有 VLABench dm_control 环境
  proprio_state (7D) / image/camera1..3 / wrist -> 观测缓存 + 策略推理
  action <---------------------------------------- 7D JointCommand（EEF + gripper）
  policy_command --------------------------------> start / reset_scene / set_instruction / stop
  使用 env.get_intention_score() 与 env.get_task_progress() 计分
  benchmark_status / benchmark_result + Forge tool_in / tool_out
```

---

## Node、Endpoint 与 Tool API

| 项 | 当前实现 |
| --- | --- |
| 生产 Node | 1 个：`vlabench_benchmark`；源码入口 [`main.py`](main.py)，打包入口 `vlabench_benchmark/vlabench_benchmark` |
| Tool 支持 | `serve: true` 时作为直接 Endpoint 提供方；`serve: false`（autorun）不注册 Endpoint |
| Endpoint | serve 模式下 1 个：`benchmark.controller` |
| Operation | 2 个：`describe`（Query，支持可选 `suite`）、`run`（Session，episode 边界可停，并发上限 1） |
| 直接 HTTP Tool API | 0；通过 Dora `tool_in` / `tool_out` 连接 `gateway` |
| Gateway Tool | 由 Skill / Gateway 的 `tools.specs` 声明（例如 `vlabench.benchmark.describe`、`vlabench.benchmark.run`） |

| Tool ID（Skill 示例） | Endpoint / Operation | 提供方 |
| --- | --- | --- |
| `vlabench.benchmark.describe` | `benchmark.controller / describe`（Query） | `vlabench_benchmark`（`serve: true`） |
| `vlabench.benchmark.run` | `benchmark.controller / run`（Session） | `vlabench_benchmark`（`serve: true`） |

核心实现：[`main.py`](main.py)、[`config.py`](config.py)、
[`adapters/vlabench_adapter.py`](adapters/vlabench_adapter.py)、
[`bench_tool/descriptor.py`](bench_tool/descriptor.py)、
[`bench_tool/endpoints.py`](bench_tool/endpoints.py)、
[`bench_tool/node.py`](bench_tool/node.py)。

兼容基线：Forge 1.x 依赖线（`dora-rs==0.4.1`、`forge-msgs==1.2.0`、`forge-tool[dora]==1.0.0`、Python 3.12），
详见 [`pyproject.toml`](pyproject.toml) 与 [`nodes/vlabench_benchmark/pyproject.toml`](nodes/vlabench_benchmark/pyproject.toml)。

> **PAOS 平台发布**：已以 Node `vlabench_benchmark 0.1.0`（`node_type: other`、`repository: other-benchmark-vlabench`、Forge 1.x）
> 及 Skill `vlabench 0.1.0`（`smolvla`、`pi05`）正式登记至 PAOS 资源平台。

---

## 支持的 Suite 与任务覆盖

| Suite | 类型 | 任务数 | 每任务初始状态 / Episode 数 | 默认 `max_steps` |
| --- | --- | ---: | --- | ---: |
| `primitive` | 随机种子（`random_init=True`，对齐 `huggingface/lerobot`） | 21 | `episodes_per_task`（默认 10） | 500 |
| `composite` | 随机种子（`random_init=True`，对齐 `huggingface/lerobot`） | 22 | `episodes_per_task`（默认 10） | 500 |
| `track_1_in_distribution` | 官方 VLABench Track JSON（`episode_config`） | 10 | 每任务 50 | 200 |
| `track_2_cross_category` | 官方 VLABench Track JSON（`episode_config`） | 10 | 每任务 10–50（按任务不同） | 200 |
| `track_3_common_sense` | 官方 VLABench Track JSON（`episode_config`） | 10 | 每任务 50 | 200 |
| `track_4_semantic_instruction` | 官方 VLABench Track JSON（`episode_config`） | 10 | 每任务 50 | 200 |
| `track_6_unseen_texture` | 官方 VLABench Track JSON（`episode_config`） | 10 | 每任务 50 | 200 |
| `custom` | 通过 `custom_tasks: [...]` 指定任务子集 | 自定义 | `episodes_per_task` | 500 |

---

## 状态、动作与相机契约

### 本体状态（`proprio_state`，7D `JointState`）

| 索引 | 关节名（`STATE_JOINTS`） | 语义 |
| ---: | --- | --- |
| 0..2 | `eef_pos_x`, `eef_pos_y`, `eef_pos_z` | 机器人基座坐标系下末端 XYZ（米）：`ee_pos_world - robot_base_xyz` |
| 3..5 | `eef_euler_x`, `eef_euler_y`, `eef_euler_z` | 由 `ee_state[3:7]`（`wxyz`）转换的外旋 `'xyz'` 欧拉角（弧度） |
| 6 | `gripper` | 保留原始 `ee_state[7]` 标量（与 LeRobot / VLABench 训练数据保持一致） |

### 动作（`action`，7D `JointCommand`，`ACTION_DIM = 7`）

- `control_mode: eef_abs`（默认）：`[x, y, z（基座系）, rx, ry, rz（外旋 'xyz' 弧度）, gripper]`。
- `control_mode: eef_delta`：在当前基座系末端位姿上叠加增量 + 绝对夹爪值。
- `gripper_mode`：
  - `continuous`（默认，对齐 `huggingface/lerobot` 与 `lerobot/smolvla_vlabench`）：Franka 双指控制量 `clip(g, 0, 1) * 0.04`。
  - `threshold`（对齐 OpenPI / `VLABench/pi05-primitive-10task`）：`g >= gripper_open_threshold` 时为 `0.04`，否则 `0.0`。
- 逆运动学：通过 `env.robot.get_qpos_from_ee_pos(physics, pos=pos_world, quat=quat_wxyz, inplace=False, max_steps=ik_max_steps)`
  映射为 9 维 Franka `ctrl`（7 臂关节 + 2 指关节）。

### 相机映射（`camera_map`）

VLABench `dm_env` 按固定顺序输出 4 路相机（`obs["rgb"][0..3]`）：

| 索引 | 视角名 | 默认 Dora 通道 | `lerobot/smolvla_vlabench` 键 | OpenPI / LeRobot `pi05` 键 |
| ---: | --- | --- | --- | --- |
| 0 | `right` | `image/camera1` | `observation.images.camera2`（`image/right`） | `observation.images.second_image`（`left_wrist_0_rgb`） |
| 1 | `left` | `image/camera2` | （未使用） | （未使用） |
| 2 | `front` | `image/camera3` | `observation.images.camera1`（`image/front`） | `observation.images.image`（`base_0_rgb`） |
| 3 | `wrist` | `image/wrist` | `observation.images.camera3`（`image/wrist`） | `observation.images.wrist_image`（`right_wrist_0_rgb`） |

通过修改 `benchmark.yaml` 中的 `camera_map` 即可无代码适配不同策略的相机组合。

---

## 外部仿真资产与 `VLABENCH_ROOT` Overlay 机制

VLABench 需要约 12.02 GB 外部 MuJoCo 网格与场景资产（`obj/` 与 `scenes/`），托管于
[`lerobot/vlabench-assets`](https://huggingface.co/datasets/lerobot/vlabench-assets)
（锁定提交 `08d7a4479a55c8fbb89ac0fd6fcf06e53d65b4a4`）。Node 制品**绝不**打入外部网格资产与策略权重。

资产目录解析优先级（`config.py:resolve_assets_dir`）：
1. `benchmark.yaml` 中的 `assets_dir`
2. 环境变量 `VLABENCH_ASSETS_DIR`
3. `~/.PhyAgentOS/benchmarks.yaml` 中的 `vlabench.assets_dir`
4. 默认目录 `~/.PhyAgentOS/cache/vlabench/assets`（若存在）

由于上游 `VLABench/__init__.py` 会在导入时强制覆写 `os.environ["VLABENCH_ROOT"]` 为
`site-packages/VLABench`，[`adapters/vlabench_adapter.py`](adapters/vlabench_adapter.py)
会在 `import VLABench` 之后、导入 `VLABench.envs/tasks/robots` 之前构建轻量符号链接 overlay
（包内 `configs/`、`assets/base`、`assets/robots` + 外部 `assets/obj`、`assets/scenes`）并指向它。

---

## Linux x86_64 构建、打包与冒烟步骤

在具备 `uv` 与 NVIDIA EGL（或 OSMesa）的 Linux x86_64 服务器上执行：

```bash
# 1) 安装完整 Forge 1.x 依赖并运行全部单测
uv sync --all-groups
uv run pytest -q

# 2) 锁定依赖并构建自包含 PAOS directory_tar_gz Node 制品
uv lock --project nodes/vlabench_benchmark
python3 scripts/build_node_bundle.py \
  --version 0.1.0 \
  --bundle-env \
  --output-dir dist

# 3) 解包验证 Node 运行时环境
mkdir -p /tmp/check_vlabench
tar -xzf dist/vlabench_benchmark-0.1.0-linux-x86_64.tar.gz -C /tmp/check_vlabench
/tmp/check_vlabench/vlabench_benchmark/vlabench_benchmark --check-env

# 4) 准备 VLABench 外部资产与 SmolVLA 权重（供 Skill 端到端冒烟）
HF_ENDPOINT=https://hf-mirror.com \
  python3 skill-template/scripts/prepare.py --profile smolvla

# 5) 将构建产物 SHA256 回填到 skill-template/skill.yaml 后打包平铺 Skill tar.gz
python3 scripts/package_skill.py --output-dir dist
```

---

## 当前验证状态

已在 Linux x86_64 服务器（Ubuntu，Python 3.12，NVIDIA RTX PRO 6000 Blackwell EGL + NVIDIA H200 CUDA）完成实测：

- **全量单元与契约测试**：`uv run pytest -q` — **114 passed**（覆盖 `tests/`、`_core/tests/`、`bench_tool/tests/`，基于真实 `dora-rs==0.4.1`、`forge-msgs==1.2.0`、`forge-tool==1.0.0`）。
- **自包含 Node 制品（`directory_tar_gz`）**：
  - `vlabench_benchmark-0.1.0-linux-x86_64.tar.gz` — 870,358,069 字节（~830 MiB），27,139 个成员（`<= 50,000`），通过 PAOS 官方 `artifact_facts.py` 校验（`node_archive_valid: true, errors: []`）。
  - 异目录解包后执行 `--check-env --require-assets` 返回 `ok: true, errors: []`（26 项运行时模块含 `VLABench.tasks`、`VLABench.tasks.components.specific_entities`、`rrt_algorithms.rrt.rrt` 全部通过）。
- **平铺 Skill 制品（`vlabench-0.1.0.tar.gz`）**：12 文件，`archive-manifest.json` 校验通过，经 `forge validate` 返回 `ok: true, issues: []`。
- **完整三节点 Forge 1.x 端到端冒烟**（`gateway 1.1.0` + 解包版 `vlabench_benchmark 0.1.0` GPU 6 EGL + `lerobot_infer 1.3.4` 加载 `lerobot/smolvla_vlabench` GPU 3 CUDA）：
  - `GET /tools` 3 工具就绪；`describe` 实测通过 `primitive`（21 任务，`action_dim=7`）与 `track_1_in_distribution`（10 任务，50 初始态）。
  - 同一常驻会话内依次完成 `primitive / select_fruit`（500 步，`mean_policy_latency_ms = 58.4 ms`，`status = succeeded`，`success_rate = 0.0`，录得 9.0 MB `1920×480` 4 视角运动 MP4）与 `track_1_in_distribution / select_painting`（200 步，`mean_policy_latency_ms = 47.1 ms`，`status = succeeded`，`success_rate = 0.0`，录得 5.0 MB `1920×480` 4 视角运动 MP4），随后优雅停止 `policy`。
- **混合 GPU 宿主机提示**：在 H200 NVL（纯计算卡）与 RTX PRO 6000（带图形管线）混插服务器上，需将 `MUJOCO_EGL_DEVICE_ID` 指向带图形管线的 GPU，否则 MuJoCo EGL 离屏渲染会出现黑帧。
- **尚未执行**：推送 GitHub 仓库、向 PAOS 资源平台登记 Node / Skill，以及多任务/多种子全量成功率评测（登记 Skill 前需先产出一份任务成功证据视频）。
