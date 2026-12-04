#!/usr/bin/env python3
"""VLABench benchmark node (Dora, Forge 1.x).

Holds the VLABench MuJoCo/dm_control environment and Forge `benchmark.controller`
endpoint in a single process, communicating with any policy node (e.g.
`lerobot_infer`, `vlm_policy`) over Dora.
"""

from __future__ import annotations

import os
import sys

_HERE = os.path.dirname(os.path.abspath(__file__))
if _HERE not in sys.path:
    sys.path.insert(0, _HERE)

from _core.node import run_node  # noqa: E402
from adapters.vlabench_adapter import VLABenchAdapter  # noqa: E402
from config import load_config  # noqa: E402


def _log(msg: str) -> None:
    print(f"[vlabench_bench] {msg}", flush=True)


def main() -> int:
    config_path = os.environ.get("BENCHMARK_CONFIG", os.path.join(_HERE, "config.yaml"))
    cfg = load_config(config_path)
    _log(
        f"suite={cfg.suite} robot={cfg.robot} control={cfg.control_mode} "
        f"gripper={cfg.gripper_mode} camera={cfg.camera_height}x{cfg.camera_width} "
        f"channels={sorted(cfg.camera_map)}"
    )
    adapter = VLABenchAdapter(cfg)
    if getattr(cfg, "serve", False):
        from bench_tool.node import run_serve_tool  # noqa: E402

        return run_serve_tool(cfg, adapter, log=_log)
    return run_node(cfg, adapter, log=_log)


if __name__ == "__main__":
    try:
        sys.exit(main())
    except KeyboardInterrupt:
        sys.exit(0)
