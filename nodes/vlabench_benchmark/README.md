# `vlabench_benchmark` Node Runtime Manifest

This directory defines the self-contained Python 3.12 runtime environment bundled
into the PAOS Forge 1.x `vlabench_benchmark-<version>-linux-x86_64.tar.gz`
(`directory_tar_gz`) Node artifact.

## Why `pyproject.toml` + `uv.lock`

- **Forge 1.x pinned stack**: `dora-rs==0.4.1`, `forge-msgs==1.2.0`,
  `forge-tool[dora]==1.0.0`.
- **VLABench pinned stack**: `mujoco==3.2.2`, `dm-control==1.0.22`,
  `open3d==0.19.0` (first Open3D release with `cp312` `manylinux_2_31_x86_64`
  wheels), and exact Git commit SHAs for `OpenMOSS/VLABench` and
  `motion-planning/rrt-algorithms`.
- **No weights or 12 GB mesh assets inside the Node artifact**: VLABench
  meshes/scenes (`obj/` and `scenes/`, ~12.02 GB from `lerobot/vlabench-assets`)
  are prepared externally at runtime into `~/.PhyAgentOS/cache/vlabench/assets`
  (or configured via `VLABENCH_ASSETS_DIR` / `benchmark.yaml:assets_dir`).

## Locking & Building on Linux x86_64

Generate `uv.lock` and build the relocatable bundle on a Linux x86_64 host
(e.g. Ubuntu 20.04 / 22.04 with `uv` installed):

```bash
# 1) Generate uv.lock (optional: set UV_INDEX_URL=https://mirrors.aliyun.com/pypi/simple)
uv lock --project nodes/vlabench_benchmark

# 2) Build the self-contained PAOS directory_tar_gz Node bundle
python3 scripts/build_node_bundle.py \
  --version 0.1.0 \
  --bundle-env \
  --output-dir dist

# 3) Smoke-check the extracted bundle on Linux x86_64
tar -xzf dist/vlabench_benchmark-0.1.0-linux-x86_64.tar.gz -C /tmp/check_vb
/tmp/check_vb/vlabench_benchmark/vlabench_benchmark --check-env
```

If offline or behind a proxy on the build machine, you can override `[tool.uv.sources]`
with local checkouts via `uv lock` or pass `--vlabench-src` / `--rrt-src` to
`scripts/build_node_bundle.py`.
