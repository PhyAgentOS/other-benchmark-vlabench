#!/usr/bin/env python3
"""Runtime verification helper for the packaged `vlabench_benchmark` Node.

Checks:
1. Python 3.12 interpreter and core Forge 1.x / VLABench runtime imports.
2. Node application modules (`config`, `adapters.vlabench_adapter`, `_core`, `bench_tool`).
3. Optional external VLABench asset directory (`obj/` and `scenes/`) when
   `--require-assets` is passed.
"""

from __future__ import annotations

import argparse
import importlib
import json
import os
import sys
from pathlib import Path

REQUIRED_MODULES: tuple[str, ...] = (
    "dora",
    "forge_msgs",
    "forge_tool",
    "numpy",
    "pyarrow",
    "yaml",
    "mujoco",
    "dm_control",
    "cv2",
    "scipy",
    "sklearn",
    "open3d",
    "PIL",
    "imageio",
    "colorlog",
    "h5py",
    "matplotlib",
    "openai",
    "rrt_algorithms",
    "rrt_algorithms.rrt.rrt",
    "VLABench",
    "VLABench.utils.register",
    "VLABench.envs",
    "VLABench.robots",
)


def check_vlabench_package_data() -> list[str]:
    """Verify upstream VLABench non-Python data & namespace subpackages are bundled."""
    errors: list[str] = []
    try:
        import VLABench  # type: ignore

        pkg_root = Path(VLABench.__file__).resolve().parent
    except Exception as exc:
        return [f"VLABench import failed: {exc}"]
    for rel in (
        "configs/camera_config.json",
        "configs/evaluation/tracks/track_1_in_distribution.json",
        "assets/base",
        "assets/robots",
        "utils/register.py",
        "tasks/components/specific_entities",
    ):
        if not (pkg_root / rel).exists():
            errors.append(f"Missing bundled VLABench runtime data: {pkg_root / rel}")
    return errors


def check_imports() -> tuple[dict[str, str], list[str]]:
    versions: dict[str, str] = {}
    missing: list[str] = []
    for mod_name in REQUIRED_MODULES:
        try:
            mod = importlib.import_module(mod_name)
            ver = getattr(mod, "__version__", None) or getattr(mod, "VERSION", None) or "ok"
            versions[mod_name] = str(ver)
        except Exception as exc:
            missing.append(f"{mod_name}: {type(exc).__name__}: {exc}")
    return versions, missing


def check_app(app_dir: Path) -> list[str]:
    errors: list[str] = []
    app_str = str(app_dir.resolve())
    if app_str not in sys.path:
        sys.path.insert(0, app_str)
    for name in ("config", "result", "_core.session", "bench_tool.node", "adapters.vlabench_adapter"):
        try:
            importlib.import_module(name)
        except Exception as exc:
            errors.append(f"{name}: {type(exc).__name__}: {exc}")
    return errors


def check_assets(assets_dir: str | None) -> tuple[str | None, list[str]]:
    from config import resolve_assets_dir

    resolved = resolve_assets_dir(assets_dir)
    errors: list[str] = []
    if not resolved:
        errors.append(
            "VLABench assets_dir not found (set VLABENCH_ASSETS_DIR or place obj/ and scenes/ under ~/.PhyAgentOS/cache/vlabench/assets)"
        )
        return None, errors
    root = Path(resolved)
    for sub in ("obj", "scenes"):
        if not (root / sub).is_dir():
            errors.append(f"Missing required VLABench asset subdirectory: {root / sub}")
    return str(root), errors


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--app-dir", type=Path, default=Path(__file__).resolve().parents[1] / "app")
    parser.add_argument("--assets-dir", type=str, default=None)
    parser.add_argument("--require-assets", action="store_true")
    args = parser.parse_args()

    versions, missing_mods = check_imports()
    pkg_data_errors = check_vlabench_package_data()
    app_errors = check_app(args.app_dir) if args.app_dir.is_dir() else [f"missing app_dir: {args.app_dir}"]

    assets_path: str | None = None
    asset_errors: list[str] = []
    if not app_errors:
        assets_path, found_asset_errors = check_assets(args.assets_dir)
        if args.require_assets:
            asset_errors = found_asset_errors
            if not asset_errors and assets_path:
                try:
                    import VLABench  # type: ignore
                    from adapters.vlabench_adapter import prepare_vlabench_root

                    pkg_root = Path(VLABench.__file__).resolve().parent
                    resolved_root = prepare_vlabench_root(pkg_root, Path(assets_path), None)
                    os.environ["VLABENCH_ROOT"] = str(resolved_root)
                    importlib.import_module("VLABench.tasks")
                    importlib.import_module("VLABench.tasks.components.specific_entities")
                    versions["VLABench.tasks"] = "ok"
                    versions["VLABench.tasks.components.specific_entities"] = "ok"
                except Exception as exc:
                    asset_errors.append(f"VLABench.tasks (with assets overlay): {type(exc).__name__}: {exc}")

    py_ok = sys.version_info[:2] == (3, 12)
    errors: list[str] = []
    if not py_ok:
        errors.append(f"expected Python 3.12, got {sys.version.split()[0]}")
    errors.extend(missing_mods)
    errors.extend(pkg_data_errors)
    errors.extend(app_errors)
    errors.extend(asset_errors)

    report = {
        "ok": not errors,
        "python": sys.version.split()[0],
        "mujoco_gl": os.environ.get("MUJOCO_GL"),
        "pyopengl_platform": os.environ.get("PYOPENGL_PLATFORM"),
        "assets_dir": assets_path,
        "modules": versions,
        "errors": errors,
    }
    print(json.dumps(report, ensure_ascii=False, indent=2))
    return 0 if not errors else 1


if __name__ == "__main__":
    raise SystemExit(main())
