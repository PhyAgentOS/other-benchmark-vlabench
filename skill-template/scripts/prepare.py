#!/usr/bin/env python3
"""Stdlib-only preparation helper for the PAOS VLABench Skill.

Prepares:
1. VLABench external MuJoCo mesh/scene assets (`lerobot/vlabench-assets`,
   pinned revision `08d7a4479a55c8fbb89ac0fd6fcf06e53d65b4a4`, ~12.02 GB) into
   `$VLABENCH_ASSETS_DIR` (or `~/.PhyAgentOS/cache/vlabench/assets`).
2. Selected profile weights (`smolvla`: `lerobot/smolvla_vlabench` +
   `HuggingFaceTB/SmolVLM2-500M-Video-Instruct` cached in offline `HF_HOME`
   layout) into `$VLABENCH_WEIGHTS_DIR` (or `~/.PhyAgentOS/weights/vlabench`).

Uses HF mirror (`HF_ENDPOINT`, default `https://hf-mirror.com`), explicit
`User-Agent`, `curl -C -` Range resume, size validation, and atomic rename.
"""

from __future__ import annotations

import argparse
import concurrent.futures
import json
import os
import subprocess
import sys
import time
import urllib.parse
import urllib.request
import zipfile
from pathlib import Path

HF_ENDPOINT = os.environ.get("HF_ENDPOINT", "https://hf-mirror.com").rstrip("/")
TOKEN_VARS = ("HF_TOKEN", "HUGGING_FACE_HUB_TOKEN")

ASSETS_ZIP_REPO_ID = "jirufengyu/VLABench_assets"
ASSETS_ZIP_REVISION = "9723a6b75cba70cd368c97a9ab17399a191deaff"
ASSETS_ZIP_FILES: tuple[tuple[str, int], ...] = (
    ("scenes.zip", 1015309482),
    ("obj.zip", 4987960728),
)

ASSETS_REPO_ID = "lerobot/vlabench-assets"
ASSETS_REVISION = "08d7a4479a55c8fbb89ac0fd6fcf06e53d65b4a4"

SMOLVLA_REPO_ID = "lerobot/smolvla_vlabench"
SMOLVLA_REVISION = "7ef370813eb35823caa94088b50f5389a51e4c47"

SMOLVLM2_REPO_ID = "HuggingFaceTB/SmolVLM2-500M-Video-Instruct"
SMOLVLM2_REVISION = "7b375e1b73b11138ff12fe22c8f2822d8fe03467"


def log(msg: str) -> None:
    print(f"[vlabench-prepare] {msg}", flush=True)


def hf_token() -> str | None:
    for key in TOKEN_VARS:
        val = os.environ.get(key, "").strip()
        if val:
            return val
    return None


def weights_root() -> Path:
    base = os.environ.get("VLABENCH_WEIGHTS_DIR") or "~/.PhyAgentOS/weights/vlabench"
    return Path(base).expanduser().resolve()


def assets_root() -> Path:
    env_dir = os.environ.get("VLABENCH_ASSETS_DIR", "").strip()
    if env_dir:
        return Path(os.path.expandvars(env_dir)).expanduser().resolve()
    return (Path.home() / ".PhyAgentOS" / "cache" / "vlabench" / "assets").resolve()


def _api_list_files(repo_type: str, repo_id: str, revision: str, subpath: str = "") -> list[dict]:
    prefix = "datasets/" if repo_type == "dataset" else "models/"
    sub = "/" + subpath.strip("/") if subpath.strip("/") else ""
    url = f"{HF_ENDPOINT}/api/{prefix}{repo_id}/tree/{revision}{sub}?recursive=true"
    req = urllib.request.Request(url, headers={"User-Agent": "vlabench-prepare/0.1.0"})
    tok = hf_token()
    if tok:
        req.add_header("Authorization", f"Bearer {tok}")
    with urllib.request.urlopen(req, timeout=60) as resp:
        items = json.loads(resp.read().decode("utf-8"))
    return [item for item in items if item.get("type") == "file"]


def _download_one(url: str, dst: Path, expected_size: int | None, use_token: bool = False) -> bool:
    if dst.is_file() and (expected_size is None or dst.stat().st_size == expected_size):
        return False
    dst.parent.mkdir(parents=True, exist_ok=True)
    part = dst.with_name(dst.name + ".part")
    cmd = [
        "curl",
        "-fSL",
        "--retry",
        "5",
        "--retry-delay",
        "3",
        "--connect-timeout",
        "30",
        "--speed-limit",
        "10240",
        "--speed-time",
        "90",
        "-A",
        "vlabench-prepare/0.1.0",
        "-C",
        "-",
        "-o",
        str(part),
    ]
    tok = hf_token() if use_token else None
    if tok:
        cmd += ["-H", f"Authorization: Bearer {tok}"]
    cmd.append(url)

    last_err: Exception | None = None
    for attempt in range(1, 13):
        if expected_size is not None and part.is_file():
            cur = part.stat().st_size
            if cur == expected_size:
                os.replace(part, dst)
                return True
            if cur > expected_size:
                part.unlink(missing_ok=True)
        res = subprocess.run(cmd)
        if res.returncode == 0:
            if expected_size is None or (part.is_file() and part.stat().st_size == expected_size):
                os.replace(part, dst)
                return True
            cur = part.stat().st_size if part.is_file() else 0
            part.unlink(missing_ok=True)
            last_err = RuntimeError(f"size mismatch for {dst.name}: got={cur} expected={expected_size}")
        else:
            last_err = subprocess.CalledProcessError(res.returncode, cmd)
        time.sleep(min(3 * attempt, 15))
    raise RuntimeError(f"Download failed after 12 attempts: {dst.name}: {last_err}")


def download_hf_tree(
    *,
    repo_type: str,
    repo_id: str,
    revision: str,
    dst_dir: Path,
    subpath: str = "",
    use_token: bool = False,
    workers: int = 8,
) -> tuple[int, int]:
    items = _api_list_files(repo_type, repo_id, revision, subpath)
    sub_prefix = subpath.strip("/") + "/" if subpath.strip("/") else ""
    prefix = "datasets/" if repo_type == "dataset" else ""

    tasks: list[tuple[str, Path, int | None]] = []
    for item in items:
        full_path = item["path"]
        rel = full_path[len(sub_prefix):] if sub_prefix and full_path.startswith(sub_prefix) else full_path
        size = int(item["size"]) if item.get("size") is not None else None
        quoted = urllib.parse.quote(full_path, safe="/")
        url = f"{HF_ENDPOINT}/{prefix}{repo_id}/resolve/{revision}/{quoted}"
        tasks.append((url, dst_dir / rel, size))

    if not tasks:
        raise RuntimeError(f"No files found in {repo_id}@{revision}/{subpath}")

    total_gb = sum(s or 0 for _, _, s in tasks) / (1024**3)
    log(f"Syncing {repo_id}@{revision[:12]} -> {dst_dir} ({len(tasks)} files, {total_gb:.2f} GB)")
    t0 = time.time()
    downloaded = 0

    big = [t for t in tasks if (t[2] or 0) > 256 * 1024 * 1024]
    small = [t for t in tasks if (t[2] or 0) <= 256 * 1024 * 1024]

    if small:
        with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as pool:
            futs = [pool.submit(_download_one, u, d, s, use_token) for u, d, s in small]
            for fut in concurrent.futures.as_completed(futs):
                if fut.result():
                    downloaded += 1

    for u, d, s in big:
        log(f"  Downloading large file {d.name} ({(s or 0) / (1024**3):.2f} GB)...")
        if _download_one(u, d, s, use_token):
            downloaded += 1

    log(f"Done {repo_id}: total={len(tasks)} downloaded={downloaded} elapsed={time.time() - t0:.1f}s")
    return len(tasks), downloaded


def prepare_assets(dst: Path) -> None:
    if (dst / "obj").is_dir() and (dst / "scenes").is_dir():
        if (
            (dst / f".vlabench_assets_{ASSETS_ZIP_REVISION[:12]}.ready").is_file()
            or (dst / f".vlabench_assets_{ASSETS_REVISION[:12]}.ready").is_file()
            or (dst / ".vlabench_assets_zip.ready").is_file()
            or os.environ.get("VLABENCH_ASSETS_DIR")
        ):
            log(f"VLABENCH_ASSETS_CACHED: {dst}")
            return

    source_mode = os.environ.get("VLABENCH_ASSETS_SOURCE", "zip").strip().lower()
    dst.mkdir(parents=True, exist_ok=True)

    if source_mode != "lerobot":
        # Default fast path: 2 zip archives (~6.0 GB compressed) instead of 35,681 small HTTP files.
        dl_dir = dst / ".downloads"
        dl_dir.mkdir(parents=True, exist_ok=True)
        for fname, expected_size in ASSETS_ZIP_FILES:
            url = f"{HF_ENDPOINT}/datasets/{ASSETS_ZIP_REPO_ID}/resolve/{ASSETS_ZIP_REVISION}/{fname}"
            archive_path = dl_dir / fname
            log(f"Downloading {ASSETS_ZIP_REPO_ID}@{ASSETS_ZIP_REVISION[:12]}/{fname} -> {archive_path}")
            _download_one(url, archive_path, expected_size, use_token=False)
            log(f"Extracting {fname} -> {dst}")
            with zipfile.ZipFile(archive_path) as zf:
                zf.extractall(dst)
        if not ((dst / "obj").is_dir() and (dst / "scenes").is_dir()):
            raise RuntimeError(f"VLABench assets incomplete under {dst}: expected obj/ and scenes/")
        (dst / f".vlabench_assets_{ASSETS_ZIP_REVISION[:12]}.ready").write_text(
            f"{ASSETS_ZIP_REVISION}\n", encoding="utf-8"
        )
        log(f"VLABENCH_ASSETS_READY: {dst}")
        return

    # Optional fallback: 35,681 individual files from lerobot/vlabench-assets
    try:
        os.environ["HF_ENDPOINT"] = HF_ENDPOINT
        os.environ.setdefault("HF_HUB_DISABLE_XET", "1")
        os.environ.setdefault("HF_HUB_DOWNLOAD_TIMEOUT", "60")
        from huggingface_hub import snapshot_download  # type: ignore

        log(f"Downloading {ASSETS_REPO_ID}@{ASSETS_REVISION[:12]} via huggingface_hub -> {dst}")
        snapshot_download(
            repo_id=ASSETS_REPO_ID,
            repo_type="dataset",
            revision=ASSETS_REVISION,
            local_dir=str(dst),
            token=hf_token(),
            max_workers=4,
        )
    except ImportError:
        download_hf_tree(
            repo_type="dataset",
            repo_id=ASSETS_REPO_ID,
            revision=ASSETS_REVISION,
            dst_dir=dst,
            workers=4,
        )

    if not ((dst / "obj").is_dir() and (dst / "scenes").is_dir()):
        raise RuntimeError(f"VLABench assets incomplete under {dst}: expected obj/ and scenes/")
    (dst / f".vlabench_assets_{ASSETS_REVISION[:12]}.ready").write_text(
        f"{ASSETS_REVISION}\n", encoding="utf-8"
    )
    log(f"VLABENCH_ASSETS_READY: {dst}")


def prepare_smolvla(wroot: Path) -> None:
    ckpt = wroot / "smolvla_vlabench"
    if not ((ckpt / "model.safetensors").is_file() and (ckpt / "config.json").is_file()):
        download_hf_tree(
            repo_type="model",
            repo_id=SMOLVLA_REPO_ID,
            revision=SMOLVLA_REVISION,
            dst_dir=ckpt,
        )
    else:
        log(f"VLABENCH_SMOLVLA_CACHED: {ckpt}")

    model_cache = wroot / "hf_home/hub/models--HuggingFaceTB--SmolVLM2-500M-Video-Instruct"
    snap = model_cache / "snapshots" / SMOLVLM2_REVISION
    if not ((snap / "config.json").is_file() and any(snap.glob("*.safetensors"))):
        download_hf_tree(
            repo_type="model",
            repo_id=SMOLVLM2_REPO_ID,
            revision=SMOLVLM2_REVISION,
            dst_dir=snap,
        )
    else:
        log(f"VLABENCH_SMOLVLM2_CACHED: {snap}")
    refs = model_cache / "refs"
    refs.mkdir(parents=True, exist_ok=True)
    (refs / "main").write_text(SMOLVLM2_REVISION + "\n", encoding="utf-8")
    log(f"VLABENCH_WEIGHTS_READY: profile=smolvla ckpt={ckpt} hf_home={wroot / 'hf_home'}")


def prepare_pi05(wroot: Path, *, env_var: str, default_rel: str, profile: str) -> None:
    env_dir = os.environ.get(env_var, "").strip()
    ckpt = Path(os.path.expandvars(env_dir)).expanduser().resolve() if env_dir else (wroot / default_rel)
    if (ckpt / "model.safetensors").is_file() and (ckpt / "config.json").is_file():
        log(f"VLABENCH_{profile.upper()}_CACHED: {ckpt}")
        return
    raise FileNotFoundError(
        f"Converted LeRobot Pi0.5 checkpoint not found at {ckpt} (env {env_var}). "
        f"See weights.yaml and SKILL.md for preparing profile={profile!r} weights and PaliGemma tokenizer."
    )


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--skill-root", type=Path, default=Path(__file__).resolve().parents[1])
    parser.add_argument("--profile", default="smolvla")
    parser.add_argument("--skip-assets", action="store_true", help="Skip preparing VLABench mesh/scene assets")
    parser.add_argument("--skip-weights", action="store_true", help="Skip preparing policy weights")
    args = parser.parse_args()

    if not args.skip_assets:
        prepare_assets(assets_root())

    if not args.skip_weights:
        wroot = weights_root()
        if args.profile == "smolvla":
            prepare_smolvla(wroot)
        elif args.profile == "pi05":
            prepare_pi05(wroot, env_var="VLABENCH_PI05_MODEL_DIR", default_rel="pi05_primitive_10task/lerobot", profile="pi05")
        else:
            raise ValueError(f"Unsupported VLABench Skill profile: {args.profile!r}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
