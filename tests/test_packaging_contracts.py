"""Local contract tests for Node packaging and Skill template consistency.

Verifies without requiring Linux/MuJoCo/uv:
- All YAML files in `skill-template/` have zero duplicate keys.
- `skill.yaml` `gateway_url` port matches `profiles/smolvla/gateway.yaml`.
- `profiles/smolvla/policy.yaml` `joints` match `config.STATE_JOINTS` verbatim.
- `profiles/smolvla/policy.yaml` `image_inputs` keys exist in `profiles/smolvla/benchmark.yaml` `camera_map`.
- `scripts/build_node_bundle.py --unbundled` produces a valid PAOS `directory_tar_gz` archive.
- `scripts/package_skill.py` rejects placeholder SHA by default and produces a valid flat Skill
  tar.gz with matching `archive-manifest.json` when `--allow-placeholder-sha` is passed.
"""

from __future__ import annotations

import hashlib
import json
import re
import tarfile
from pathlib import Path

import pytest

from config import STATE_JOINTS
from scripts.build_node_bundle import (
    ENTRYPOINT,
    pack_tar_gz,
    stage_bundle,
    validate_node_archive,
)
from scripts.package_skill import check_duplicate_yaml_keys, package_skill

REPO_ROOT = Path(__file__).resolve().parents[1]
SKILL_DIR = REPO_ROOT / "skill-template"


def test_skill_template_yaml_no_duplicate_keys() -> None:
    yaml_files = sorted(list(SKILL_DIR.rglob("*.yaml")) + list(SKILL_DIR.rglob("*.yml")))
    assert yaml_files, "expected YAML files under skill-template/"
    for yml in yaml_files:
        errors = check_duplicate_yaml_keys(yml)
        assert not errors, f"Duplicate YAML keys in {yml}: {errors}"


def test_skill_cross_file_contracts() -> None:
    skill_text = (SKILL_DIR / "skill.yaml").read_text(encoding="utf-8")
    m_url = re.search(r"gateway_url:\s*http://127\.0\.0\.1:(\d+)", skill_text)
    assert m_url

    expected_profiles = ("smolvla", "pi05")
    for profile in expected_profiles:
        pdir = SKILL_DIR / "profiles" / profile
        gw_text = (pdir / "gateway.yaml").read_text(encoding="utf-8")
        policy_text = (pdir / "policy.yaml").read_text(encoding="utf-8")
        bench_text = (pdir / "benchmark.yaml").read_text(encoding="utf-8")
        df_text = (pdir / "dataflow.yaml").read_text(encoding="utf-8")

        # Gateway URL port matches gateway.yaml port
        m_port = re.search(r"^port:\s*(\d+)\s*$", gw_text, re.M)
        assert m_port, f"missing port in {profile}/gateway.yaml"
        assert m_url.group(1) == m_port.group(1)

        # Policy joint names match STATE_JOINTS verbatim in exact order
        policy_joints = re.findall(r"-\s*\{name:\s*([A-Za-z0-9_]+),\s*mode:\s*position\}", policy_text)
        assert policy_joints == STATE_JOINTS, f"joint mismatch in {profile}"

        # Every image input in policy.yaml is wired from a benchmark.yaml camera_map channel in dataflow.yaml
        img_block = policy_text.split("image_inputs:", 1)[1]
        policy_img_channels = re.findall(r"^\s*(image/[A-Za-z0-9_]+)\s*:", img_block, re.M)
        assert policy_img_channels == ["image/front", "image/right", "image/wrist"], f"unexpected channels in {profile}: {policy_img_channels}"
        for ch in policy_img_channels:
            m_src = re.search(rf"^\s*{re.escape(ch)}:\s*vlabench_benchmark/(image/[A-Za-z0-9_]+)\s*$", df_text, re.M)
            assert m_src, f"{ch} not wired from vlabench_benchmark in {profile}/dataflow.yaml"
            assert f"{m_src.group(1)}:" in bench_text, f"{m_src.group(1)} missing in {profile}/benchmark.yaml"

        # Tool ports match bench_tool/node.py (`tool_in` / `tool_out`) & gateway providers
        assert "tool_in:" in df_text
        assert "- tool_out" in df_text
        assert "vlabench_benchmark/tool_out" in df_text
        assert "gateway/benchmark_tool_out" in df_text
        assert "providers:" in gw_text, f"missing tools.providers in {profile}/gateway.yaml"
        assert "endpoint_id: policy.runner" in gw_text, f"bad policy endpoint in {profile}/gateway.yaml"
        assert "operation: serve" in gw_text, f"bad policy operation in {profile}/gateway.yaml"
        assert ":-${" not in df_text, f"nested shell default unsupported by Dora in {profile}/dataflow.yaml"


def test_build_node_bundle_unbundled_passes_paos_archive_rules(tmp_path: Path) -> None:
    stage_parent = tmp_path / "stage"
    bundle_root = stage_bundle(
        stage_parent,
        bundle_env=False,
        python_version="3.12",
        vlabench_src=None,
        rrt_src=None,
    )
    archive = tmp_path / f"{ENTRYPOINT}-0.1.0-linux-x86_64.tar.gz"
    size_bytes, sha = pack_tar_gz(bundle_root, archive)
    assert size_bytes > 0
    assert len(sha) == 64

    errors = validate_node_archive(archive, entrypoint=ENTRYPOINT)
    assert errors == [], f"Node archive validation failed: {errors}"

    with tarfile.open(archive, "r:gz") as tf:
        names = set(tf.getnames())
    # Must contain entrypoint, app sources, runtime verifier & pyproject
    assert f"{ENTRYPOINT}/{ENTRYPOINT}" in names
    assert f"{ENTRYPOINT}/app/main.py" in names
    assert f"{ENTRYPOINT}/app/adapters/vlabench_adapter.py" in names
    assert f"{ENTRYPOINT}/runtime/verify.py" in names
    assert f"{ENTRYPOINT}/runtime/env/pyproject.toml" in names
    # Must NEVER bundle skill-template or tests into the Node artifact
    assert not any("skill-template" in n for n in names)
    assert not any("/tests/" in n for n in names)


def test_package_skill_placeholder_guard_and_flat_layout(tmp_path: Path) -> None:
    # Default mode refuses placeholder Node SHA256
    with pytest.raises(ValueError, match="REPLACE_WITH_"):
        package_skill(SKILL_DIR, tmp_path, allow_placeholder_sha=False)

    # Dry-run mode builds a flat tar.gz with verified archive-manifest.json
    info = package_skill(SKILL_DIR, tmp_path, allow_placeholder_sha=True)
    archive = Path(info["archive"])
    assert archive.is_file()

    with tarfile.open(archive, "r:gz") as tf:
        members = tf.getmembers()
        names = [m.name for m in members]
        assert "skill.yaml" in names
        assert "SKILL.md" in names
        assert "archive-manifest.json" in names
        assert not any(n.startswith("skill-template/") or n == "." for n in names)
        for m in members:
            assert not m.issym() and not m.islnk()
            if m.name.endswith(".sh"):
                assert m.mode & 0o111, f"shell script not executable: {m.name}"

        manifest = json.loads(tf.extractfile("archive-manifest.json").read().decode("utf-8"))
        listed = {entry["path"]: entry for entry in manifest["files"]}
        assert "archive-manifest.json" not in listed
        assert set(listed.keys()) == set(names) - {"archive-manifest.json"}
        for rel, meta in listed.items():
            raw = tf.extractfile(rel).read()
            assert len(raw) == meta["size"]
            assert hashlib.sha256(raw).hexdigest() == meta["sha256"]
