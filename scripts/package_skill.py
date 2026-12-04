#!/usr/bin/env python3
"""Package `skill-template/` as a flat PAOS Skill tar.gz with `archive-manifest.json`.

Follows PAOS `skill-bundle-layout.md`:
- Flat tar root (`skill.yaml`, `SKILL.md`, `archive-manifest.json`, `profiles/...`,
  no wrapping top-level directory and no `.` entry).
- Generates `archive-manifest.json` listing every regular file except itself.
- Rejects symlinks, hard links, `.git`/`.env`/`.DS_Store`, duplicate YAML keys,
  and placeholder Node SHA256 values (unless `--allow-placeholder-sha` is passed
  for local dry-run packaging).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import shutil
import stat
import tarfile
import tempfile
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_SOURCE = REPO_ROOT / "skill-template"
FORBIDDEN_PARTS = {".git", ".env", ".DS_Store", "__pycache__", ".idea"}
PLACEHOLDER_MARKER = "REPLACE_WITH_"
MAX_SKILL_MEMBERS = 10_000


def _check_duplicate_yaml_keys_pyyaml(text: str, path: Path) -> list[str]:
    import yaml  # type: ignore

    errors: list[str] = []

    def _walk(node, prefix: str = "") -> None:
        if isinstance(node, yaml.MappingNode):
            seen: dict[str, int] = {}
            for key_node, val_node in node.value:
                k = str(key_node.value)
                line = key_node.start_mark.line + 1
                if k in seen:
                    errors.append(
                        f"{path.name}: duplicate YAML key {prefix}{k!r} at line {line} (first at line {seen[k]})"
                    )
                else:
                    seen[k] = line
                _walk(val_node, f"{prefix}{k}.")
        elif isinstance(node, yaml.SequenceNode):
            for idx, item in enumerate(node.value):
                _walk(item, f"{prefix}[{idx}].")

    doc = yaml.compose(text)
    if doc is not None:
        _walk(doc)
    return errors


def _check_duplicate_yaml_keys_stdlib(text: str, path: Path) -> list[str]:
    """Fallback indentation-aware duplicate mapping key detector when PyYAML is absent."""
    errors: list[str] = []
    # Stack of (indent_col, dict[key, line_no])
    stack: list[tuple[int, dict[str, int]]] = []
    key_re = re.compile(r"^([ ]*)([A-Za-z0-9_./-]+)\s*:(?:\s|$)")
    seq_key_re = re.compile(r"^([ ]*)-\s+([A-Za-z0-9_./-]+)\s*:(?:\s|$)")

    in_block_scalar_indent: int | None = None
    for lineno, raw in enumerate(text.splitlines(), start=1):
        stripped = raw.strip()
        if not stripped or stripped.startswith("#"):
            continue
        indent = len(raw) - len(raw.lstrip(" "))
        if in_block_scalar_indent is not None:
            if indent > in_block_scalar_indent:
                continue
            in_block_scalar_indent = None

        m_seq = seq_key_re.match(raw)
        if m_seq:
            seq_indent = len(m_seq.group(1))
            while stack and stack[-1][0] >= seq_indent:
                stack.pop()
            # Start a fresh mapping scope for this sequence item
            item_indent = seq_indent + 2
            key = m_seq.group(2)
            stack.append((item_indent, {key: lineno}))
            if raw.rstrip().endswith((">-", ">", "|-", "|")):
                in_block_scalar_indent = item_indent
            continue

        if stripped.startswith("-"):
            while stack and stack[-1][0] >= indent:
                stack.pop()
            continue

        m = key_re.match(raw)
        if not m:
            continue
        col = len(m.group(1))
        key = m.group(2)
        while stack and stack[-1][0] > col:
            stack.pop()
        if not stack or stack[-1][0] < col:
            stack.append((col, {}))
        scope = stack[-1][1]
        if key in scope:
            errors.append(
                f"{path.name}: duplicate YAML key {key!r} at line {lineno} (first at line {scope[key]})"
            )
        else:
            scope[key] = lineno
        if raw.rstrip().endswith((">-", ">", "|-", "|")):
            in_block_scalar_indent = col
    return errors


def check_duplicate_yaml_keys(path: Path) -> list[str]:
    text = path.read_text(encoding="utf-8")
    try:
        import yaml  # type: ignore

        if hasattr(yaml, "compose"):
            return _check_duplicate_yaml_keys_pyyaml(text, path)
    except ImportError:
        pass
    return _check_duplicate_yaml_keys_stdlib(text, path)


def _extract_skill_name_version(skill_yaml: Path) -> tuple[str, str]:
    text = skill_yaml.read_text(encoding="utf-8")
    m_name = re.search(r'^name:\s*["\']?([A-Za-z0-9._-]+)["\']?\s*$', text, re.M)
    m_ver = re.search(r'^version:\s*["\']?([A-Za-z0-9._-]+)["\']?\s*$', text, re.M)
    if not m_name or not m_ver:
        raise ValueError(f"Could not parse name/version from {skill_yaml}")
    return m_name.group(1), m_ver.group(1)


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def package_skill(
    source_dir: Path,
    output_dir: Path,
    *,
    allow_placeholder_sha: bool = False,
    overwrite: bool = False,
) -> dict:
    src = source_dir.resolve()
    if not src.is_dir():
        raise FileNotFoundError(f"Skill source directory not found: {src}")
    skill_yaml = src / "skill.yaml"
    if not skill_yaml.is_file():
        raise FileNotFoundError(f"Missing skill.yaml in {src}")
    if (src / ".paos-manifest.json").exists():
        raise ValueError("Remove legacy .paos-manifest.json; use archive-manifest.json only")

    # Validate YAML duplicate keys and placeholders across all YAML files.
    yaml_errors: list[str] = []
    for yml in sorted(list(src.rglob("*.yaml")) + list(src.rglob("*.yml"))):
        yaml_errors.extend(check_duplicate_yaml_keys(yml))
    if yaml_errors:
        raise ValueError("YAML validation failed:\n  " + "\n  ".join(yaml_errors))

    skill_text = skill_yaml.read_text(encoding="utf-8")
    if PLACEHOLDER_MARKER in skill_text and not allow_placeholder_sha:
        raise ValueError(
            "skill.yaml still contains a placeholder SHA256 (REPLACE_WITH_*). "
            "Build the Linux x86_64 Node artifact first, update skill.yaml, or pass "
            "--allow-placeholder-sha for local dry-run packaging."
        )

    name, version = _extract_skill_name_version(skill_yaml)
    out_path = (output_dir / f"{name}-{version}.tar.gz").resolve()
    if src in out_path.parents:
        raise ValueError("Output archive must be placed outside the skill source directory")
    if out_path.exists() and not overwrite:
        raise FileExistsError(f"Refusing to overwrite existing skill archive: {out_path} (use --overwrite)")

    # Copy into an isolated staging dir so archive-manifest.json is not mutated in-place in source_dir.
    with tempfile.TemporaryDirectory(prefix="vlabench_skill_stage_") as tmp:
        stage = Path(tmp) / "skill"
        shutil.copytree(src, stage, symlinks=True)

        files_meta: list[dict[str, object]] = []
        for path in sorted(stage.rglob("*")):
            if path.is_symlink():
                raise ValueError(f"Skill bundles must not contain symlinks: {path.relative_to(stage)}")
            rel_parts = path.relative_to(stage).parts
            if any(part in FORBIDDEN_PARTS for part in rel_parts):
                raise ValueError(f"Forbidden path inside skill source: {path.relative_to(stage)}")
            rel = path.relative_to(stage).as_posix()
            if path.is_file() and rel != "archive-manifest.json":
                # Ensure shell hooks retain executable bits
                if path.suffix == ".sh":
                    path.chmod(
                        stat.S_IRUSR
                        | stat.S_IWUSR
                        | stat.S_IXUSR
                        | stat.S_IRGRP
                        | stat.S_IXGRP
                        | stat.S_IROTH
                        | stat.S_IXOTH
                    )
                files_meta.append(
                    {
                        "path": rel,
                        "sha256": _sha256_file(path),
                        "size": path.stat().st_size,
                    }
                )

        if len(files_meta) + 1 > MAX_SKILL_MEMBERS:
            raise ValueError(f"Skill archive exceeds {MAX_SKILL_MEMBERS} files")

        manifest_path = stage / "archive-manifest.json"
        manifest_path.write_text(
            json.dumps({"schema_version": 1, "files": files_meta}, ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )

        out_path.parent.mkdir(parents=True, exist_ok=True)

        def _norm(info: tarfile.TarInfo) -> tarfile.TarInfo:
            info.uid = 0
            info.gid = 0
            info.uname = "root"
            info.gname = "root"
            return info

        with tarfile.open(out_path, "w:gz", dereference=False) as tf:
            for item in files_meta:
                rel = str(item["path"])
                tf.add(stage / rel, arcname=rel, recursive=False, filter=_norm)
            tf.add(manifest_path, arcname="archive-manifest.json", recursive=False, filter=_norm)

    bundle_sha = _sha256_file(out_path)
    out_path.with_suffix(".gz.sha256").write_text(f"{bundle_sha}  {out_path.name}\n", encoding="utf-8")
    return {
        "name": name,
        "version": version,
        "archive": str(out_path),
        "size_bytes": out_path.stat().st_size,
        "sha256": bundle_sha,
        "file_count": len(files_meta) + 1,
        "contains_placeholder_sha": PLACEHOLDER_MARKER in skill_text,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-dir", type=Path, default=DEFAULT_SOURCE)
    parser.add_argument("--output-dir", type=Path, default=REPO_ROOT / "dist")
    parser.add_argument("--allow-placeholder-sha", action="store_true")
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()

    result = package_skill(
        args.source_dir,
        args.output_dir,
        allow_placeholder_sha=args.allow_placeholder_sha,
        overwrite=args.overwrite,
    )
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
