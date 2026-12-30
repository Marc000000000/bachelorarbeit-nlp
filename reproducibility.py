from __future__ import annotations

import hashlib
import json
import os
import platform
import random
import subprocess
import sys
from datetime import datetime, timezone
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path
from typing import Any

import numpy as np

CORE_PACKAGES = [
    "torch",
    "transformers",
    "sentence-transformers",
    "umap-learn",
    "hdbscan",
    "bertopic",
    "scikit-learn",
    "numpy",
    "pandas",
    "pytest",
]
_seed = 42


def set_global_seed(seed: int = 42) -> None:
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    np.random.seed(seed)
    global _seed
    _seed = seed
    # Importing torch takes seconds and several hundred MB; stages without a model skip it.
    if "torch" in sys.modules:
        seed_torch()


def seed_torch() -> None:
    """Apply the current global seed to torch. Called right before a model is loaded."""
    import torch

    torch.manual_seed(_seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(_seed)


def sha256_file(path: Path) -> str:
    hasher = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            hasher.update(chunk)
    return hasher.hexdigest()


def collect_package_versions(packages: list[str] = CORE_PACKAGES) -> dict[str, str | None]:
    versions: dict[str, str | None] = {}
    for pkg in packages:
        try:
            versions[pkg] = version(pkg)
        except PackageNotFoundError:
            versions[pkg] = None
    return versions


def get_git_state() -> dict[str, Any]:
    """HEAD commit plus a flag telling whether the working tree differs from it."""
    root = Path(__file__).resolve().parent

    def _git(*args: str) -> str | None:
        try:
            proc = subprocess.run(
                ["git", *args], cwd=root, capture_output=True, text=True, check=True, timeout=20
            )
            return proc.stdout.strip()
        except (OSError, subprocess.SubprocessError):
            return None

    status = _git("status", "--porcelain")
    return {
        "git_commit": _git("rev-parse", "HEAD") or None,
        "git_dirty": None if status is None else bool(status),
    }


def write_run_manifest(
    output_path: Path,
    *,
    stage: str,
    seed: int = 42,
    input_files: list[Path] | None = None,
    extra: dict[str, Any] | None = None,
) -> dict[str, Any]:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    hashes: dict[str, str] = {}
    for file_path in input_files or []:
        if file_path.exists() and file_path.is_file():
            hashes[str(file_path.as_posix())] = sha256_file(file_path)

    merged = dict(extra or {})
    for key, value in get_git_state().items():
        if merged.get(key) is None:
            merged[key] = value
    lock = Path(__file__).resolve().parent / "requirements.lock.txt"
    if merged.get("requirements_lock_sha256") is None and lock.exists():
        merged["requirements_lock_sha256"] = sha256_file(lock)

    manifest: dict[str, Any] = {
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "stage": stage,
        "seed": seed,
        "python_executable": sys.executable,
        "python_version": sys.version,
        "platform": platform.platform(),
        "packages": collect_package_versions(),
        "input_sha256": hashes,
        "extra": merged,
    }
    output_path.write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")
    return manifest
