from pathlib import Path
import sys
import numpy as np

from src.manifest import collect_package_versions, set_global_seed, write_run_manifest


def test_venv_interpreter() -> None:
    exe = Path(sys.executable).as_posix().lower()
    assert ".venv/scripts/python.exe" in exe


def test_core_packages_installed() -> None:
    versions = collect_package_versions()
    for pkg, ver in versions.items():
        assert ver is not None, f"Missing package: {pkg}"


def test_seed_and_manifest_roundtrip(tmp_path: Path) -> None:
    sample = tmp_path / "corpus.txt"
    sample.write_text("GenZ protest post 1\nGenZ protest post 2\n", encoding="utf-8")

    set_global_seed(42)
    a = np.random.rand(4)
    set_global_seed(42)
    b = np.random.rand(4)
    assert np.allclose(a, b)

    manifest_path = tmp_path / "run_manifest.json"
    manifest = write_run_manifest(
        manifest_path,
        stage="unit_test",
        seed=42,
        input_files=[sample],
        extra={"noise_cluster_id": -1},
    )
    assert manifest_path.exists()
    assert str(sample.as_posix()) in manifest["input_sha256"]
    assert len(manifest["input_sha256"][str(sample.as_posix())]) == 64
