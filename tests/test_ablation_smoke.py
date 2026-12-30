from __future__ import annotations

import importlib.util
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

REPO_ROOT = Path(__file__).resolve().parent.parent
SCRIPT_PATH = REPO_ROOT / "src" / "03_bertopic_ablation.py"


def _load_ablation_module():
    spec = importlib.util.spec_from_file_location("bertopic_ablation", SCRIPT_PATH)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _make_synthetic_corpus(tmp_path: Path, seed: int = 42) -> tuple[Path, Path, int]:
    """Create a small, purely synthetic 3-cluster corpus and aligned embeddings."""
    rng = np.random.default_rng(seed)
    n_per_cluster = 20
    dim = 16

    cluster_templates = [
        "climate protest solar wind emissions policy strike rally energy youth",
        "housing rent inflation salary wages market budget grocery cost bills",
        "transit subway bicycle train station commuter bus route mobility city",
    ]
    centers = rng.normal(loc=0.0, scale=1.0, size=(3, dim))
    centers *= 4.0

    texts: list[str] = []
    emb_rows: list[np.ndarray] = []

    for cid, template in enumerate(cluster_templates):
        vocab = template.split()
        for i in range(n_per_cluster):
            picks = rng.choice(vocab, size=7, replace=True)
            texts.append(f"synthetic sample {cid} {i} " + " ".join(picks))
            vec = centers[cid] + rng.normal(loc=0.0, scale=0.25, size=dim)
            emb_rows.append(vec)

    # Add synthetic outlier vectors so noise (-1) handling is exercised
    for i in range(4):
        texts.append(f"outlier miscellaneous alpha beta gamma delta {i}")
        emb_rows.append(rng.normal(loc=0.0, scale=6.0, size=dim))

    embeddings = np.vstack(emb_rows).astype(np.float32)
    embeddings /= np.linalg.norm(embeddings, axis=1, keepdims=True)

    texts_path = tmp_path / "synthetic_texts.csv"
    emb_path = tmp_path / "synthetic_embeddings.npy"
    pd.DataFrame({"text": texts}).to_csv(texts_path, index=False, encoding="utf-8")
    np.save(emb_path, embeddings)
    return texts_path, emb_path, len(texts)


def test_topic_diversity_edge_cases() -> None:
    mod = _load_ablation_module()
    assert mod.compute_topic_diversity([], top_n=10) == 0.0
    assert mod.compute_topic_diversity([["a", "b"], ["a", "b"]], top_n=2) == pytest.approx(0.5)
    assert mod.compute_topic_diversity([["a", "b"], ["c", "d"]], top_n=2) == pytest.approx(1.0)


def test_ensure_l2_normalized_behavior() -> None:
    mod = _load_ablation_module()
    raw = np.array([[3.0, 4.0], [0.0, 0.0]], dtype=np.float32)

    normalized, info = mod.ensure_l2_normalized(raw, metric="cosine", auto_normalize=True)
    assert info["was_l2_normalized"] is False
    assert info["normalized_on_load"] is True
    assert info["zero_norm_rows"] == 1
    assert np.allclose(np.linalg.norm(normalized[0]), 1.0, atol=1e-5)
    assert np.allclose(normalized[1], 0.0)

    with pytest.raises(ValueError, match="L2-normalized"):
        mod.ensure_l2_normalized(raw, metric="cosine", auto_normalize=False)


def test_ablation_cli_smoke_and_manifest(tmp_path: Path) -> None:
    texts_path, emb_path, n_docs = _make_synthetic_corpus(tmp_path, seed=42)
    out_dir_1 = tmp_path / "ablation_run_1"
    out_dir_2 = tmp_path / "ablation_run_2"

    common_args = [
        sys.executable,
        str(SCRIPT_PATH),
        "--texts",
        str(texts_path),
        "--embeddings",
        str(emb_path),
        "--n-neighbors",
        "8",
        "--n-components",
        "3",
        "--min-cluster-size",
        "6",
        "10",
        "--min-samples",
        "2",
        "--nmf-topics",
        "3",
        "--top-n-words",
        "10",
        "--seed",
        "42",
    ]

    proc_1 = subprocess.run(
        [*common_args, "--out-dir", str(out_dir_1)],
        cwd=str(REPO_ROOT),
        capture_output=True,
        text=True,
        check=True,
    )
    assert "Wrote" in proc_1.stdout

    csv_path = out_dir_1 / "grid_results.csv"
    json_path = out_dir_1 / "grid_results.json"
    manifest_path = out_dir_1 / "run_manifest.json"
    assert csv_path.exists()
    assert json_path.exists()
    assert manifest_path.exists()

    df = pd.read_csv(csv_path)
    assert len(df) == 3  # 1 baseline + 2 grid configs
    assert set(df["method"]) == {"tfidf_nmf_baseline", "bertopic_umap_hdbscan"}
    assert (df["status"] == "ok").all()
    assert (df["n_docs"] == n_docs).all()
    assert (df["noise_count"] >= 0).all()
    assert ((df["noise_ratio"] >= 0.0) & (df["noise_ratio"] <= 1.0)).all()
    assert np.allclose(df["noise_ratio"], df["noise_count"] / n_docs, atol=1e-5)
    assert ((df["topic_diversity"] >= 0.0) & (df["topic_diversity"] <= 1.0)).all()
    assert (df["n_clusters"] >= 1).all()

    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    assert manifest["stage"] == "bertopic_ablation"
    assert manifest["seed"] == 42
    assert len(manifest["input_sha256"]) == 2
    for digest in manifest["input_sha256"].values():
        assert len(digest) == 64
    assert manifest["extra"]["n_grid_runs"] == 2
    assert manifest["extra"]["n_ok_runs"] == 2
    assert manifest["extra"]["n_failed_runs"] == 0
    assert manifest["extra"]["baseline_summary"]["method"] == "tfidf_nmf_baseline"

    payload = json.loads(json_path.read_text(encoding="utf-8"))
    assert payload["embeddings_l2_info"]["was_l2_normalized"] is True
    assert payload["top_n_words"] == 10
    assert len(payload["topics_by_run"]) == 3

    # Reproducibility check with identical seed
    subprocess.run(
        [*common_args, "--out-dir", str(out_dir_2)],
        cwd=str(REPO_ROOT),
        capture_output=True,
        text=True,
        check=True,
    )
    df_2 = pd.read_csv(out_dir_2 / "grid_results.csv")
    cols = ["run_id", "n_clusters", "noise_count", "noise_ratio", "topic_diversity"]
    pd.testing.assert_frame_equal(df[cols], df_2[cols])
