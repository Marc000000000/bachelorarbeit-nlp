from __future__ import annotations

import importlib.util
from pathlib import Path

import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parent.parent


def _load_mod():
    spec = importlib.util.spec_from_file_location(
        "genz_compare", REPO_ROOT / "src" / "08_compare_genz_before_after.py"
    )
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_genz_before_after_comparison_synthetic(tmp_path: Path) -> None:
    mod = _load_mod()
    rng = np.random.default_rng(42)
    rows = []
    emb_list = []

    for i in range(12):
        actor = "de_alpha" if i < 6 else "fr_beta"
        country = "DE" if i < 6 else "FR"
        is_protest = i in (0, 1, 2, 6, 7, 8)
        rows.append(
            {
                "true_post_id": str(1000 + i),
                "actor_id": actor,
                "country": country,
                "date_utc": f"2026-10-{10+i:02d}",
                "dimension": "pluralism" if is_protest else "unclassified",
                "is_protest_keyword": is_protest,
                "text": (
                    f"genz protest demonstration youth rally {actor} {i}"
                    if is_protest
                    else f"budget tax economy routine update {actor} {i}"
                ),
            }
        )
        base = np.array([1.0, 0.0, 0.0, 0.0, 0.0, 0.0], dtype=np.float32) if is_protest else np.array([0.0, 1.0, 0.0, 0.0, 0.0, 0.0], dtype=np.float32)
        vec = base + rng.normal(0.0, 0.1, size=6).astype(np.float32)
        vec /= np.linalg.norm(vec)
        emb_list.append(vec)

    posts_path = tmp_path / "posts.csv"
    emb_path = tmp_path / "emb.npy"
    pd.DataFrame(rows).to_csv(posts_path, index=False, encoding="utf-8")
    np.save(emb_path, np.vstack(emb_list))

    out_dir = tmp_path / "genz_comparison"
    manifest = mod.run_comparison(
        posts_path=posts_path,
        embeddings_path=emb_path,
        out_dir=out_dir,
        seed=42,
    )

    stats = manifest["extra"]["summary_stats"]
    assert stats["n_before"] == 12
    assert stats["n_after"] == 6
    assert stats["n_removed_non_protest"] == 6
    assert (out_dir / "comparison_summary.md").exists()
    assert (out_dir / "similarity" / "cosine_similarity_before.csv").exists()
    assert (out_dir / "similarity" / "cosine_similarity_after.csv").exists()
    assert (out_dir / "similarity" / "cosine_similarity_diff_after_minus_before.csv").exists()
    assert len(manifest["extra"]["charts"]) == 12
