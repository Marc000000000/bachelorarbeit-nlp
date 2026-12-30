from __future__ import annotations

import argparse
import os
import subprocess
import sys
from pathlib import Path

_ROOT = Path(__file__).resolve().parent.parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from src.config import (  # noqa: E402
    DEFAULT_EMBEDDING_MODEL,
    DEFAULT_N_BOOTSTRAP,
    DEFAULT_SEED,
    DEFAULT_SENTIMENT_MODEL,
)

REPO_ROOT = Path(__file__).resolve().parent.parent


def _run_stage(name: str, *args: object) -> None:
    print(f"\n=== Stage: {name} ===")
    path = os.pathsep.join(p for p in (str(REPO_ROOT), os.environ.get("PYTHONPATH", "")) if p)
    subprocess.run([sys.executable, f"src/{name}.py", *map(str, args)], cwd=REPO_ROOT,
                   env={**os.environ, "PYTHONPATH": path}, check=True)


def main() -> None:
    parser = argparse.ArgumentParser(description="Run the complete reproducible Bachelorarbeit NLP pipeline.")
    parser.add_argument("--input-dir", type=Path, default=Path(".data"))
    parser.add_argument("--artifacts-dir", type=Path, default=Path("artifacts"))
    parser.add_argument("--embedding-model", type=str, default=DEFAULT_EMBEDDING_MODEL)
    parser.add_argument("--sentiment-model", type=str, default=DEFAULT_SENTIMENT_MODEL)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    parser.add_argument("--n-bootstrap", type=int, default=DEFAULT_N_BOOTSTRAP)
    parser.add_argument("--threshold-scope", choices=["global", "language"], default="global")
    parser.add_argument("--skip-ablation", action="store_true")
    parser.add_argument("--skip-sentiment", action="store_true")
    parser.add_argument("--fast-grid", action="store_true", help="Run a compact UMAP/HDBSCAN ablation grid.")
    args = parser.parse_args()

    art, seed = args.artifacts_dir, ("--seed", args.seed)
    posts, embeddings = art / "ingest" / "posts_clean.csv", art / "embeddings" / "embeddings.npy"

    _run_stage("01_ingest_preprocess", "--input-dir", args.input_dir, "--out-dir", art / "ingest", *seed)
    _run_stage("02_embed_xlmr", "--input", posts, "--text-col", "text", "--model", args.embedding_model,
               "--batch-size", args.batch_size, "--out-dir", art / "embeddings", *seed)
    if not args.skip_ablation:
        # Without --fast-grid the full grid from src/config.py is used.
        grid = "--n-neighbors 10 15 --n-components 5 --min-cluster-size 10 20 --min-samples 5".split() if args.fast_grid else []
        _run_stage("03_bertopic_ablation", "--texts", posts, "--embeddings", embeddings, "--out-dir", art / "ablation", *grid, *seed)
    _run_stage("04_deductive_classify", "--posts", posts, "--embeddings", embeddings, "--out-dir", art / "deductive",
               "--model", args.embedding_model, "--threshold-scope", args.threshold_scope, *seed)
    if not args.skip_sentiment:
        _run_stage("05_sentiment_bootstrap", "--posts", art / "deductive" / "posts_classified.csv", "--out-dir", art / "sentiment",
                   "--model", args.sentiment_model, "--n-bootstrap", args.n_bootstrap, *seed)
    _run_stage("06_visualize_report", "--artifacts-dir", art, "--out-dir", art / "report", *seed)
    print("\nPipeline completed successfully.")


if __name__ == "__main__":
    main()
