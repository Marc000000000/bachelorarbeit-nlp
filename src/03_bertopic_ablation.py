from __future__ import annotations

import argparse
import itertools
import json
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from bertopic import BERTopic
from hdbscan import HDBSCAN
from sklearn.decomposition import NMF
from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer
from umap import UMAP

_ROOT = Path(__file__).resolve().parent.parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from reproducibility import set_global_seed, write_run_manifest  # noqa: E402
from src.common import PrecomputedReduction  # noqa: E402
from src.config import DEFAULT_MIN_CLUSTER_SIZE, DEFAULT_MIN_SAMPLES, DEFAULT_N_COMPONENTS, DEFAULT_N_NEIGHBORS  # noqa: E402

# Baseline and BERTopic runs share one table, so every row has all columns.
_COLUMNS = (
    "run_id", "method", "status", "seed", "n_docs", "n_neighbors", "n_components", "min_cluster_size", "min_samples",
    "nmf_n_topics", "metric", "n_clusters", "noise_count", "noise_ratio", "top_n_words", "topic_diversity",
    "dbcv_relative_validity", "runtime_sec", "error",
)


def _cluster_stats(assignments: np.ndarray, words: dict[str, list[str]], top_n_words: int, start: float) -> dict[str, Any]:
    noise = int((assignments == -1).sum())
    return {
        "n_clusters": len(words),
        "noise_count": noise,
        "noise_ratio": round(noise / len(assignments), 6) if len(assignments) else 0.0,
        "topic_diversity": round(compute_topic_diversity(list(words.values()), top_n=top_n_words), 6),
        "runtime_sec": round(time.perf_counter() - start, 4),
    }


def compute_topic_diversity(topic_words: list[list[str]], top_n: int = 10) -> float:
    """Compute Topic Diversity (Dieng et al., 2020): unique terms / (T * top_n).

    Returns 0.0 when there are no non-noise topics or top_n <= 0.
    """
    if not topic_words or top_n <= 0:
        return 0.0
    unique_words: set[str] = set()
    for words in topic_words:
        unique_words.update(w for w in words[:top_n] if w)
    return float(len(unique_words) / (len(topic_words) * top_n))


def ensure_l2_normalized(
    embeddings: np.ndarray,
    *,
    metric: str,
    auto_normalize: bool = True,
    atol: float = 1e-3,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Verify (and optionally enforce) L2 normalization for cosine metric."""
    emb = np.asarray(embeddings, dtype=np.float32)
    if emb.ndim != 2:
        raise ValueError(f"Expected 2D embeddings array, got shape {emb.shape}")
    if not np.isfinite(emb).all():
        raise ValueError("Embeddings contain NaN or infinite values.")

    norms = np.linalg.norm(emb, axis=1)
    nonzero_mask = norms > 0
    is_unit = bool(
        nonzero_mask.any() and np.allclose(norms[nonzero_mask], 1.0, atol=atol)
    )
    info: dict[str, Any] = {
        "input_min_norm": float(norms.min()) if len(norms) else 0.0,
        "input_max_norm": float(norms.max()) if len(norms) else 0.0,
        "zero_norm_rows": int((~nonzero_mask).sum()),
        "was_l2_normalized": is_unit,
        "normalized_on_load": False,
    }

    if metric.lower() == "cosine" and not is_unit:
        if not auto_normalize:
            raise ValueError(
                "Cosine metric requires L2-normalized embeddings, but input norms "
                f"range from {info['input_min_norm']:.4f} to {info['input_max_norm']:.4f}."
            )
        safe_norms = np.where(nonzero_mask, norms, 1.0)[:, None]
        emb = emb / safe_norms
        info["normalized_on_load"] = True

    return emb, info


def load_texts(path: Path, text_col: str) -> list[str]:
    if path.suffix.lower() == ".parquet":
        df = pd.read_parquet(path)
    else:
        df = pd.read_csv(path)
    if text_col not in df.columns:
        raise ValueError(f"Column '{text_col}' not found in {path}")
    return df[text_col].fillna("").astype(str).tolist()


def run_tfidf_nmf_baseline(
    texts: list[str],
    *,
    n_topics: int,
    seed: int,
    top_n_words: int = 10,
    max_features: int = 5000,
    min_df: int = 1,
    max_df: float = 0.95,
) -> tuple[dict[str, Any], dict[str, list[str]]]:
    """Run a deterministic TF-IDF + NMF baseline and report aligned metrics."""
    set_global_seed(seed)
    start = time.perf_counter()

    vectorizer = TfidfVectorizer(
        max_features=max_features,
        min_df=min_df,
        max_df=max_df,
        ngram_range=(1, 2),
    )
    tfidf = vectorizer.fit_transform(texts)
    feature_names = vectorizer.get_feature_names_out()

    if tfidf.shape[1] == 0:
        raise ValueError("TF-IDF vocabulary is empty for the provided texts.")

    effective_n_topics = max(1, min(n_topics, tfidf.shape[0], tfidf.shape[1]))
    nmf = NMF(
        n_components=effective_n_topics,
        init="nndsvda",
        random_state=seed,
        max_iter=500,
    )
    doc_topic = nmf.fit_transform(tfidf)

    row_sums = doc_topic.sum(axis=1)
    assignments = np.where(row_sums > 0, doc_topic.argmax(axis=1), -1)

    topics_dict = {
        str(t): [str(feature_names[i]) for i in np.argsort(nmf.components_[t])[::-1][:top_n_words]]
        for t in sorted(set(assignments.tolist()) - {-1})
    }
    row = dict.fromkeys(_COLUMNS) | {
        "run_id": f"tfidf_nmf_k{effective_n_topics}_s{seed}",
        "method": "tfidf_nmf_baseline",
        "status": "ok",
        "seed": seed,
        "n_docs": len(texts),
        "nmf_n_topics": effective_n_topics,
        "metric": "tfidf_cosine",
        "top_n_words": top_n_words,
        **_cluster_stats(assignments, topics_dict, top_n_words, start),
    }
    return row, topics_dict


def run_bertopic_config(
    texts: list[str],
    embeddings: np.ndarray,
    *,
    n_neighbors: int,
    n_components: int,
    min_cluster_size: int,
    min_samples: int,
    metric: str,
    seed: int,
    top_n_words: int = 10,
    umap_cache: dict[tuple, np.ndarray] | None = None,
) -> tuple[dict[str, Any], dict[str, list[str]]]:
    """Run a single reproducible UMAP + HDBSCAN + BERTopic configuration.

    `umap_cache` is shared by configurations that differ only in the HDBSCAN settings.
    """
    set_global_seed(seed)
    start = time.perf_counter()
    row = dict.fromkeys(_COLUMNS) | {
        "run_id": f"nn{n_neighbors}_nc{n_components}_mcs{min_cluster_size}_ms{min_samples}_s{seed}",
        "method": "bertopic_umap_hdbscan",
        "status": "ok",
        "seed": seed,
        "n_docs": len(texts),
        "n_neighbors": n_neighbors,
        "n_components": n_components,
        "min_cluster_size": min_cluster_size,
        "min_samples": min_samples,
        "metric": metric,
        "top_n_words": top_n_words,
    }

    try:
        key = (n_neighbors, n_components, metric, seed)
        cache = umap_cache if umap_cache is not None else {}
        if key not in cache:
            cache[key] = UMAP(
                n_neighbors=n_neighbors,
                n_components=n_components,
                min_dist=0.0,
                metric=metric,
                random_state=seed,
            ).fit_transform(embeddings)
        umap_model = PrecomputedReduction(cache[key])
        hdbscan_model = HDBSCAN(
            min_cluster_size=min_cluster_size,
            min_samples=min_samples,
            metric="euclidean",
            cluster_selection_method="eom",
            prediction_data=False,
            gen_min_span_tree=True,
        )
        vectorizer_model = CountVectorizer(min_df=1)
        topic_model = BERTopic(
            umap_model=umap_model,
            hdbscan_model=hdbscan_model,
            vectorizer_model=vectorizer_model,
            top_n_words=top_n_words,
            calculate_probabilities=False,
            verbose=False,
        )
        topics, _ = topic_model.fit_transform(texts, embeddings=embeddings)
        topics_arr = np.asarray(topics, dtype=int)

        topics_dict = {
            str(cid): [str(word) for word, _score in (topic_model.get_topic(cid) or [])[:top_n_words]]
            for cid in sorted(set(topics_arr.tolist()) - {-1})
        }
        row.update(_cluster_stats(topics_arr, topics_dict, top_n_words, start))
        dbcv = getattr(hdbscan_model, "relative_validity_", None) if topics_dict else None
        if dbcv is not None and np.isfinite(dbcv):
            row["dbcv_relative_validity"] = round(float(dbcv), 6)
        return row, topics_dict
    except Exception as exc:
        row.update(status="failed", runtime_sec=round(time.perf_counter() - start, 4), error=f"{type(exc).__name__}: {exc}")
        return row, {}


def run_ablation(
    *,
    texts_path: Path,
    embeddings_path: Path,
    out_dir: Path,
    text_col: str = "text",
    n_neighbors_grid: list[int] | None = None,
    n_components_grid: list[int] | None = None,
    min_cluster_size_grid: list[int] | None = None,
    min_samples_grid: list[int] | None = None,
    metric: str = "cosine",
    top_n_words: int = 10,
    nmf_topics: int = 10,
    seed: int = 42,
    auto_normalize: bool = True,
) -> dict[str, Any]:
    """Execute the full TF-IDF+NMF baseline and UMAP/HDBSCAN/BERTopic grid."""
    set_global_seed(seed)

    nn_grid = n_neighbors_grid or DEFAULT_N_NEIGHBORS
    nc_grid = n_components_grid or DEFAULT_N_COMPONENTS
    mcs_grid = min_cluster_size_grid or DEFAULT_MIN_CLUSTER_SIZE
    ms_grid = min_samples_grid or DEFAULT_MIN_SAMPLES

    texts = load_texts(texts_path, text_col=text_col)
    raw_embeddings = np.load(embeddings_path)
    if len(texts) != raw_embeddings.shape[0]:
        raise ValueError(
            f"Row count mismatch: {len(texts)} texts vs {raw_embeddings.shape[0]} embeddings."
        )
    if len(texts) == 0:
        raise ValueError("Input dataset is empty.")

    embeddings, norm_info = ensure_l2_normalized(
        raw_embeddings,
        metric=metric,
        auto_normalize=auto_normalize,
    )

    out_dir.mkdir(parents=True, exist_ok=True)
    rows: list[dict[str, Any]] = []
    topic_terms_by_run: dict[str, dict[str, list[str]]] = {}

    baseline_row, baseline_topics = run_tfidf_nmf_baseline(
        texts,
        n_topics=nmf_topics,
        seed=seed,
        top_n_words=top_n_words,
    )
    rows.append(baseline_row)
    topic_terms_by_run[baseline_row["run_id"]] = baseline_topics
    print(
        f"[baseline] {baseline_row['run_id']}: clusters={baseline_row['n_clusters']}, "
        f"noise={baseline_row['noise_count']}/{baseline_row['n_docs']} "
        f"({baseline_row['noise_ratio']:.1%}), "
        f"diversity@{top_n_words}={baseline_row['topic_diversity']:.4f}"
    )

    grid_combos = list(itertools.product(nn_grid, nc_grid, mcs_grid, ms_grid))
    umap_cache: dict[tuple, np.ndarray] = {}
    for n_neighbors, n_components, min_cluster_size, min_samples in grid_combos:
        row, topics_dict = run_bertopic_config(
            texts,
            embeddings,
            n_neighbors=n_neighbors,
            n_components=n_components,
            min_cluster_size=min_cluster_size,
            min_samples=min_samples,
            metric=metric,
            seed=seed,
            top_n_words=top_n_words,
            umap_cache=umap_cache,
        )
        rows.append(row)
        topic_terms_by_run[row["run_id"]] = topics_dict
        if row["status"] == "ok":
            print(
                f"[grid] {row['run_id']}: clusters={row['n_clusters']}, "
                f"noise={row['noise_count']}/{row['n_docs']} ({row['noise_ratio']:.1%}), "
                f"diversity@{top_n_words}={row['topic_diversity']:.4f}, "
                f"dbcv={row['dbcv_relative_validity']}"
            )
        else:
            print(f"[grid] {row['run_id']}: FAILED ({row['error']})")

    csv_path = out_dir / "grid_results.csv"
    json_path = out_dir / "grid_results.json"
    manifest_path = out_dir / "run_manifest.json"

    df_results = pd.DataFrame(rows)
    df_results.to_csv(csv_path, index=False, encoding="utf-8")

    payload: dict[str, Any] = {
        "seed": seed,
        "metric": metric,
        "top_n_words": top_n_words,
        "n_docs": len(texts),
        "embeddings_shape": list(embeddings.shape),
        "embeddings_l2_info": norm_info,
        "grid": {
            "n_neighbors": nn_grid,
            "n_components": nc_grid,
            "min_cluster_size": mcs_grid,
            "min_samples": ms_grid,
        },
        "runs": rows,
        "topics_by_run": topic_terms_by_run,
    }
    json_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")


    bertopic_runs = [r for r in rows if r["method"] == "bertopic_umap_hdbscan"]
    manifest = write_run_manifest(
        manifest_path,
        stage="bertopic_ablation",
        seed=seed,
        input_files=[texts_path, embeddings_path],
        extra={
            "metric": metric,
            "top_n_words": top_n_words,
            "nmf_topics": nmf_topics,
            "n_docs": len(texts),
            "embeddings_shape": list(embeddings.shape),
            "embeddings_l2_info": norm_info,
            "grid": payload["grid"],
            "n_grid_runs": len(bertopic_runs),
            "n_ok_runs": sum(1 for r in bertopic_runs if r["status"] == "ok"),
            "n_failed_runs": sum(1 for r in bertopic_runs if r["status"] == "failed"),
            "baseline_summary": baseline_row,
            "outputs": {
                "grid_results_csv": csv_path.as_posix(),
                "grid_results_json": json_path.as_posix(),
            },
        },
    )
    print(f"Wrote {csv_path}, {json_path}, and {manifest_path}")
    return manifest


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Reproducible UMAP/HDBSCAN/BERTopic ablation grid with TF-IDF+NMF baseline."
    )
    parser.add_argument("--texts", type=Path, required=True, help="CSV/Parquet with text column")
    parser.add_argument("--text-col", type=str, default="text", help="Text column name")
    parser.add_argument("--embeddings", type=Path, required=True, help="Precomputed .npy embeddings")
    parser.add_argument("--n-neighbors", type=int, nargs="+", default=DEFAULT_N_NEIGHBORS)
    parser.add_argument("--n-components", type=int, nargs="+", default=DEFAULT_N_COMPONENTS)
    parser.add_argument("--min-cluster-size", type=int, nargs="+", default=DEFAULT_MIN_CLUSTER_SIZE)
    parser.add_argument("--min-samples", type=int, nargs="+", default=DEFAULT_MIN_SAMPLES)
    parser.add_argument("--metric", type=str, default="cosine")
    parser.add_argument("--top-n-words", type=int, default=10)
    parser.add_argument("--nmf-topics", type=int, default=10)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--out-dir", type=Path, default=Path("artifacts/ablation"))
    parser.add_argument(
        "--no-auto-normalize",
        action="store_true",
        help="Fail instead of L2-normalizing embeddings when metric='cosine'.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    run_ablation(
        texts_path=args.texts,
        embeddings_path=args.embeddings,
        out_dir=args.out_dir,
        text_col=args.text_col,
        n_neighbors_grid=args.n_neighbors,
        n_components_grid=args.n_components,
        min_cluster_size_grid=args.min_cluster_size,
        min_samples_grid=args.min_samples,
        metric=args.metric,
        top_n_words=args.top_n_words,
        nmf_topics=args.nmf_topics,
        seed=args.seed,
        auto_normalize=not args.no_auto_normalize,
    )


if __name__ == "__main__":
    main()
