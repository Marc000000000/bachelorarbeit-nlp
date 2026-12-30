from __future__ import annotations

import argparse
import sys
from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import plotly.express as px

_ROOT = Path(__file__).resolve().parent.parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from reproducibility import set_global_seed, write_run_manifest  # noqa: E402
from src.common import l2_normalize, save_fig, tokenize_clean, umap_2d  # noqa: E402
from src.config import DEFAULT_SEED  # noqa: E402


def compute_actor_similarity_matrices(
    df: pd.DataFrame,
    embeddings: np.ndarray,
    *,
    vocab_top_k: int = 100,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, dict[str, int]]:
    """Compute pairwise Cosine Similarity, Cosine Distance, and Jaccard Overlap across all actors."""
    actors = sorted(df["actor_id"].astype(str).unique().tolist())
    counts: dict[str, int] = {}
    centroids: dict[str, np.ndarray] = {}
    vocabs: dict[str, set[str]] = {}

    for actor in actors:
        mask = (df["actor_id"].astype(str) == actor).to_numpy()
        sub_emb = embeddings[mask]
        sub_texts = df.loc[mask, "text"].fillna("").astype(str).tolist()
        counts[actor] = int(mask.sum())
        centroids[actor] = l2_normalize(sub_emb.mean(axis=0, keepdims=True))[0]

        counter: Counter[str] = Counter()
        for t in sub_texts:
            counter.update(tokenize_clean(t))
        vocabs[actor] = {w for w, _ in counter.most_common(vocab_top_k)}

    n = len(actors)
    sim_mat = np.zeros((n, n), dtype=float)
    dist_mat = np.zeros((n, n), dtype=float)
    jac_mat = np.zeros((n, n), dtype=float)

    for i, a in enumerate(actors):
        for j, b in enumerate(actors):
            cos_sim = float(np.clip(np.dot(centroids[a], centroids[b]), -1.0, 1.0))
            sim_mat[i, j] = round(cos_sim, 6)
            dist_mat[i, j] = round(1.0 - cos_sim, 6)
            va, vb = vocabs[a], vocabs[b]
            union = va | vb
            jac_mat[i, j] = round(float(len(va & vb) / len(union)), 6) if union else 0.0

    sim_df = pd.DataFrame(sim_mat, index=actors, columns=actors)
    dist_df = pd.DataFrame(dist_mat, index=actors, columns=actors)
    jac_df = pd.DataFrame(jac_mat, index=actors, columns=actors)
    return sim_df, dist_df, jac_df, counts


def compute_diff_matrix(before_df: pd.DataFrame, after_df: pd.DataFrame) -> pd.DataFrame:
    shared = sorted(set(before_df.index) & set(after_df.index))
    if not shared:
        return pd.DataFrame()
    return (after_df.loc[shared, shared] - before_df.loc[shared, shared]).round(6)


def _fit_umap_2d(embeddings: np.ndarray, *, seed: int, n_neighbors_cap: int = 15, cache_dir: Path | None = None) -> np.ndarray:
    set_global_seed(seed)
    n = len(embeddings)
    nn = max(2, min(n_neighbors_cap, n - 1))
    return umap_2d(embeddings, n_neighbors=nn, seed=seed, cache_dir=cache_dir)


def _scatter_umap(
    coords: np.ndarray,
    df: pd.DataFrame,
    *,
    color_col: str,
    symbol_col: str | None,
    title: str,
    out_path: Path,
) -> str:
    plot_cols = [c for c in ["actor_id", "country", "dimension", "date_utc", "is_protest_keyword"] if c in df.columns]
    plot_df = df[plot_cols].copy()
    plot_df["umap_1"] = coords[:, 0]
    plot_df["umap_2"] = coords[:, 1]
    if "is_protest_keyword" in plot_df.columns:
        plot_df["genz_filter"] = plot_df["is_protest_keyword"].map(
            {True: "Protest-Subset", False: "übrige Posts"}
        )
    fig = px.scatter(
        plot_df,
        x="umap_1",
        y="umap_2",
        color=color_col,
        symbol=symbol_col if symbol_col and symbol_col in plot_df.columns else None,
        hover_data=[c for c in ["actor_id", "country", "dimension", "date_utc"] if c in plot_df.columns],
        title=title,
    )
    return save_fig(fig, out_path)


def _heatmap(
    mat_df: pd.DataFrame,
    *,
    title: str,
    out_path: Path,
    color_scale: str = "Viridis",
    zmin: float | None = 0.0,
    zmax: float | None = 1.0,
) -> str | None:
    if mat_df.empty:
        return None
    fig = px.imshow(
        mat_df,
        text_auto=".3f",
        color_continuous_scale=color_scale,
        zmin=zmin,
        zmax=zmax,
        title=title,
    )
    fig.update_layout(xaxis_title="Akteur", yaxis_title="Akteur")
    return save_fig(fig, out_path)


def _off_diag_mean(mat_df: pd.DataFrame) -> float | None:
    if len(mat_df) < 2:
        return None
    arr = mat_df.to_numpy(dtype=float)
    iu = np.triu_indices(len(arr), k=1)
    vals = arr[iu]
    return round(float(vals.mean()), 6) if len(vals) else None


def run_comparison(
    *,
    posts_path: Path,
    embeddings_path: Path,
    out_dir: Path,
    seed: int = DEFAULT_SEED,
    vocab_top_k: int = 100,
    start_utc: str = "2026-09-01",
    filter_mode: str = "regex",
) -> dict[str, Any]:
    set_global_seed(seed)
    out_dir.mkdir(parents=True, exist_ok=True)
    umap_dir = out_dir / "umaps"
    sim_dir = out_dir / "similarity"
    umap_dir.mkdir(parents=True, exist_ok=True)
    sim_dir.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(posts_path, dtype={"true_post_id": str})
    # Pick the protest definition; the rest of this stage reads is_protest_keyword.
    labels = {
        "strict": "Gen-Z-/Jugendproteste (Lexikon, streng)",
        "broad": "Proteste allgemein (Lexikon, breit)",
        "regex": "Proteste allgemein (Regex Stufe 01)",
    }
    if filter_mode not in labels:
        raise ValueError(f"Unknown filter_mode: {filter_mode}")
    label = labels[filter_mode]
    if filter_mode != "regex":
        from src.common import add_protest_flags

        df["text"] = df["text"].fillna("").astype(str)
        df["is_protest_keyword"] = add_protest_flags(df)[f"is_youth_protest_{filter_mode}"].to_numpy()
    embeddings = l2_normalize(np.load(embeddings_path))
    if len(df) != len(embeddings):
        raise ValueError(f"Row mismatch: {len(df)} posts vs {len(embeddings)} embeddings.")

    # Restrict strictly to items since September/October window start
    if "date_utc" in df.columns:
        dt_mask = (df["date_utc"].astype(str) >= start_utc).to_numpy()
    else:
        dt_mask = np.ones(len(df), dtype=bool)
    df_before = df[dt_mask].reset_index(drop=True)
    emb_before = embeddings[dt_mask]

    if "is_protest_keyword" not in df_before.columns:
        raise ValueError("Column 'is_protest_keyword' missing from posts file.")

    after_mask = df_before["is_protest_keyword"].astype(bool).to_numpy()
    df_after = df_before[after_mask].reset_index(drop=True)
    emb_after = emb_before[after_mask]

    if len(df_before) < 4:
        raise ValueError("Need at least 4 posts before filtering to compute UMAP.")
    if len(df_after) < 4:
        raise ValueError("Need at least 4 Gen-Z protest posts after filtering to compute UMAP.")

    # Compute similarity matrices: BEFORE, AFTER, DIFF
    cos_sim_b, cos_dist_b, jac_b, counts_b = compute_actor_similarity_matrices(
        df_before, emb_before, vocab_top_k=vocab_top_k
    )
    cos_sim_a, cos_dist_a, jac_a, counts_a = compute_actor_similarity_matrices(
        df_after, emb_after, vocab_top_k=vocab_top_k
    )
    cos_sim_diff = compute_diff_matrix(cos_sim_b, cos_sim_a)
    jac_diff = compute_diff_matrix(jac_b, jac_a)

    for name, mat in {
        "cosine_similarity_before": cos_sim_b,
        "cosine_similarity_after": cos_sim_a,
        "cosine_similarity_diff_after_minus_before": cos_sim_diff,
        "cosine_distance_before": cos_dist_b,
        "cosine_distance_after": cos_dist_a,
        "jaccard_overlap_before": jac_b,
        "jaccard_overlap_after": jac_a,
        "jaccard_overlap_diff_after_minus_before": jac_diff,
    }.items():
        mat.to_csv(sim_dir / f"{name}.csv", encoding="utf-8")

    # Fit 2D UMAPs (explicitly labeled as exploratory visualization only)
    coords_b = _fit_umap_2d(emb_before, seed=seed, n_neighbors_cap=15, cache_dir=out_dir.parent / "cache")
    coords_a = _fit_umap_2d(emb_after, seed=seed, n_neighbors_cap=10, cache_dir=out_dir.parent / "cache")

    vor, nach = f"VOR Filterung (alle Posts, n={len(df_before)})", f"NACH Filterung (nur {label}, n={len(df_after)})"
    by_dim = "nach Demokratiedimension"
    charts: list[str] = []
    for coords, frame, color, symbol, title, name in (
        (coords_b, df_before, "actor_id", None, f"{vor} – nach Akteur", "before_by_actor"),
        (coords_b, df_before, "country", "actor_id", f"{vor} – nach Land", "before_by_country"),
        (coords_b, df_before, "dimension", "country", f"{vor} – {by_dim}", "before_by_dimension"),
        (coords_b, df_before, "genz_filter", "country", f"VOR Filterung (n={len(df_before)}) – {label} vs. übrige Posts", "before_highlight_genz"),
        (coords_a, df_after, "actor_id", None, f"{nach} – nach Akteur", "after_by_actor"),
        (coords_a, df_after, "dimension", "actor_id", f"{nach} – {by_dim}", "after_by_dimension"),
    ):
        if color != "dimension" or "dimension" in frame.columns:
            charts.append(_scatter_umap(coords, frame, color_col=color, symbol_col=symbol, out_path=umap_dir / f"umap_{name}.html",
                                        title=f"UMAP {title} [explorative Visualisierung]"))

    vor, nach = f"VOR Filterung (n={len(df_before)})", f"NACH Filterung ({label}, n={len(df_after)})"
    cos, jac = "Cosine-Ähnlichkeit zwischen allen Akteuren", f"Lexikalischer Jaccard-Overlap (Top-{vocab_top_k})"
    for mat, title, name, scale, zmin, zmax in (
        (cos_sim_b, f"{cos} – {vor}", "cosine_similarity_before", "Viridis", 0.0, 1.0),
        (cos_sim_a, f"{cos} – {nach}", "cosine_similarity_after", "Viridis", 0.0, 1.0),
        (cos_sim_diff, "Differenz Cosine-Ähnlichkeit (NACH − VOR Filterung)", "cosine_similarity_diff", "RdBu", -0.5, 0.5),
        (jac_b, f"{jac} – {vor}", "jaccard_before", "Viridis", 0.0, 0.5),
        (jac_a, f"{jac} – {nach}", "jaccard_after", "Viridis", 0.0, 0.5),
        (jac_diff, "Differenz Jaccard-Overlap (NACH − VOR Filterung)", "jaccard_diff", "RdBu", -0.3, 0.3),
    ):
        res = _heatmap(mat, title=title, out_path=sim_dir / f"heatmap_{name}.html", color_scale=scale, zmin=zmin, zmax=zmax)
        if res:
            charts.append(res)

    has_comments = (out_dir.parent / "comments" / "comments_clean_anon.csv").exists()
    comments_note = (
        "Kommentare werden getrennt in Stufe 17 verglichen (`comments_analysis/`)."
        if has_comments
        else "Kommentar-Exporte liegen noch nicht vor; Stufe 17 wertet sie nach derselben Logik aus."
    )
    summary_stats = {
        "n_before": len(df_before),
        "n_after": len(df_after),
        "n_removed_non_protest": int(len(df_before) - len(df_after)),
        "share_kept": round(float(len(df_after) / len(df_before)), 6),
        "actor_counts_before": counts_b,
        "actor_counts_after": counts_a,
        "mean_pairwise_cosine_sim_before": _off_diag_mean(cos_sim_b),
        "mean_pairwise_cosine_sim_after": _off_diag_mean(cos_sim_a),
        "mean_pairwise_jaccard_before": _off_diag_mean(jac_b),
        "mean_pairwise_jaccard_after": _off_diag_mean(jac_a),
        "low_n_actors_after": [a for a, c in counts_a.items() if c < 5],
        "unit_analyzed": "posts_only",
        "comments_status": "analysed_in_stage_17" if has_comments else "not_present",
    }

    md_lines = [
        "# Gen-Z-Proteste: Vorher-/Nachher-Vergleich (UMAPs & Sprachähnlichkeit)",
        "",
        "> **Datenbasis:** Nur **Posts** aus `.data/` ab `" + start_utc + "` (UTC). " + comments_note,
        "> **UMAP-Hinweis:** Alle 2D-UMAP-Projektionen dienen ausschließlich der explorativen Visualisierung, nicht als Inferenzverfahren.",
        "",
        "## 1. Korpus vor und nach Entfernung nicht-protestbezogener Posts",
        f"- **Vor Filterung:** `n = {summary_stats['n_before']}` | Verteilung: `{counts_b}`",
        f"- **Nach Filterung ({label}):** `n = {summary_stats['n_after']}` ({summary_stats['share_kept']:.1%} behalten, `{summary_stats['n_removed_non_protest']}` entfernt) | Verteilung: `{counts_a}`",
        f"- **Hinweis zu kleinen Teilmengen (`n < 5`):** `{summary_stats['low_n_actors_after']}` — Ähnlichkeitswerte für diese Akteure basieren auf sehr wenigen Posts und sind rein deskriptiv zu interpretieren.",
        "",
        "## 2. Mittlere paarweise Sprachähnlichkeit (über alle Akteurspaare)",
        f"- **Cosine-Ähnlichkeit:** Vorher = `{summary_stats['mean_pairwise_cosine_sim_before']}` | Nachher = `{summary_stats['mean_pairwise_cosine_sim_after']}`",
        f"- **Jaccard-Overlap (Top-{vocab_top_k}):** Vorher = `{summary_stats['mean_pairwise_jaccard_before']}` | Nachher = `{summary_stats['mean_pairwise_jaccard_after']}`",
        "",
        "### Cosine-Ähnlichkeit VOR Filterung",
        "```text",
        cos_sim_b.to_string(),
        "```",
        "",
        f"### Cosine-Ähnlichkeit NACH Filterung ({label})",
        "```text",
        cos_sim_a.to_string(),
        "```",
        "",
        "### Differenz Cosine-Ähnlichkeit (NACH − VOR)",
        "```text",
        cos_sim_diff.to_string(),
        "```",
        "",
        "### Jaccard-Overlap VOR Filterung",
        "```text",
        jac_b.to_string(),
        "```",
        "",
        f"### Jaccard-Overlap NACH Filterung ({label})",
        "```text",
        jac_a.to_string(),
        "```",
        "",
        "## 3. Erzeugte interaktive HTML-Dateien",
        *[f"- `{c}`" for c in charts],
        "",
    ]
    summary_md = out_dir / "comparison_summary.md"
    summary_md.write_text("\n".join(md_lines), encoding="utf-8")

    manifest = write_run_manifest(
        out_dir / "run_manifest.json",
        stage="genz_before_after_comparison",
        seed=seed,
        input_files=[posts_path, embeddings_path],
        extra={
            "start_utc": start_utc,
            "filter_mode": filter_mode,
            "filter_label": label,
            "vocab_top_k": vocab_top_k,
            "summary_stats": summary_stats,
            "charts": charts,
            "summary_md": summary_md.as_posix(),
        },
    )
    print(
        f"[genz-compare] before={len(df_before)} after={len(df_after)} "
        f"cos_mean_before={summary_stats['mean_pairwise_cosine_sim_before']} "
        f"cos_mean_after={summary_stats['mean_pairwise_cosine_sim_after']} "
        f"charts={len(charts)}"
    )
    return manifest


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Compare UMAP projections and pairwise actor language similarity before vs. after Gen-Z protest filtering."
    )
    parser.add_argument("--posts", type=Path, default=Path("artifacts/deductive/posts_classified.csv"))
    parser.add_argument("--embeddings", type=Path, default=Path("artifacts/embeddings/embeddings.npy"))
    parser.add_argument("--out-dir", type=Path, default=Path("artifacts/genz_comparison"))
    parser.add_argument("--start-utc", type=str, default="2026-09-01")
    parser.add_argument(
        "--filter", choices=["strict", "broad", "regex"], default="strict",
        help="strict = youth-protest lexicon (main analysis); broad/regex = sensitivity checks",
    )
    parser.add_argument("--vocab-top-k", type=int, default=100)
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    run_comparison(
        posts_path=args.posts,
        embeddings_path=args.embeddings,
        out_dir=args.out_dir,
        seed=args.seed,
        vocab_top_k=args.vocab_top_k,
        start_utc=args.start_utc,
        filter_mode=args.filter,
    )


if __name__ == "__main__":
    main()
