from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go

_ROOT = Path(__file__).resolve().parent.parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from reproducibility import set_global_seed, write_run_manifest  # noqa: E402
from src.common import save_fig, umap_2d  # noqa: E402
from src.config import ACTORS, DEFAULT_SEED  # noqa: E402

def build_longitudinal_dimension_fig(df: pd.DataFrame, out_path: Path) -> str:
    df_tmp = df.copy()
    df_tmp["week"] = (
        pd.to_datetime(df_tmp["date_utc"], utc=True, errors="coerce")
        .dt.tz_localize(None)
        .dt.to_period("W")
        .astype(str)
    )
    grouped = df_tmp.groupby(["week", "dimension"], as_index=False).size().rename(columns={"size": "n_posts"})
    fig = px.bar(
        grouped,
        x="week",
        y="n_posts",
        color="dimension",
        title="Zeitlicher Verlauf der Demokratiedimensionen (inkl. unclassified, UTC-Wochen)",
        barmode="stack",
    )
    fig.update_layout(xaxis_title="Woche (UTC)", yaxis_title="Anzahl Posts", legend_title="Dimension")
    return save_fig(fig, out_path)


def build_umap_2d_fig(
    df: pd.DataFrame,
    embeddings: np.ndarray,
    out_path: Path,
    *,
    seed: int = DEFAULT_SEED,
    cache_dir: Path | None = None,
) -> str:
    set_global_seed(seed)
    n_neighbors = max(2, min(15, len(df) - 1))
    coords = umap_2d(embeddings, n_neighbors=n_neighbors, seed=seed, cache_dir=cache_dir)
    plot_df = df[["actor_id", "country", "dimension", "date_utc"]].copy()
    plot_df["umap_1"] = coords[:, 0]
    plot_df["umap_2"] = coords[:, 1]
    fig = px.scatter(
        plot_df,
        x="umap_1",
        y="umap_2",
        color="actor_id",
        symbol="dimension",
        hover_data=["country", "date_utc"],
        title="Explorative 2D-UMAP-Projektion (nur Visualisierung – kein Inferenzverfahren)",
    )
    return save_fig(fig, out_path)


def build_cosine_heatmap(mat_path: Path, dimension: str, out_path: Path) -> str | None:
    if not mat_path.exists():
        return None
    mat_df = pd.read_csv(mat_path, index_col=0)
    if mat_df.empty:
        return None
    fig = px.imshow(
        mat_df,
        text_auto=".2f",
        color_continuous_scale="Viridis",
        zmin=0.0,
        zmax=1.0,
        title=f"Centroid-Cosine-Distanz zwischen Akteuren – {dimension}",
    )
    return save_fig(fig, out_path)


def build_nss_ci_fig(nss_df: pd.DataFrame, out_path: Path) -> str | None:
    sub = nss_df[nss_df["group_level"] == "actor"].copy()
    if sub.empty:
        return None
    sub = sub.sort_values("nss")
    err_plus = sub["nss_ci_high"] - sub["nss"]
    err_minus = sub["nss"] - sub["nss_ci_low"]
    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=sub["nss"],
            y=sub["actor_id"],
            mode="markers",
            error_x=dict(type="data", symmetric=False, array=err_plus, arrayminus=err_minus),
            marker=dict(size=10),
            name="NSS (95-%-Cluster-Bootstrap-CI)",
        )
    )
    fig.add_vline(x=0.0, line_dash="dash", line_color="gray")
    fig.update_layout(
        title="Net Sentiment Score (pos − neg) pro Akteur mit 95-%-Cluster-Bootstrap-CI",
        xaxis_title="Net Sentiment Score (NSS, [-1, +1])",
        yaxis_title="Akteur",
        xaxis_range=[-1.05, 1.05],
    )
    return save_fig(fig, out_path)


def build_ablation_fig(ablation_csv: Path, out_path: Path) -> str | None:
    if not ablation_csv.exists():
        return None
    df = pd.read_csv(ablation_csv)
    ok_df = df[df["status"] == "ok"].copy()
    if ok_df.empty:
        return None
    fig = px.scatter(
        ok_df,
        x="noise_ratio",
        y="topic_diversity",
        size="n_clusters",
        color="method",
        hover_data=["run_id", "n_clusters", "noise_count", "dbcv_relative_validity"],
        title="BERTopic-Ablation vs. TF-IDF+NMF-Baseline: Noise-Anteil (−1) vs. Topic Diversity",
    )
    fig.update_layout(
        xaxis_title="Noise-Anteil (Cluster −1)",
        yaxis_title="Topic Diversity (Top 10)",
    )
    return save_fig(fig, out_path)


def open_components(artifacts_dir: Path) -> list[str]:
    """What is really still missing, read from the artifacts instead of a fixed text."""
    out: list[str] = []
    overview = artifacts_dir / "ingest" / "corpus_overview.csv"
    if overview.exists():
        o = pd.read_csv(overview)
        have = set(o.loc[o["posts_clean"] > 0, "actor_id"])
        missing = [a.display_name for a in ACTORS if a.actor_id not in have]
        if missing:
            out.append(f"- Akteure ohne Posts: {', '.join(missing)}.")
    if not (artifacts_dir / "comments" / "comments_clean_anon.csv").exists():
        out.append("- Kommentare: noch keine anonymisierten Kommentare (Stufe 00b).")
    for name, label in (("transcripts.csv", "Transkripte"), ("ocr_text.csv", "Texterkennung"), ("visual_tags.csv", "Bildmotive")):
        if not (artifacts_dir / "multimodal" / name).exists():
            out.append(f"- {label}: noch keine ausgewerteten Medien (Stufe 09).")
    coding = artifacts_dir / "coding_evaluation" / "run_manifest.json"
    res = json.loads(coding.read_text(encoding="utf-8"))["extra"]["results"] if coding.exists() else {}
    open_tasks = [t for t in ("dimension", "filter", "stance", "target") if res.get(t, {}).get("status") != "ok"]
    if open_tasks:
        out.append(f"- Human Coding ausstehend: {', '.join(open_tasks)} (Stufe 16).")
    return out or ["- Keine."]


def build_markdown_summary(
    *,
    artifacts_dir: Path,
    out_path: Path,
    generated_charts: list[str],
) -> None:
    lines: list[str] = [
        "# Automatisierter Ergebnisbericht (nur reale Pipeline-Outputs)",
        "",
        "> Hinweis: Sämtliche Kennzahlen stammen direkt aus den erzeugten Artefakten unter `artifacts/`. Fehlende Datenquellen/Pakete sind explizit gekennzeichnet.",
        "",
    ]

    audit_path = artifacts_dir / "ingest" / "exclusion_audit.json"
    if audit_path.exists():
        audit = json.loads(audit_path.read_text(encoding="utf-8"))
        lines.extend(
            [
                "## 1. Ingestion & Ausschluss-Audit",
                f"- Zeitfenster (UTC): `{audit['window_start_utc']}` bis `{audit['window_end_utc']}`",
                f"- Rohzeilen: `{audit['n_raw_rows']}` | Duplikate entfernt: `{audit['n_duplicates_removed']}` | Außerhalb Zeitfenster: `{audit['n_before_window'] + audit['n_after_window']}` | Kurzposts (`< {audit['min_text_chars']}` Zeichen): `{audit['n_excluded_short']}`",
                f"- Analysierte Posts (`posts_clean`): `{audit['n_posts_clean']}` | Protest-Keyword-Subset: `{audit['n_protest_keyword_posts']}` | Medien-Einträge: `{audit['n_media_items']}`",
                f"- Optionale Pakete verfügbar: `{audit['optional_packages_available']}`",
                "",
            ]
        )

    dist_path = artifacts_dir / "deductive" / "dimension_distribution_by_actor.csv"
    ded_manifest = artifacts_dir / "deductive" / "run_manifest.json"
    if ded_manifest.exists():
        dm = json.loads(ded_manifest.read_text(encoding="utf-8"))
        extra = dm.get("extra", {})
        kw = extra.get("keyword_baseline_comparison", {})
        lines.extend(
            [
                "## 2. Deduktive Klassifikation & Robustheit",
                f"- Baseline-Spezifikation: `{extra.get('baseline_percentile')}p`, `Δ = {extra.get('baseline_delta')}`, Scope: `{extra.get('threshold_scope')}`",
                f"- Verteilung: `{extra.get('dimension_counts')}`",
                f"- Keyword-Baseline vs. Embedding-Baseline: Cohen's κ = `{kw.get('cohen_kappa_vs_embedding_baseline')}`, ARI = `{kw.get('ari_vs_embedding_baseline')}`",
                "",
            ]
        )
    if dist_path.exists():
        d_df = pd.read_csv(dist_path)
        lines.append("### Anteile pro Akteur (inkl. `unclassified`)")
        lines.append("```text")
        lines.append(d_df.to_string(index=False))
        lines.append("```")
        lines.append("")

    ablation_csv = artifacts_dir / "ablation" / "grid_results.csv"
    if ablation_csv.exists():
        ab_df = pd.read_csv(ablation_csv)
        cols = [c for c in ["run_id", "method", "status", "n_clusters", "noise_count", "noise_ratio", "topic_diversity", "dbcv_relative_validity"] if c in ab_df.columns]
        lines.extend(
            [
                "## 3. Induktives Topic Modeling (BERTopic-Ablation & TF-IDF+NMF-Baseline)",
                ab_df[cols].to_string(index=False),
                "",
            ]
        )

    sent_manifest = artifacts_dir / "sentiment" / "run_manifest.json"
    if sent_manifest.exists():
        sm = json.loads(sent_manifest.read_text(encoding="utf-8")).get("extra", {})
        lines.extend(
            [
                "## 4. Affektive Ebene (Net Sentiment Score & Cluster-Bootstrap)",
                f"- Modell: `{sm.get('model_source')}` | Chunking: `{sm.get('max_tokens_per_chunk')}` Subword-Tokens (Stride `{sm.get('stride_tokens')}`)",
                f"- Gesamt-NSS (`pos − neg`): `{sm.get('overall_nss')}` | 95-%-Cluster-Bootstrap-CI: `{sm.get('overall_ci_95')}`",
                f"- Label-Verteilung: `{sm.get('sentiment_label_counts')}`",
                f"- Spearman-Korrelationen (NSS vs. Reaktionsquoten): `{sm.get('reaction_correlations')}`",
                "",
            ]
        )

    lines.extend(
        [
            "## 5. Erzeugte Visualisierungen",
            *[f"- `{c}`" for c in generated_charts],
            "",
            "## 6. Ausstehende Komponenten (Stand dieses Laufs)",
            *open_components(artifacts_dir),
            "",
        ]
    )
    out_path.write_text("\n".join(lines), encoding="utf-8")


def generate_report(
    *,
    artifacts_dir: Path,
    out_dir: Path,
    seed: int = DEFAULT_SEED,
) -> dict[str, Any]:
    set_global_seed(seed)
    out_dir.mkdir(parents=True, exist_ok=True)
    charts: list[str] = []

    sent_posts = artifacts_dir / "sentiment" / "sentiment_by_post.csv"
    ded_posts = artifacts_dir / "deductive" / "posts_classified.csv"
    posts_file = sent_posts if sent_posts.exists() else ded_posts

    if posts_file.exists():
        df = pd.read_csv(posts_file)
        if "dimension" in df.columns and "date_utc" in df.columns:
            charts.append(build_longitudinal_dimension_fig(df, out_dir / "fig1_dimensions_over_time.html"))
        emb_file = artifacts_dir / "embeddings" / "embeddings.npy"
        if emb_file.exists() and len(df) >= 4:
            emb = np.load(emb_file)
            if len(emb) == len(df):
                charts.append(build_umap_2d_fig(df, emb, out_dir / "fig2_umap_2d_explorative.html", seed=seed,
                                               cache_dir=artifacts_dir / "cache"))

    cos_dir = artifacts_dir / "deductive" / "cosine_distance_matrices"
    for dim in ("pluralism", "parliamentarism", "constitutionalism"):
        res = build_cosine_heatmap(cos_dir / f"cosine_dist_{dim}.csv", dim, out_dir / f"fig_heatmap_cosine_{dim}.html")
        if res:
            charts.append(res)

    nss_csv = artifacts_dir / "sentiment" / "sentiment_nss_bootstrap.csv"
    if nss_csv.exists():
        res = build_nss_ci_fig(pd.read_csv(nss_csv), out_dir / "fig6_nss_bootstrap_by_actor.html")
        if res:
            charts.append(res)

    ablation_csv = artifacts_dir / "ablation" / "grid_results.csv"
    if ablation_csv.exists():
        res = build_ablation_fig(ablation_csv, out_dir / "fig_ablation_noise_vs_diversity.html")
        if res:
            charts.append(res)

    summary_path = out_dir / "results_summary.md"
    build_markdown_summary(artifacts_dir=artifacts_dir, out_path=summary_path, generated_charts=charts)

    manifest = write_run_manifest(
        out_dir / "run_manifest.json",
        stage="visualize_report",
        seed=seed,
        input_files=[p for p in [posts_file, nss_csv, ablation_csv] if p.exists()],
        extra={"charts": charts, "summary_md": summary_path.as_posix()},
    )
    print(f"[report] Generated {len(charts)} interactive HTML charts and {summary_path}")
    return manifest


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Generate interactive HTML charts and grounded results summary.")
    parser.add_argument("--artifacts-dir", type=Path, default=Path("artifacts"))
    parser.add_argument("--out-dir", type=Path, default=Path("artifacts/report"))
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    generate_report(artifacts_dir=args.artifacts_dir, out_dir=args.out_dir, seed=args.seed)


if __name__ == "__main__":
    main()
