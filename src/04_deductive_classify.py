from __future__ import annotations

import argparse
import itertools
import math
import re
import sys
from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.metrics import adjusted_rand_score, cohen_kappa_score

_ROOT = Path(__file__).resolve().parent.parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from reproducibility import set_global_seed, write_run_manifest  # noqa: E402
from src.common import embed_cached, l2_normalize, match_form, tokenize_clean  # noqa: E402
from src.config import (  # noqa: E402
    BASELINE_DELTA,
    BASELINE_PERCENTILE,
    DEFAULT_DELTAS,
    DEFAULT_EMBEDDING_MODEL,
    DEFAULT_PERCENTILES,
    DEFAULT_PMI_TOP_K,
    DEFAULT_SEED,
    SEED_DICTIONARIES,
)

DIMENSIONS = tuple(SEED_DICTIONARIES.keys())


def build_dimension_seed_phrases() -> dict[str, list[str]]:
    return {dim: [t for terms in lang_map.values() for t in terms] for dim, lang_map in SEED_DICTIONARIES.items()}


def compute_seed_centroids_with_model(
    model_name: str,
    device: str = "cpu",
    batch_size: int = 32,
    cache_dir: Path | None = None,
) -> tuple[np.ndarray, dict[str, np.ndarray]]:
    """Encode seed terms with SentenceTransformer and compute L2-normalized centroids."""
    seed_phrases = build_dimension_seed_phrases()
    all_terms = [t for dim in DIMENSIONS for t in seed_phrases[dim]]
    all_emb, _ = embed_cached(all_terms, model_name, cache_dir=cache_dir, batch_size=batch_size, device=device)
    start = 0
    centroids: list[np.ndarray] = []
    term_embs_by_dim: dict[str, np.ndarray] = {}

    for dim in DIMENSIONS:
        emb = all_emb[start : start + len(seed_phrases[dim])]
        start += len(seed_phrases[dim])
        mean_vec = emb.mean(axis=0, keepdims=True)
        centroids.append(l2_normalize(mean_vec)[0])
        term_embs_by_dim[dim] = emb

    return np.vstack(centroids), term_embs_by_dim


def keyword_baseline_classify(texts: list[str]) -> list[str]:
    """Deterministic lexical baseline matching SEED_DICTIONARIES across DE/FR/IT."""
    compiled = {
        dim: [re.compile(r"\b" + re.escape(t) + r"\b", flags=re.IGNORECASE) for t in terms]
        for dim, terms in build_dimension_seed_phrases().items()
    }
    labels: list[str] = []
    for text in map(match_form, texts):
        counts = {dim: sum(1 for pat in pats if pat.search(text)) for dim, pats in compiled.items()}
        ordered = sorted(counts.items(), key=lambda kv: (-kv[1], kv[0]))
        if ordered[0][1] == 0 or (len(ordered) > 1 and ordered[0][1] == ordered[1][1]):
            labels.append("unclassified")
        else:
            labels.append(ordered[0][0])
    return labels


def classify_with_threshold(
    sim_matrix: np.ndarray,
    *,
    percentile: int,
    delta: float,
    lang_series: pd.Series | None = None,
    threshold_scope: str = "global",
) -> tuple[list[str], dict[str, Any]]:
    """Assign each post to the top dimension if sim >= p-threshold and margin >= delta."""
    rows = np.arange(len(sim_matrix))
    order = np.argsort(-sim_matrix, axis=1)
    top = order[:, 0]
    best = sim_matrix[rows, top]
    margin = best - sim_matrix[rows, order[:, 1]]

    overall = np.percentile(sim_matrix, percentile, axis=0)
    if threshold_scope == "language" and lang_series is not None:
        langs = lang_series.fillna("unknown").astype(str).to_numpy()
        masks = {str(lg): langs == lg for lg in sorted(set(langs))}
        # Fewer than five posts give no usable percentile.
        limits = {lg: np.percentile(sim_matrix[m], percentile, axis=0) if m.sum() >= 5 else overall for lg, m in masks.items()}
        per_doc = np.array([limits[lg] for lg in langs])
    else:
        limits = {"global": overall}
        per_doc = np.tile(overall, (len(rows), 1))

    ok = (best >= per_doc[rows, top].astype(sim_matrix.dtype)) & (margin >= delta)
    labels = [DIMENSIONS[t] if o else "unclassified" for t, o in zip(top, ok)]
    return labels, {lg: {dim: round(float(v[i]), 6) for i, dim in enumerate(DIMENSIONS)} for lg, v in limits.items()}


def compute_anisotropy_diagnostics(
    sim_matrix: np.ndarray,
    lang_series: pd.Series,
) -> list[dict[str, Any]]:
    langs = lang_series.fillna("unknown").astype(str)
    rows: list[dict[str, Any]] = []
    for lg, grp_idx in langs.groupby(langs).groups.items():
        idx = list(grp_idx)
        sub = sim_matrix[idx]
        for j, dim in enumerate(DIMENSIONS):
            vals = sub[:, j]
            rows.append(
                {
                    "lang_meta": str(lg),
                    "n_docs": len(idx),
                    "dimension": dim,
                    "mean_sim": round(float(vals.mean()), 6),
                    "std_sim": round(float(vals.std()), 6),
                    "p75_sim": round(float(np.percentile(vals, 75)), 6),
                }
            )
    return rows


def compute_pmi_table(
    df: pd.DataFrame,
    group_cols: list[str],
    *,
    min_word_count: int = 2,
    top_k: int = 70,
) -> pd.DataFrame:
    """Compute smoothed PMI(word, group) across clean multilingual tokens."""
    doc_tokens = [tokenize_clean(t) for t in df["text"].tolist()]
    global_counts: Counter[str] = Counter()
    group_word_counts: dict[tuple[str, ...], Counter[str]] = {}
    for toks, g_key in zip(doc_tokens, zip(*(df[c].astype(str) for c in group_cols))):
        global_counts.update(toks)
        group_word_counts.setdefault(g_key, Counter()).update(toks)
    total_tokens = sum(global_counts.values())

    if total_tokens == 0:
        return pd.DataFrame(columns=[*group_cols, "term", "pmi", "group_count", "global_count", "rank"])

    rows: list[dict[str, Any]] = []
    for g_key, g_counts in sorted(group_word_counts.items()):
        g_total = sum(g_counts.values())
        if g_total == 0:
            continue
        scored: list[tuple[str, float, int, int]] = []
        for word, wc in g_counts.items():
            gc = global_counts[word]
            if gc < min_word_count:
                continue
            p_wg = wc / total_tokens
            p_w = gc / total_tokens
            p_g = g_total / total_tokens
            pmi = math.log2(p_wg / (p_w * p_g)) if p_wg > 0 and p_w > 0 and p_g > 0 else 0.0
            scored.append((word, pmi, wc, gc))
        scored.sort(key=lambda x: (-x[1], -x[2], x[0]))
        for rank, (word, pmi, wc, gc) in enumerate(scored[:top_k], start=1):
            rec = {c: g_key[i] for i, c in enumerate(group_cols)}
            rec.update(
                {
                    "term": word,
                    "pmi": round(float(pmi), 6),
                    "group_count": int(wc),
                    "global_count": int(gc),
                    "rank": int(rank),
                }
            )
            rows.append(rec)

    return pd.DataFrame(rows)


def compute_pmi_robustness(
    pmi_df: pd.DataFrame,
    top_k_values: list[int],
) -> pd.DataFrame:
    """Compare Top-K PMI rankings pairwise via Spearman rho and Jaccard overlap."""
    if pmi_df.empty:
        return pd.DataFrame(
            columns=["dimension", "k_a", "k_b", "spearman_rho", "jaccard_overlap", "n_union_terms"]
        )

    rows: list[dict[str, Any]] = []
    for dim, grp in pmi_df.groupby("dimension", sort=True):
        score_map = dict(zip(grp["term"], grp["pmi"]))
        top_sets = {
            k: set(grp.sort_values("rank").head(k)["term"].tolist()) for k in top_k_values
        }
        for k_a, k_b in itertools.combinations(sorted(top_k_values), 2):
            set_a, set_b = top_sets[k_a], top_sets[k_b]
            union = sorted(set_a | set_b)
            inter = set_a & set_b
            jacc = float(len(inter) / len(union)) if union else 0.0
            if len(union) >= 2:
                # Compare PMI scores on union (missing from top-k set gets floor score 0.0 vs actual PMI)
                vec_a = [score_map[t] if t in set_a else min(score_map.values()) - 1.0 for t in union]
                vec_b = [score_map[t] if t in set_b else min(score_map.values()) - 1.0 for t in union]
                rho_val = spearmanr(vec_a, vec_b).statistic
                rho = round(float(rho_val), 6) if rho_val is not None and np.isfinite(rho_val) else None
            else:
                rho = None
            rows.append(
                {
                    "dimension": str(dim),
                    "k_a": int(k_a),
                    "k_b": int(k_b),
                    "spearman_rho": rho,
                    "jaccard_overlap": round(jacc, 6),
                    "n_union_terms": len(union),
                }
            )
    return pd.DataFrame(rows)


def compute_actor_distance_and_jaccard(
    df: pd.DataFrame,
    embeddings: np.ndarray,
    *,
    cosine_out_dir: Path,
    jaccard_out_dir: Path,
    min_docs_per_actor: int = 2,
    vocab_top_k: int = 50,
) -> dict[str, Any]:
    """Compute centroid Cosine distance and vocabulary Jaccard overlap matrices per dimension."""
    cosine_out_dir.mkdir(parents=True, exist_ok=True)
    jaccard_out_dir.mkdir(parents=True, exist_ok=True)
    summary: dict[str, Any] = {}

    for dim in DIMENSIONS:
        mask_dim = (df["dimension"] == dim).to_numpy()
        sub_df = df[mask_dim]
        sub_emb = embeddings[mask_dim]

        actor_centroids: dict[str, np.ndarray] = {}
        actor_vocabs: dict[str, set[str]] = {}
        for actor_id, grp in sub_df.groupby("actor_id", sort=True):
            if len(grp) < min_docs_per_actor:
                continue
            local_pos = sub_df.index.get_indexer(grp.index)
            centroid = l2_normalize(sub_emb[local_pos].mean(axis=0, keepdims=True))[0]
            actor_centroids[str(actor_id)] = centroid

            counter: Counter[str] = Counter()
            for t in grp["text"].tolist():
                counter.update(tokenize_clean(t))
            top_terms = {w for w, _ in counter.most_common(vocab_top_k)}
            actor_vocabs[str(actor_id)] = top_terms

        actors = sorted(actor_centroids.keys())
        if not actors:
            summary[dim] = {"n_actors": 0, "mean_pairwise_cosine_dist": None}
            pd.DataFrame().to_csv(cosine_out_dir / f"cosine_dist_{dim}.csv")
            pd.DataFrame().to_csv(jaccard_out_dir / f"jaccard_{dim}.csv")
            continue

        cos_mat = np.zeros((len(actors), len(actors)), dtype=float)
        jac_mat = np.zeros((len(actors), len(actors)), dtype=float)
        off_diag_cos: list[float] = []
        off_diag_jac: list[float] = []

        for i, a in enumerate(actors):
            for j, b in enumerate(actors):
                c_dist = float(1.0 - np.clip(np.dot(actor_centroids[a], actor_centroids[b]), -1.0, 1.0))
                cos_mat[i, j] = round(c_dist, 6)
                va, vb = actor_vocabs[a], actor_vocabs[b]
                union = va | vb
                j_ov = float(len(va & vb) / len(union)) if union else 0.0
                jac_mat[i, j] = round(j_ov, 6)
                if i < j:
                    off_diag_cos.append(c_dist)
                    off_diag_jac.append(j_ov)

        pd.DataFrame(cos_mat, index=actors, columns=actors).to_csv(
            cosine_out_dir / f"cosine_dist_{dim}.csv", encoding="utf-8"
        )
        pd.DataFrame(jac_mat, index=actors, columns=actors).to_csv(
            jaccard_out_dir / f"jaccard_{dim}.csv", encoding="utf-8"
        )
        summary[dim] = {
            "n_actors": len(actors),
            "n_pairs": len(off_diag_cos),
            "mean_pairwise_cosine_dist": round(float(np.mean(off_diag_cos)), 6) if off_diag_cos else None,
            "mean_pairwise_jaccard": round(float(np.mean(off_diag_jac)), 6) if off_diag_jac else None,
        }
    return summary


def export_expanded_terms(
    df: pd.DataFrame,
    embeddings: np.ndarray,
    centroids: np.ndarray,
    out_path: Path,
    *,
    top_terms_per_dim: int = 30,
) -> None:
    """Export corpus-grounded top representative terms associated with high-similarity posts."""
    rows: list[dict[str, Any]] = []
    for j, dim in enumerate(DIMENSIONS):
        sims = embeddings @ centroids[j]
        top_thresh = np.percentile(sims, 75)
        hi_mask = sims >= top_thresh
        lo_mask = ~hi_mask

        hi_counts: Counter[str] = Counter()
        lo_counts: Counter[str] = Counter()
        for t in df.loc[hi_mask, "text"].tolist():
            hi_counts.update(tokenize_clean(t))
        for t in df.loc[lo_mask, "text"].tolist():
            lo_counts.update(tokenize_clean(t))

        hi_total = max(1, sum(hi_counts.values()))
        lo_total = max(1, sum(lo_counts.values()))
        vocab = sorted(w for w, c in hi_counts.items() if c >= 2)
        scored: list[tuple[str, float, int]] = []
        for w in vocab:
            # Smoothed log-odds-like enrichment score in top-25% dimension posts
            p_hi = (hi_counts[w] + 0.5) / (hi_total + len(vocab))
            p_lo = (lo_counts[w] + 0.5) / (lo_total + len(vocab))
            score = math.log2(p_hi / p_lo)
            scored.append((w, score, hi_counts[w]))

        scored.sort(key=lambda x: (-x[1], -x[2], x[0]))
        for rank, (w, score, cnt) in enumerate(scored[:top_terms_per_dim], start=1):
            rows.append(
                {
                    "dimension": dim,
                    "rank": rank,
                    "term": w,
                    "log2_enrichment": round(float(score), 6),
                    "count_in_top_quartile": int(cnt),
                }
            )
    pd.DataFrame(rows).to_csv(out_path, index=False, encoding="utf-8")


def create_human_validation_sample(
    df: pd.DataFrame,
    out_dir: Path,
    *,
    sample_per_actor: int = 20,
    min_per_dimension: int = 5,
    seed: int = DEFAULT_SEED,
) -> dict[str, Any]:
    """Create a double-blind stratified sample (blind sheet + separate key).

    Random posts per actor, then topped up so that every actor x predicted dimension has at least
    `min_per_dimension` posts. The key holds the size of each stratum: stage 16 needs it to undo
    the oversampling of rare dimensions.
    """
    from src.common import assert_not_coded

    assert_not_coded(out_dir / "human_validation_sample.csv", ("human_label", "coder_notes"))
    rng = np.random.default_rng(seed)
    chosen_indices: list[int] = []
    for _actor_id, grp in df.groupby("actor_id", sort=True):
        idxs = grp.index.to_numpy()
        take = min(sample_per_actor, len(idxs))
        picked = rng.choice(idxs, size=take, replace=False)
        chosen_indices.extend(int(i) for i in picked)
    n_random = len(chosen_indices)
    stratum = df["actor_id"].astype(str) + "|" + df["dimension"].astype(str)
    for _name, grp in df.groupby(stratum, sort=True):
        rest = grp.index.difference(chosen_indices).to_numpy()
        need = min(min_per_dimension - (len(grp) - len(rest)), len(rest))
        if need > 0:
            chosen_indices.extend(int(i) for i in rng.choice(rest, size=need, replace=False))

    rng.shuffle(chosen_indices)
    sample_df = df.assign(stratum=stratum, stratum_population=stratum.map(stratum.value_counts()))
    sample_df = sample_df.loc[chosen_indices].reset_index(drop=True)
    sample_df["sample_id"] = [f"HV_{i+1:04d}" for i in range(len(sample_df))]

    # Actor, country, date and post ID stay in the key file so coders are blind to the source.
    blind_cols = ["sample_id", "lang_meta", "text"]
    blind_df = sample_df[[c for c in blind_cols if c in sample_df.columns]].copy()
    blind_df["human_label"] = ""
    blind_df["coder_notes"] = ""

    key_cols = [
        "sample_id", "true_post_id", "actor_id", "country", "lang_meta", "date_utc",
        "dimension", "keyword_dimension", "top1_sim", "margin", "stratum", "stratum_population",
    ]
    key_df = sample_df[[c for c in key_cols if c in sample_df.columns]].copy()

    blind_path = out_dir / "human_validation_sample.csv"
    key_path = out_dir / "human_validation_key.csv"
    blind_df.to_csv(blind_path, index=False, encoding="utf-8")
    key_df.to_csv(key_path, index=False, encoding="utf-8")
    return {
        "n_sampled": len(sample_df), "n_random": n_random, "n_topped_up": len(sample_df) - n_random,
        "sample_per_actor_target": int(sample_per_actor), "min_per_dimension": int(min_per_dimension),
        "n_by_dimension": sample_df["dimension"].value_counts().to_dict(),
    }


def run_deductive_pipeline(
    *,
    posts_path: Path,
    embeddings_path: Path,
    out_dir: Path,
    model_name: str = DEFAULT_EMBEDDING_MODEL,
    seed_centroids_path: Path | None = None,
    threshold_scope: str = "global",
    percentiles: list[int] | None = None,
    deltas: list[float] | None = None,
    pmi_top_k: list[int] | None = None,
    sample_per_actor: int = 20,
    min_per_dimension: int = 5,
    seed: int = DEFAULT_SEED,
    device: str = "cpu",
) -> dict[str, Any]:
    set_global_seed(seed)
    out_dir.mkdir(parents=True, exist_ok=True)

    pct_grid = percentiles or DEFAULT_PERCENTILES
    delta_grid = deltas or DEFAULT_DELTAS
    pmi_ks = pmi_top_k or DEFAULT_PMI_TOP_K

    df = pd.read_csv(posts_path, dtype={"true_post_id": str})
    embeddings = l2_normalize(np.load(embeddings_path))
    if len(df) != embeddings.shape[0]:
        raise ValueError(f"Row mismatch: {len(df)} posts vs {embeddings.shape[0]} embeddings.")
    if len(df) == 0:
        raise ValueError("Input posts dataset is empty.")

    if seed_centroids_path is not None:
        centroids = l2_normalize(np.load(seed_centroids_path))
        if centroids.shape != (len(DIMENSIONS), embeddings.shape[1]):
            raise ValueError(
                f"Expected seed centroids shape {(len(DIMENSIONS), embeddings.shape[1])}, got {centroids.shape}"
            )
        centroid_source = seed_centroids_path.as_posix()
    else:
        centroids, _ = compute_seed_centroids_with_model(model_name, device=device, cache_dir=out_dir.parent / "cache")
        centroid_source = model_name

    # Cosine similarity matrix: (n_docs, 3)
    sim_matrix = embeddings @ centroids.T
    sorted_idx = np.argsort(-sim_matrix, axis=1)
    top1_sim = sim_matrix[np.arange(len(df)), sorted_idx[:, 0]]
    top2_sim = sim_matrix[np.arange(len(df)), sorted_idx[:, 1]]
    margins = top1_sim - top2_sim

    lang_col = df["lang_meta"] if "lang_meta" in df.columns else pd.Series("unknown", index=df.index)
    anisotropy_rows = compute_anisotropy_diagnostics(sim_matrix, lang_col)
    pd.DataFrame(anisotropy_rows).to_csv(out_dir / "embedding_anisotropy_by_lang.csv", index=False, encoding="utf-8")

    # Baseline classification (75p, delta=0.05)
    baseline_labels, baseline_thresholds = classify_with_threshold(
        sim_matrix,
        percentile=BASELINE_PERCENTILE,
        delta=BASELINE_DELTA,
        lang_series=lang_col,
        threshold_scope=threshold_scope,
    )
    kw_labels = keyword_baseline_classify(df["text"].fillna("").astype(str).tolist())

    for j, dim in enumerate(DIMENSIONS):
        df[f"sim_{dim}"] = np.round(sim_matrix[:, j], 6)
    df["top1_sim"] = np.round(top1_sim, 6)
    df["margin"] = np.round(margins, 6)
    df["dimension"] = baseline_labels
    df["keyword_dimension"] = kw_labels

    # Robustness grid vs baseline (Cohen's kappa & ARI)
    rob_rows: list[dict[str, Any]] = []
    for p, d in itertools.product(pct_grid, delta_grid):
        labels_pd, _ = classify_with_threshold(
            sim_matrix,
            percentile=p,
            delta=d,
            lang_series=lang_col,
            threshold_scope=threshold_scope,
        )
        kappa = cohen_kappa_score(baseline_labels, labels_pd)
        ari = adjusted_rand_score(baseline_labels, labels_pd)
        unclass_n = sum(1 for lbl in labels_pd if lbl == "unclassified")
        rob_rows.append(
            {
                "percentile": int(p),
                "delta": float(d),
                "threshold_scope": threshold_scope,
                "is_baseline": bool(p == BASELINE_PERCENTILE and abs(d - BASELINE_DELTA) < 1e-9),
                "cohen_kappa_vs_baseline": round(float(kappa), 6) if np.isfinite(kappa) else None,
                "ari_vs_baseline": round(float(ari), 6),
                "unclassified_count": int(unclass_n),
                "unclassified_ratio": round(float(unclass_n / len(df)), 6),
            }
        )

    # Compare pure keyword baseline against embedding baseline
    kw_kappa = cohen_kappa_score(baseline_labels, kw_labels)
    kw_ari = adjusted_rand_score(baseline_labels, kw_labels)
    kw_unclass = sum(1 for lbl in kw_labels if lbl == "unclassified")
    kw_comparison = {
        "cohen_kappa_vs_embedding_baseline": round(float(kw_kappa), 6) if np.isfinite(kw_kappa) else None,
        "ari_vs_embedding_baseline": round(float(kw_ari), 6),
        "keyword_unclassified_count": int(kw_unclass),
        "keyword_unclassified_ratio": round(float(kw_unclass / len(df)), 6),
    }

    # Dimension distribution by actor (normalized shares incl. unclassified)
    dist_rows: list[dict[str, Any]] = []
    all_cats = [*DIMENSIONS, "unclassified"]
    for actor_id, grp in df.groupby("actor_id", sort=True):
        n_tot = len(grp)
        counts = grp["dimension"].value_counts().to_dict()
        rec: dict[str, Any] = {
            "actor_id": str(actor_id),
            "country": str(grp["country"].iloc[0]) if "country" in grp.columns else "UNK",
            "n_posts": int(n_tot),
        }
        for cat in all_cats:
            c = int(counts.get(cat, 0))
            rec[f"count_{cat}"] = c
            rec[f"share_{cat}"] = round(float(c / n_tot), 6) if n_tot else 0.0
        dist_rows.append(rec)

    # Structural similarity: PMI + robustness + Cosine distance + Jaccard overlap
    max_k = max(pmi_ks)
    pmi_dim_df = compute_pmi_table(df, ["dimension"], min_word_count=2, top_k=max_k)
    pmi_actor_df = compute_pmi_table(df, ["actor_id", "dimension"], min_word_count=2, top_k=50)
    pmi_rob_df = compute_pmi_robustness(pmi_dim_df, pmi_ks)

    sim_summary = compute_actor_distance_and_jaccard(
        df,
        embeddings,
        cosine_out_dir=out_dir / "cosine_distance_matrices",
        jaccard_out_dir=out_dir / "jaccard_overlap_matrices",
    )

    # Export tables
    classified_path = out_dir / "posts_classified.csv"
    rob_path = out_dir / "robustness_classification.csv"
    dist_path = out_dir / "dimension_distribution_by_actor.csv"
    pmi_dim_path = out_dir / "pmi_salience_by_dimension.csv"
    pmi_actor_path = out_dir / "pmi_salience_by_actor.csv"
    pmi_rob_path = out_dir / "robustness_pmi.csv"
    expanded_path = out_dir / "expanded_terms.csv"
    manifest_path = out_dir / "run_manifest.json"

    df.to_csv(classified_path, index=False, encoding="utf-8")
    pd.DataFrame(rob_rows).to_csv(rob_path, index=False, encoding="utf-8")
    pd.DataFrame(dist_rows).to_csv(dist_path, index=False, encoding="utf-8")
    pmi_dim_df.to_csv(pmi_dim_path, index=False, encoding="utf-8")
    pmi_actor_df.to_csv(pmi_actor_path, index=False, encoding="utf-8")
    pmi_rob_df.to_csv(pmi_rob_path, index=False, encoding="utf-8")
    export_expanded_terms(df, embeddings, centroids, expanded_path)

    hv_info = create_human_validation_sample(
        df, out_dir, sample_per_actor=sample_per_actor, min_per_dimension=min_per_dimension, seed=seed
    )

    input_files = [posts_path, embeddings_path]
    if seed_centroids_path is not None:
        input_files.append(seed_centroids_path)

    manifest = write_run_manifest(
        manifest_path,
        stage="deductive_classify",
        seed=seed,
        input_files=input_files,
        extra={
            "centroid_source": centroid_source,
            "threshold_scope": threshold_scope,
            "baseline_percentile": BASELINE_PERCENTILE,
            "baseline_delta": BASELINE_DELTA,
            "baseline_thresholds": baseline_thresholds,
            "dimension_counts": df["dimension"].value_counts().to_dict(),
            "keyword_baseline_comparison": kw_comparison,
            "similarity_summary": sim_summary,
            "human_validation": hv_info,
            "outputs": {
                "posts_classified": classified_path.as_posix(),
                "robustness_classification": rob_path.as_posix(),
                "dimension_distribution_by_actor": dist_path.as_posix(),
                "pmi_salience_by_actor": pmi_actor_path.as_posix(),
                "robustness_pmi": pmi_rob_path.as_posix(),
                "expanded_terms": expanded_path.as_posix(),
            },
        },
    )
    print(
        f"[deductive] n={len(df)} scope={threshold_scope} "
        f"counts={df['dimension'].value_counts().to_dict()} "
        f"kw_kappa={kw_comparison['cohen_kappa_vs_embedding_baseline']}"
    )
    return manifest


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Deductive classification, robustness, PMI, and similarity analysis.")
    parser.add_argument("--posts", type=Path, default=Path("artifacts/ingest/posts_clean.csv"))
    parser.add_argument("--embeddings", type=Path, default=Path("artifacts/embeddings/embeddings.npy"))
    parser.add_argument("--out-dir", type=Path, default=Path("artifacts/deductive"))
    parser.add_argument("--model", type=str, default=DEFAULT_EMBEDDING_MODEL)
    parser.add_argument("--seed-centroids", type=Path, default=None, help="Optional precomputed (3, D) .npy centroids")
    parser.add_argument("--threshold-scope", choices=["global", "language"], default="global")
    parser.add_argument("--percentiles", type=int, nargs="+", default=DEFAULT_PERCENTILES)
    parser.add_argument("--deltas", type=float, nargs="+", default=DEFAULT_DELTAS)
    parser.add_argument("--pmi-top-k", type=int, nargs="+", default=DEFAULT_PMI_TOP_K)
    parser.add_argument("--sample-per-actor", type=int, default=20)
    parser.add_argument("--min-per-dimension", type=int, default=5, help="Coding sample: at least this many posts per actor and dimension")
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    parser.add_argument("--device", type=str, default="cpu")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    run_deductive_pipeline(
        posts_path=args.posts,
        embeddings_path=args.embeddings,
        out_dir=args.out_dir,
        model_name=args.model,
        seed_centroids_path=args.seed_centroids,
        threshold_scope=args.threshold_scope,
        percentiles=args.percentiles,
        deltas=args.deltas,
        pmi_top_k=args.pmi_top_k,
        sample_per_actor=args.sample_per_actor,
        min_per_dimension=args.min_per_dimension,
        seed=args.seed,
        device=args.device,
    )


if __name__ == "__main__":
    main()
