"""Final topic models with pre-specified model selection, seed stability and NMF baseline.

Corpora: all posts, protest subset (strict and broad) and, once available, comments.
Selection rule (fixed in advance, see select_config): highest DBCV among configurations with
at least `min_topics` topics and at most `max_noise` noise.
"""
from __future__ import annotations

import argparse
import itertools
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

_ROOT = Path(__file__).resolve().parent.parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from reproducibility import set_global_seed, write_run_manifest  # noqa: E402
from src.common import (  # noqa: E402
    PrecomputedReduction,
    l2_normalize,
    load_analysis_frame,
    load_stage,
    read_table,
    save_fig,
    save_table,
    tokenize,
)
from src.config import DEFAULT_EMBEDDING_MODEL, DEFAULT_SEED, MODEL_REVISIONS  # noqa: E402

MIN_DOCS = 30


def param_grid(n_docs: int) -> list[dict[str, int]]:
    """Grid scaled to corpus size; small subsets need smaller clusters."""
    if n_docs >= 300:
        nn, nc, mcs, ms = [10, 15, 30], [5, 10], [10, 20], [5, 10]
    else:
        nn, nc, mcs, ms = [5, 10], [5], [4, 6], [2, 4]
    keys = ("n_neighbors", "n_components", "min_cluster_size", "min_samples")
    return [dict(zip(keys, v)) for v in itertools.product(nn, nc, mcs, ms)]


def build_cluster_models(params: dict[str, int], seed: int, n_docs: int):
    from hdbscan import HDBSCAN
    from umap import UMAP

    umap_model = UMAP(
        n_neighbors=min(params["n_neighbors"], n_docs - 1),
        n_components=min(params["n_components"], max(2, n_docs - 2)),
        min_dist=0.0,
        metric="cosine",
        random_state=seed,
        n_jobs=1,
    )
    hdb = HDBSCAN(
        min_cluster_size=params["min_cluster_size"],
        min_samples=params["min_samples"],
        metric="euclidean",
        cluster_selection_method="eom",
        gen_min_span_tree=True,
    )
    return umap_model, hdb


def reduce_once(emb: np.ndarray, params: dict[str, int], seed: int, cache: dict[tuple, np.ndarray] | None = None) -> np.ndarray:
    """UMAP projection; configurations that differ only in HDBSCAN settings share it."""
    key = (params["n_neighbors"], params["n_components"], seed)
    cache = {} if cache is None else cache
    if key not in cache:
        set_global_seed(seed)
        cache[key] = np.asarray(build_cluster_models(params, seed, len(emb))[0].fit_transform(emb))
    return cache[key]


def cluster_once(
    emb: np.ndarray, params: dict[str, int], seed: int, cache: dict[tuple, np.ndarray] | None = None
) -> tuple[np.ndarray, float | None]:
    reduced = reduce_once(emb, params, seed, cache)
    _, hdb = build_cluster_models(params, seed, len(emb))
    labels = hdb.fit_predict(np.asarray(reduced, dtype=np.float64))
    dbcv = getattr(hdb, "relative_validity_", None) if (labels >= 0).any() else None
    return labels, float(dbcv) if dbcv is not None and np.isfinite(dbcv) else None


def select_config(grid: pd.DataFrame, *, min_topics: int = 3, max_noise: float = 0.35) -> tuple[int, str]:
    """Return the row index of the selected configuration and which rule applied."""
    valid = grid[grid["dbcv"].notna()]
    ok = valid[(valid["n_topics"] >= min_topics) & (valid["noise_ratio"] <= max_noise)]
    if len(ok):
        best = ok.sort_values(["dbcv", "noise_ratio"], ascending=[False, True]).index[0]
        return int(best), "max_dbcv_within_constraints"
    if len(valid):
        best = valid.sort_values(["dbcv", "noise_ratio"], ascending=[False, True]).index[0]
        return int(best), "fallback_max_dbcv_constraints_not_met"
    return int(grid.index[0]), "fallback_no_valid_dbcv"


def npmi_coherence(topic_words: list[list[str]], docs: list[list[str]]) -> float | None:
    """Mean document-level NPMI over all word pairs of a topic, averaged over topics."""
    n = len(docs)
    pos = {w: i for i, w in enumerate(sorted({w for ws in topic_words for w in ws if w}))}
    present = np.zeros((n, len(pos)), dtype=np.float32)
    for i, d in enumerate(docs):
        present[i, [pos[w] for w in set(d) if w in pos]] = 1
    joint = (present.T @ present).astype(float) / max(n, 1)  # Diagonal = share of documents with the word.
    scores: list[float] = []
    for words in topic_words:
        vals: list[float] = []
        for a, b in itertools.combinations([w for w in words if w], 2):
            pa, pb, pab = joint[pos[a], pos[a]], joint[pos[b], pos[b]], joint[pos[a], pos[b]]
            if pa == 0 or pb == 0:
                continue
            if pab == 0:
                vals.append(-1.0)
            elif pab == 1.0:
                vals.append(1.0)
            else:
                vals.append(float(np.log(pab / (pa * pb)) / -np.log(pab)))
        if vals:
            scores.append(float(np.mean(vals)))
    return round(float(np.mean(scores)), 4) if scores else None


def nmf_baseline(tokens: list[list[str]], n_topics: int, seed: int) -> list[list[str]]:
    from sklearn.decomposition import NMF
    from sklearn.feature_extraction.text import TfidfVectorizer

    vec = TfidfVectorizer(analyzer=lambda d: d, max_features=5000, min_df=2)
    x = vec.fit_transform(tokens)
    k = max(1, min(n_topics, *x.shape))
    model = NMF(n_components=k, init="nndsvda", random_state=seed, max_iter=600).fit(x)
    names = vec.get_feature_names_out()
    return [[str(names[i]) for i in np.argsort(row)[::-1][:10]] for row in model.components_]


def fit_topics(
    df: pd.DataFrame,
    emb: np.ndarray,
    *,
    corpus: str,
    out_dir: Path,
    seed: int = DEFAULT_SEED,
    n_stability_seeds: int = 5,
    keybert_model: Any = None,
) -> dict[str, Any]:
    """Grid -> selection -> final BERTopic -> stability and descriptive tables."""
    from bertopic import BERTopic
    from bertopic.vectorizers import ClassTfidfTransformer
    from sklearn.feature_extraction.text import CountVectorizer
    from sklearn.metrics import adjusted_rand_score

    n = len(df)
    if n < MIN_DOCS:
        return {"status": "skipped_too_few_documents", "n_docs": n, "min_docs": MIN_DOCS}
    df = df.reset_index(drop=True)
    tokens = [tokenize(t) for t in df["text"]]
    diversity = load_stage("03_bertopic_ablation").compute_topic_diversity

    umaps: dict[tuple, np.ndarray] = {}
    grid_rows = []
    for params in param_grid(n):
        labels, dbcv = cluster_once(emb, params, seed, umaps)
        noise = int((labels == -1).sum())
        grid_rows.append({**params, "n_topics": len(set(labels) - {-1}), "noise_count": noise,
                          "noise_ratio": round(noise / n, 4), "dbcv": dbcv})
    grid = pd.DataFrame(grid_rows)
    best, rule = select_config(grid)
    grid["selected"] = grid.index == best
    save_table(grid, out_dir / f"grid_{corpus}.csv")
    params = {k: int(grid.loc[best, k]) for k in ("n_neighbors", "n_components", "min_cluster_size", "min_samples")}

    set_global_seed(seed)
    umap_model, hdb = PrecomputedReduction(reduce_once(emb, params, seed, umaps)), build_cluster_models(params, seed, n)[1]
    representation = None
    if keybert_model is not None:
        from bertopic.representation import KeyBERTInspired

        representation = {"KeyBERT": KeyBERTInspired(random_state=seed)}
    model = BERTopic(
        embedding_model=keybert_model,
        umap_model=umap_model,
        hdbscan_model=hdb,
        vectorizer_model=CountVectorizer(tokenizer=tokenize, token_pattern=None, lowercase=False),
        ctfidf_model=ClassTfidfTransformer(reduce_frequent_words=True),
        representation_model=representation,
        top_n_words=10,
        verbose=False,
    )
    topics, _ = model.fit_transform(df["text"].tolist(), embeddings=emb)
    topics = np.asarray(topics, dtype=int)
    ids = sorted(set(topics.tolist()) - {-1})
    words = {t: [w for w, _ in (model.get_topic(t) or []) if w] for t in [-1, *ids] if (topics == t).any()}

    # Stability: agreement of the clustering across UMAP seeds, incl. the noise label.
    runs = [cluster_once(emb, params, seed + i, umaps)[0] for i in range(n_stability_seeds)]
    aris = [adjusted_rand_score(a, b) for a, b in itertools.combinations(runs, 2)]

    kb = model.topic_aspects_.get("KeyBERT", {}) if representation else {}
    summary = []
    for t, w in words.items():
        mask = topics == t
        summary.append({
            "topic": t,
            "is_noise": t == -1,
            "n_docs": int(mask.sum()),
            "share": round(float(mask.mean()), 4),
            "top_words_ctfidf": ", ".join(w[:10]),
            "top_words_keybert": ", ".join(x for x, _ in kb.get(t, []) if x),
            "n_actors": int(df.loc[mask, "actor_id"].nunique()),
            "mean_chars": round(float(df.loc[mask, "text"].str.len().mean()), 1),
        })
    save_table(pd.DataFrame(summary), out_dir / f"topic_summary_{corpus}.csv", latex=True)

    id_cols = [c for c in ("true_post_id", "true_comment_id", "actor_id", "country", "date_utc") if c in df.columns]
    docs = df[id_cols].copy()
    docs["topic"] = topics
    save_table(docs, out_dir / f"doc_topics_{corpus}.csv")

    # Shares are normalised within actor/country because posting volumes differ strongly.
    charts = []
    for col, name in (("actor_id", "account"), ("country", "country")):
        tab = pd.crosstab(docs[col], docs["topic"])
        share = tab.div(tab.sum(axis=1), axis=0)
        long = tab.stack().rename("n_docs").reset_index()
        long["share_within_group"] = share.stack().round(4).to_numpy()
        save_table(long, out_dir / f"topics_by_{name}_{corpus}.csv")
        import plotly.express as px

        long["Topic"] = long["topic"].map(lambda t: "Noise (-1)" if t == -1 else f"{t}: " + ", ".join(words[t][:3]))
        fig = px.bar(long, x=col, y="share_within_group", color="Topic",
                     title=f"Topics nach {col} ({corpus}, n={n}), Anteile je Gruppe")
        fig.update_layout(yaxis_title="Anteil", xaxis_title="")
        charts.append(save_fig(fig, out_dir / f"topics_by_{name}_{corpus}.html"))
    week = pd.to_datetime(docs["date_utc"], errors="coerce").dt.to_period("W").dt.start_time.dt.strftime("%Y-%m-%d")
    over_time = docs.assign(week=week).groupby(["week", "topic"]).size().rename("n_docs").reset_index()
    over_time["share_within_week"] = (over_time["n_docs"] / over_time.groupby("week")["n_docs"].transform("sum")).round(4)
    save_table(over_time, out_dir / f"topics_over_time_{corpus}.csv")
    if docs["actor_id"].nunique() > 1 and ids:
        per_class = model.topics_per_class(df["text"].tolist(), classes=df["actor_id"].astype(str).tolist())
        per_class = per_class.sort_values(["Class", "Topic"], ignore_index=True)  # BERTopic returns a random order.
        save_table(per_class, out_dir / f"topics_per_class_words_{corpus}.csv")

    topic_words = [words[t][:10] for t in ids]
    base = nmf_baseline(tokens, max(2, len(ids)), seed)
    noise = topics == -1
    return {
        "status": "ok",
        "n_docs": n,
        "params": params,
        "selection_rule": rule,
        "n_topics": len(ids),
        "noise_count": int(noise.sum()),
        "noise_ratio": round(float(noise.mean()), 4),
        "noise_mean_chars": round(float(df.loc[noise, "text"].str.len().mean()), 1) if noise.any() else None,
        "non_noise_mean_chars": round(float(df.loc[~noise, "text"].str.len().mean()), 1) if (~noise).any() else None,
        "topic_diversity": round(diversity(topic_words), 4),
        "npmi_coherence": npmi_coherence(topic_words, tokens),
        "dbcv": grid.loc[best, "dbcv"],
        "stability_mean_ari": round(float(np.mean(aris)), 4) if aris else None,
        "stability_min_ari": round(float(np.min(aris)), 4) if aris else None,
        "n_stability_seeds": n_stability_seeds,
        "baseline_nmf_topic_diversity": round(diversity(base), 4),
        "baseline_nmf_npmi_coherence": npmi_coherence(base, tokens),
        "charts": charts,
    }


def run(
    *,
    artifacts: Path,
    out_dir: Path,
    corpora: list[str],
    use_keybert: bool = True,
    seed: int = DEFAULT_SEED,
) -> dict[str, Any]:
    set_global_seed(seed)
    kb_model = None
    if use_keybert:
        from sentence_transformers import SentenceTransformer

        kb_model = SentenceTransformer(DEFAULT_EMBEDDING_MODEL, revision=MODEL_REVISIONS[DEFAULT_EMBEDDING_MODEL], device="cpu")

    results: dict[str, Any] = {}
    inputs: list[Path] = []
    if any(c != "comments" for c in corpora):
        df, emb = load_analysis_frame(artifacts)
        inputs.append(artifacts / "embeddings" / "embeddings.npy")
        masks = {
            "all_posts": np.ones(len(df), dtype=bool),
            "protest_only": df["is_youth_protest_strict"].to_numpy(),
            "protest_broad": df["is_youth_protest_broad"].to_numpy(),
        }
        for name in [c for c in corpora if c in masks]:
            m = masks[name]
            results[name] = fit_topics(df[m], emb[m], corpus=name, out_dir=out_dir, seed=seed, keybert_model=kb_model)
            print(f"[topics] {name}: {results[name].get('n_topics')} Topics, Noise {results[name].get('noise_ratio')}, "
                  f"Status {results[name]['status']}")
    if "comments" in corpora:
        cdir = artifacts / "comments_analysis"
        if (cdir / "comments_scored.csv").exists():
            cdf = read_table(cdir / "comments_scored.csv")
            cemb = l2_normalize(np.load(cdir / "comment_embeddings.npy"))
            inputs.append(cdir / "comments_scored.csv")
            results["comments"] = fit_topics(cdf, cemb, corpus="comments", out_dir=out_dir, seed=seed, keybert_model=kb_model)
        else:
            results["comments"] = {"status": "pending_no_comments"}
    return write_run_manifest(out_dir / "run_manifest.json", stage="topic_models", seed=seed,
                              input_files=inputs, extra={"results": results})


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--artifacts-dir", type=Path, default=Path("artifacts"))
    p.add_argument("--out-dir", type=Path, default=None)
    p.add_argument("--corpora", nargs="+", default=["all_posts", "protest_only", "protest_broad", "comments"],
                   choices=["all_posts", "protest_only", "protest_broad", "comments"])
    p.add_argument("--no-keybert", action="store_true")
    p.add_argument("--seed", type=int, default=DEFAULT_SEED)
    a = p.parse_args()
    run(artifacts=a.artifacts_dir, out_dir=a.out_dir or a.artifacts_dir / "topics", corpora=a.corpora,
        use_keybert=not a.no_keybert, seed=a.seed)


if __name__ == "__main__":
    main()
