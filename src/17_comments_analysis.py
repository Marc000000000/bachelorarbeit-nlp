"""Audience analysis on anonymised comments (output of stage 00b).

A comment counts as protest-related in two separate ways, reported side by side:
  direct = the comment itself matches the youth-protest lexicon
  thread = it was written below a youth-protest post (short comments rarely repeat the topic)
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

_ROOT = Path(__file__).resolve().parent.parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from reproducibility import set_global_seed, write_run_manifest  # noqa: E402
from src.common import add_protest_flags, l2_normalize, load_analysis_frame, load_stage, read_table, save_table  # noqa: E402
from src.config import (  # noqa: E402
    DEFAULT_EMBEDDING_MODEL,
    DEFAULT_N_BOOTSTRAP,
    DEFAULT_SEED,
    DEFAULT_SENTIMENT_MODEL,
    TOXICITY_MODEL,
)


def gini(counts: np.ndarray) -> float:
    """0 = every author writes equally often, close to 1 = few authors dominate."""
    x = np.sort(np.asarray(counts, dtype=float))
    n = len(x)
    if n == 0 or x.sum() == 0:
        return 0.0
    return float(2 * (np.arange(1, n + 1) * x).sum() / (n * x.sum()) - (n + 1) / n)


def sample_comments(df: pd.DataFrame, max_per_post: int | None, seed: int) -> pd.DataFrame:
    """Random cap per post with design weights, so large threads stay affordable on a CPU."""
    size = df.groupby("true_post_id")["text"].transform("size")
    if not max_per_post:
        return df.assign(sampling_weight=1.0).reset_index(drop=True)
    r = pd.Series(np.random.default_rng(seed).random(len(df)), index=df.index)
    keep = r.groupby(df["true_post_id"]).rank(method="first") <= max_per_post
    out = df[keep].copy()
    out["sampling_weight"] = (size[keep] / np.minimum(size[keep], max_per_post)).astype(float)
    return out.reset_index(drop=True)


def overview(df: pd.DataFrame) -> pd.DataFrame:
    """Volume, author concentration and copy-paste share (possible coordinated behaviour)."""
    rows = []
    for actor, g in df.groupby("actor_id", sort=True):
        known = g[g["author_hash"] != "anon_unknown"]
        authors = known["author_hash"].value_counts()
        norm = g["text"].str.lower().str.replace(r"\W+", " ", regex=True).str.strip()
        long = norm[norm.str.len() >= 20]
        top = max(1, int(np.ceil(len(authors) * 0.01))) if len(authors) else 0
        rows.append({
            "actor_id": actor, "n_comments": len(g), "n_posts": g["true_post_id"].nunique(),
            "n_authors": len(authors), "author_gini": round(gini(authors.to_numpy()), 4) if len(authors) else None,
            "share_top_1pct_authors": round(float(authors.head(top).sum() / len(known)), 4) if len(known) else None,
            "duplicate_text_share": round(float(long.duplicated(keep=False).mean()), 4) if len(long) else None,
            "median_chars": float(g["text"].str.len().median()),
            "n_protest_direct": int(g["protest_direct"].sum()), "n_protest_thread": int(g["protest_thread"].sum()),
        })
    return pd.DataFrame(rows)


def alignment(posts: pd.DataFrame, comments: pd.DataFrame, *, min_comments: int, n_boot: int, seed: int) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Post level: does the audience answer in the tone of the post?"""
    agg = comments.groupby("true_post_id").agg(n_comments=("text", "size"), comment_sentiment=("sentiment_score_cont", "mean")).reset_index()
    cols = ["true_post_id", "actor_id", "country", "date_utc", "is_youth_protest_strict", "sentiment_score_cont", "angry_ratio", "love_ratio"]
    d = posts[[c for c in cols if c in posts.columns]].merge(agg, on="true_post_id")
    d = d[d["n_comments"] >= min_comments].reset_index(drop=True)
    rows = []
    rng = np.random.default_rng(seed)
    for subset, sel in (("all", d), ("protest", d[d["is_youth_protest_strict"]]), ("rest", d[~d["is_youth_protest_strict"]])):
        for other in ("sentiment_score_cont", "angry_ratio", "love_ratio"):
            if other not in sel.columns:
                continue
            s = sel[["actor_id", "date_utc", "comment_sentiment", other]].dropna().copy()
            if len(s) < 10:
                rows.append({"subset": subset, "comment_sentiment_vs": other, "n_posts": len(s), "status": "too_few_posts"})
                continue
            # Ranks centred within actor remove level differences between the pages.
            for c in ("comment_sentiment", other):
                s[c] = s[c].rank()
                s[c + "_w"] = s[c] - s.groupby("actor_id")[c].transform("mean")

            def corr(suffix: str) -> float:
                u, v = s["comment_sentiment" + suffix], s[other + suffix]
                return float(np.corrcoef(u, v)[0, 1]) if u.std() > 0 and v.std() > 0 else np.nan

            # Day totals of the moments are sufficient for the bootstrap correlation.
            u, v = s["comment_sentiment_w"].to_numpy(float), s[other + "_w"].to_numpy(float)
            codes, days = pd.factorize(s["date_utc"], sort=True)
            g = len(days)
            moments = np.array([np.bincount(codes, weights=m, minlength=g) for m in (np.ones_like(u), u, v, u * u, v * v, u * v)])
            idx = rng.integers(0, g, size=(min(n_boot, 500), g))
            n, su, sv, suu, svv, suv = moments[:, idx].sum(axis=2)
            var = (suu - su * su / n) * (svv - sv * sv / n)
            boot = (suv - su * sv / n)[var > 1e-9] / np.sqrt(var[var > 1e-9])
            lo, hi = np.quantile(boot, [0.025, 0.975]) if len(boot) else (np.nan, np.nan)
            rows.append({"subset": subset, "comment_sentiment_vs": other, "n_posts": len(s), "status": "ok",
                         "spearman_pooled": round(corr(""), 4), "rank_corr_within_actor": round(corr("_w"), 4),
                         "within_ci_low": round(float(lo), 4), "within_ci_high": round(float(hi), 4)})
    return pd.DataFrame(rows), d


def _embed_cached(texts: list[str], cache_dir: Path, embeddings_path: Path | None) -> np.ndarray:
    if embeddings_path is not None:
        return l2_normalize(np.load(embeddings_path))
    return load_stage("02_embed_xlmr").embed_texts(texts, DEFAULT_EMBEDDING_MODEL, 32, "cpu", cache_dir=cache_dir)


def run(*, artifacts: Path, comments_path: Path, out_dir: Path, max_per_post: int | None = 200, min_comments: int = 5,
        toxicity: bool = True, precomputed: dict[str, Path] | None = None, n_boot: int = DEFAULT_N_BOOTSTRAP,
        n_perm: int = 2000, seed: int = DEFAULT_SEED) -> dict[str, Any]:
    """`precomputed` may hold paths to embeddings / sentiment probabilities (offline tests)."""
    set_global_seed(seed)
    out_dir.mkdir(parents=True, exist_ok=True)
    if not comments_path.exists():
        print(f"[comments] {comments_path} fehlt. Zuerst Kommentare nach .data/comments/ legen und Stufe 00b starten.")
        return write_run_manifest(out_dir / "run_manifest.json", stage="comments_analysis", seed=seed, extra={"status": "pending_no_comments"})
    pre = precomputed or {}
    posts, _ = load_analysis_frame(artifacts)
    raw = read_table(comments_path)
    matched = raw[raw["actor_id"].notna()].copy() if "actor_id" in raw.columns else raw.iloc[0:0].copy()
    if matched.empty:
        return write_run_manifest(out_dir / "run_manifest.json", stage="comments_analysis", seed=seed, input_files=[comments_path],
                                  extra={"status": "no_comment_matches_a_post", "n_raw": len(raw)})
    matched = add_protest_flags(matched)
    matched["protest_direct"] = matched["is_youth_protest_strict"]
    matched["protest_thread"] = matched["true_post_id"].isin(set(posts.loc[posts["is_youth_protest_strict"], "true_post_id"]))
    save_table(overview(matched), out_dir / "comments_overview.csv", latex=True)

    df = sample_comments(matched, max_per_post, seed)
    texts = df["text"].tolist()
    cache = artifacts / "cache"
    emb = _embed_cached(texts, cache, pre.get("embeddings"))
    np.save(out_dir / "comment_embeddings.npy", emb)

    sent = load_stage("05_sentiment_bootstrap")
    probs = np.load(pre["sentiment"]) if "sentiment" in pre else \
        sent.score_texts_sentiment(texts, model_name=DEFAULT_SENTIMENT_MODEL, cache_dir=cache)[0]
    df["prob_negative"], df["prob_neutral"], df["prob_positive"] = np.round(probs[:, :3].T, 5)
    df["sentiment_label"] = [sent.SENTIMENT_LABELS[i] for i in probs.argmax(axis=1)]
    df["sentiment_score_cont"] = np.round(probs[:, 2] - probs[:, 0], 5)
    framing = load_stage("14_framing_affect")
    if toxicity:
        tox = framing.classify_texts(texts, TOXICITY_MODEL, cache_dir=cache)
        df["p_toxic"] = tox[framing.toxicity_column(tox)].round(4).to_numpy()
    save_table(df, out_dir / "comments_scored.csv")

    # Comments below one post are dependent, so posts are the bootstrap clusters.
    specs = [("actor", ["actor_id", "country"]), ("country", ["country"]), ("protest_direct", ["protest_direct"]),
             ("protest_thread", ["protest_thread"]), ("actor_thread", ["actor_id", "protest_thread"])]
    nss = sent.aggregate_sentiment_table(df, specs, n_bootstrap=n_boot, ci_level=0.95, seed=seed, cluster_col="true_post_id")
    nss = nss.rename(columns={"n_posts": "n_comments", "n_day_clusters": "n_post_clusters"})
    save_table(nss, out_dir / "comment_sentiment_nss.csv", latex=True)
    w = df.assign(ws=df["sentiment_score_cont"] * df["sampling_weight"]).groupby("actor_id")[["ws", "sampling_weight"]].sum()
    save_table((w["ws"] / w["sampling_weight"]).round(4).rename("weighted_mean_sentiment").reset_index(), out_dir / "comment_sentiment_weighted.csv")
    if toxicity:
        tabs = [framing.summarize(df[m], ["p_toxic"], group="actor_id", threshold=0.5, n_boot=n_boot, seed=seed,
                                  cluster_col="true_post_id").assign(subset=k)
                for k, m in (("all", df["actor_id"].notna()), ("protest_thread", df["protest_thread"])) if m.any()]
        save_table(pd.concat(tabs), out_dir / "comment_toxicity.csv", latex=True)

    ali, per_post = alignment(posts, df, min_comments=min_comments, n_boot=n_boot, seed=seed)
    save_table(ali, out_dir / "post_comment_alignment.csv", latex=True)
    save_table(per_post, out_dir / "post_comment_pairs.csv")

    # Same before/after logic as for posts, now for the language of the audiences.
    tests = load_stage("12_similarity_tests")
    ba: dict[str, Any] = {}
    for tag in ("direct", "thread"):
        mask = df[f"protest_{tag}"].to_numpy(bool)
        if mask.any():
            res, info = tests.before_after_permutation(df, emb, mask, n_perm=n_perm, seed=seed)
            save_table(res, out_dir / f"permutation_before_after_{tag}.csv", latex=True)
            ba[tag] = {**info, "n_after": int(mask.sum())}
        else:
            ba[tag] = {"status": "no_protest_comments"}
    save_table(tests.similarity_bootstrap(df, emb, n_boot=n_boot, seed=seed, cluster_col="true_post_id"), out_dir / "audience_similarity_ci.csv")
    info = {"status": "ok", "n_raw": len(raw), "n_matched": len(matched), "n_unmatched": len(raw) - len(matched), "n_scored": len(df),
            "max_per_post": max_per_post, "before_after": ba, "sentiment_labels": df["sentiment_label"].value_counts().to_dict()}
    print(f"[comments] {json.dumps(info, ensure_ascii=False)}")
    return write_run_manifest(out_dir / "run_manifest.json", stage="comments_analysis", seed=seed, input_files=[comments_path], extra=info)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--artifacts-dir", type=Path, default=Path("artifacts"))
    p.add_argument("--comments", type=Path, default=None)
    p.add_argument("--out-dir", type=Path, default=None)
    p.add_argument("--max-per-post", type=int, default=200, help="0 = all comments (slow without GPU)")
    p.add_argument("--min-comments", type=int, default=5)
    p.add_argument("--no-toxicity", action="store_true")
    p.add_argument("--seed", type=int, default=DEFAULT_SEED)
    a = p.parse_args()
    run(artifacts=a.artifacts_dir, comments_path=a.comments or a.artifacts_dir / "comments" / "comments_clean_anon.csv",
        out_dir=a.out_dir or a.artifacts_dir / "comments_analysis", max_per_post=a.max_per_post or None,
        min_comments=a.min_comments, toxicity=not a.no_toxicity, seed=a.seed)


if __name__ == "__main__":
    main()
