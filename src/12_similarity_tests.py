"""RQ2: inference for actor similarity, dimension profiles, clustering and keyness.

All tests are descriptive of the observed corpus. Posts cluster by day, so intervals use a
day-level cluster bootstrap. Pairwise p-values are reported with BH and Holm correction.
"""
from __future__ import annotations

import argparse
import itertools
import math
import sys
from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

_ROOT = Path(__file__).resolve().parent.parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from reproducibility import set_global_seed, write_run_manifest  # noqa: E402
from src.common import (  # noqa: E402
    MIN_N_INTERPRETABLE,
    adjust_pvalues,
    l2_normalize,
    load_analysis_frame,
    save_fig,
    save_table,
    tokenize,
)
from src.config import DEFAULT_SEED, PARTY_FAMILY, SEED_DICTIONARIES  # noqa: E402

CATEGORIES = [*SEED_DICTIONARIES, "unclassified"]


MAX_CELLS = 4_000_000  # Upper bound for one block of random numbers (about 32 MB).


def _centroids(weights: np.ndarray, emb: np.ndarray) -> np.ndarray:
    """(B, n) weights x (n, d) embeddings -> (B, d) unit-length centroids."""
    return l2_normalize(weights.astype(np.float32) @ emb)


def _blocks(total: int, width: int) -> list[int]:
    """Split `total` repetitions so that repetitions x width stays below MAX_CELLS."""
    step = max(1, MAX_CELLS // max(width, 1))
    return [min(step, total - s) for s in range(0, total, step)]


def _random_centroids(emb: np.ndarray, k: int, n_perm: int, rng: np.random.Generator) -> np.ndarray:
    """Centroids of random subsets of size k; needs the same memory for 100 or 100,000 documents."""
    n, out = len(emb), []
    for m in _blocks(n_perm, n):
        r = rng.random((m, n))
        pick = np.argpartition(r, k - 1, axis=1)[:, :k] if k < n else np.tile(np.arange(n), (m, 1))
        w = np.zeros((m, n), dtype=np.float32)
        np.put_along_axis(w, pick, 1.0, axis=1)
        out.append(_centroids(w, emb))
    return np.concatenate(out)


def _cluster_sums(values: np.ndarray, codes: np.ndarray, g: int) -> np.ndarray:
    out = np.zeros((g, *values.shape[1:]), dtype=np.float64)
    np.add.at(out, codes, values)
    return out


def before_after_permutation(
    df: pd.DataFrame, emb: np.ndarray, subset: np.ndarray, *, n_perm: int, seed: int
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Is the similarity within the protest subset unusual for random subsets of equal size?

    For every actor, random posts (same number as the actor's protest posts) are drawn from all
    posts of that actor. This removes the pure sample-size effect on centroid similarity.
    """
    rng = np.random.default_rng(seed)
    actor = df["actor_id"].to_numpy()
    actors = sorted(set(actor[subset]))
    obs, full, null, sizes = {}, {}, {}, {}
    for a in actors:
        idx = np.flatnonzero(actor == a)
        k = int(subset[idx].sum())
        sizes[a] = (len(idx), k)
        obs[a] = l2_normalize(emb[idx[subset[idx]]].mean(axis=0))
        full[a] = l2_normalize(emb[idx].mean(axis=0))
        null[a] = _random_centroids(emb[idx], k, n_perm, rng)
    rows, null_all, obs_all, full_all = [], [], [], []
    for a, b in itertools.combinations(actors, 2):
        o, f = float(obs[a] @ obs[b]), float(full[a] @ full[b])
        nul = np.einsum("ij,ij->i", null[a], null[b])
        center = float(nul.mean())
        p = (1 + int((np.abs(nul - center) >= abs(o - center) - 1e-9).sum())) / (n_perm + 1)
        rows.append({
            "actor_a": a, "actor_b": b, "n_a_after": sizes[a][1], "n_b_after": sizes[b][1],
            "cos_before": round(f, 4), "cos_after": round(o, 4), "diff_raw": round(o - f, 4),
            "cos_random_same_size": round(center, 4), "diff_vs_random": round(o - center, 4),
            "p_perm": p,
            "low_n": min(sizes[a][1], sizes[b][1]) < MIN_N_INTERPRETABLE,
        })
        null_all.append(nul)
        obs_all.append(o)
        full_all.append(f)
    res = pd.DataFrame(rows)
    if res.empty:
        return res, {"status": "too_few_actors", "n_actors": len(actors)}
    for m in ("bh", "holm"):
        res[f"p_{m}"] = adjust_pvalues(res["p_perm"], m).round(5)
    res["p_perm"] = res["p_perm"].round(5)
    mean_null = np.mean(null_all, axis=0)
    mean_obs, center = float(np.mean(obs_all)), float(mean_null.mean())
    p_glob = (1 + int((np.abs(mean_null - center) >= abs(mean_obs - center) - 1e-9).sum())) / (n_perm + 1)
    return res, {
        "status": "ok", "n_actors": len(actors), "n_perm": n_perm,
        "mean_cos_before": round(float(np.mean(full_all)), 4),
        "mean_cos_after": round(mean_obs, 4),
        "mean_cos_random_same_size": round(center, 4),
        "random_95_range": [round(float(q), 4) for q in np.quantile(mean_null, [0.025, 0.975])],
        "p_global": round(p_glob, 5),
        "n_pairs_low_n": int(res["low_n"].sum()),
    }


def similarity_bootstrap(
    df: pd.DataFrame, emb: np.ndarray, *, n_boot: int, seed: int, cluster_col: str = "date_utc"
) -> pd.DataFrame:
    """Percentile CIs for pairwise centroid similarity, resampling clusters within actor."""
    rng = np.random.default_rng(seed)
    point, boot, n_docs, n_clu = {}, {}, {}, {}
    for a, grp in df.groupby("actor_id", sort=True):
        idx = grp.index.to_numpy()
        codes, uniq = pd.factorize(grp[cluster_col].astype(str))
        g = len(uniq)
        # Totals per cluster give the same centroids as resampling every single document.
        totals = _cluster_sums(emb[idx], codes, g).astype(np.float32)
        point[a] = l2_normalize(emb[idx].mean(axis=0))
        boot[a] = np.concatenate([
            _centroids(rng.multinomial(g, np.full(g, 1 / g), size=m), totals) for m in _blocks(n_boot, g)])
        n_docs[a], n_clu[a] = len(idx), g
    rows = []
    for a, b in itertools.combinations(point, 2):
        s = np.einsum("ij,ij->i", boot[a], boot[b])
        lo, hi = np.quantile(s, [0.025, 0.975])
        rows.append({"actor_a": a, "actor_b": b, "n_a": n_docs[a], "n_b": n_docs[b],
                     "clusters_a": n_clu[a], "clusters_b": n_clu[b],
                     "cosine_similarity": round(float(point[a] @ point[b]), 4),
                     "ci_low": round(float(lo), 4), "ci_high": round(float(hi), 4),
                     "low_n": min(n_clu[a], n_clu[b]) < MIN_N_INTERPRETABLE})
    return pd.DataFrame(rows)


def js_divergence(p: np.ndarray, q: np.ndarray) -> float:
    """Jensen-Shannon divergence in bits (0 = identical, 1 = disjoint)."""
    p, q = np.asarray(p, float), np.asarray(q, float)
    p, q = p / p.sum(), q / q.sum()
    m = (p + q) / 2

    def kl(x: np.ndarray) -> float:
        nz = x > 0
        return float((x[nz] * np.log2(x[nz] / m[nz])).sum())

    return max(0.0, 0.5 * kl(p) + 0.5 * kl(q))


def _js_rows(p: np.ndarray, q: np.ndarray) -> np.ndarray:
    """js_divergence for many pairs of profiles at once, one pair per row."""
    m = (p + q) / 2
    with np.errstate(divide="ignore", invalid="ignore"):
        kl = [np.where(x > 0, x * np.log2(x / m), 0.0).sum(axis=1) for x in (p, q)]
    return np.maximum(0.0, 0.5 * kl[0] + 0.5 * kl[1])


def dimension_profile_tests(df: pd.DataFrame, *, n_perm: int, seed: int) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Language-independent comparison of dimension profiles plus a global association test."""
    rng = np.random.default_rng(seed)
    codes = pd.Categorical(df["dimension"], categories=CATEGORIES).codes
    k = len(CATEGORIES)
    actor = df["actor_id"].to_numpy()
    rows = []
    for a, b in itertools.combinations(sorted(set(actor)), 2):
        ca, cb = codes[actor == a], codes[actor == b]
        pa, pb = np.bincount(ca, minlength=k), np.bincount(cb, minlength=k)
        obs = js_divergence(pa, pb)
        pooled = np.concatenate([ca, cb])
        na = np.array([np.bincount(rng.permutation(pooled)[: len(ca)], minlength=k) for _ in range(n_perm)])
        hits = int((_js_rows(na / len(ca), (pa + pb - na) / len(cb)) >= obs - 1e-12).sum())
        hell = math.sqrt(max(0.0, 1 - float(np.sqrt(pa / pa.sum() * pb / pb.sum()).sum())))
        rows.append({"actor_a": a, "actor_b": b, "n_a": len(ca), "n_b": len(cb), "jsd_bits": round(obs, 4),
                     "hellinger": round(hell, 4), "p_perm": (hits + 1) / (n_perm + 1)})
    res = pd.DataFrame(rows)
    if len(res):
        res["p_bh"] = adjust_pvalues(res["p_perm"], "bh").round(5)
        res["p_holm"] = adjust_pvalues(res["p_perm"], "holm").round(5)
        res["p_perm"] = res["p_perm"].round(5)

    def cramers_v(c: np.ndarray, ac: np.ndarray) -> float:
        tab = np.bincount(ac * k + c, minlength=(ac.max() + 1) * k).reshape(-1, k).astype(float)
        tab = tab[:, tab.sum(axis=0) > 0]
        exp = tab.sum(axis=1, keepdims=True) * tab.sum(axis=0, keepdims=True) / tab.sum()
        dof = min(tab.shape) - 1
        return float(math.sqrt(((tab - exp) ** 2 / exp).sum() / tab.sum() / dof)) if dof > 0 else 0.0

    ac = pd.factorize(actor)[0]
    obs_v = cramers_v(codes, ac)
    hits = sum(cramers_v(rng.permutation(codes), ac) >= obs_v - 1e-12 for _ in range(n_perm))
    return res, {"cramers_v_actor_x_dimension": round(obs_v, 4), "p_perm": round((hits + 1) / (n_perm + 1), 5)}


def mantel(dist: np.ndarray, design: np.ndarray, *, n_perm: int, seed: int) -> dict[str, Any]:
    """Mantel test: are pairs that share a property (design=1) closer to each other?"""
    n = len(dist)
    iu = np.triu_indices(n, 1)
    y = design[iu].astype(float)
    if n < 4 or y.std() == 0 or dist[iu].std() == 0:
        return {"status": "not_computable", "n_actors": n}
    obs = float(np.corrcoef(dist[iu], y)[0, 1])
    if math.factorial(n) <= n_perm:
        perms: Any = list(itertools.permutations(range(n)))
        exact = True
    else:
        rng = np.random.default_rng(seed)
        perms = [rng.permutation(n) for _ in range(n_perm)]
        exact = False
    # Relabelling keeps mean and spread of the distances, so only the cross product changes.
    pm = np.asarray(perms)
    z = (y - y.mean()) / (y.std() * dist[iu].std() * len(y))
    vals = (dist[pm[:, iu[0]], pm[:, iu[1]]] - dist[iu].mean()) @ z
    hits = int((vals <= obs + 1e-12).sum())
    p = hits / len(vals) if exact else (hits + 1) / (len(vals) + 1)
    return {"status": "ok", "n_actors": n, "mantel_r": round(obs, 4), "p_one_sided_closer": round(p, 5),
            "exact": exact,
            "mean_distance_same": round(float(dist[iu][y == 1].mean()), 4),
            "mean_distance_different": round(float(dist[iu][y == 0].mean()), 4)}


def cluster_actors(df: pd.DataFrame, emb: np.ndarray, out_dir: Path, tag: str, *, n_perm: int, seed: int) -> dict[str, Any]:
    """Dendrogram, MDS map and Mantel tests: do actors group by nation or by political camp?"""
    from scipy.cluster.hierarchy import cophenet, linkage
    from scipy.spatial.distance import squareform

    actors = sorted(df["actor_id"].unique())
    if len(actors) < 3:
        return {"status": "too_few_actors", "n_actors": len(actors)}
    c = np.vstack([l2_normalize(emb[(df["actor_id"] == a).to_numpy()].mean(axis=0)) for a in actors])
    dist = np.clip(1 - c @ c.T, 0, None).astype(float)
    dist = (dist + dist.T) / 2
    np.fill_diagonal(dist, 0.0)
    cond = squareform(dist, checks=False)
    link = linkage(cond, method="average")
    coph = float(cophenet(link, cond)[0])

    import plotly.express as px
    import plotly.figure_factory as ff

    fig = ff.create_dendrogram(c, labels=actors, orientation="left", distfun=lambda _x: cond,
                               linkagefun=lambda d: linkage(d, method="average"))
    fig.update_layout(title=f"Hierarchisches Clustering der Akteure ({tag}, Average Linkage)", xaxis_title="Cosine-Distanz")
    charts = [save_fig(fig, out_dir / f"dendrogram_{tag}.html")]

    # Classical (Torgerson) MDS is deterministic.
    n = len(actors)
    j = np.eye(n) - 1 / n
    val, vec = np.linalg.eigh(-0.5 * j @ (dist**2) @ j)
    order = np.argsort(val)[::-1]
    pos = np.clip(val[order], 0, None)
    xy = vec[:, order[:2]] * np.sqrt(pos[:2])
    country = df.groupby("actor_id")["country"].first()
    mds = pd.DataFrame({"actor_id": actors, "mds_1": xy[:, 0].round(5), "mds_2": xy[:, 1].round(5),
                        "country": [country[a] for a in actors],
                        "camp_working_category": [PARTY_FAMILY.get(a, "unknown") for a in actors]})
    save_table(mds, out_dir / f"mds_{tag}.csv")
    fig = px.scatter(mds, x="mds_1", y="mds_2", color="country", symbol="camp_working_category", text="actor_id",
                     title=f"MDS der Akteursdistanzen ({tag}, explorativ)")
    fig.update_traces(textposition="top center", marker_size=11)
    charts.append(save_fig(fig, out_dir / f"mds_{tag}.html"))

    same_country = np.array([[country[a] == country[b] for b in actors] for a in actors])
    camp = [PARTY_FAMILY.get(a, a) for a in actors]
    same_camp = np.array([[x == y for y in camp] for x in camp])
    return {
        "status": "ok", "cophenetic_correlation": round(coph, 4),
        "mds_variance_share_2d": round(float(pos[:2].sum() / pos.sum()), 4) if pos.sum() > 0 else None,
        "mantel_same_country": mantel(dist, same_country, n_perm=n_perm, seed=seed),
        "mantel_same_camp": mantel(dist, same_camp, n_perm=n_perm, seed=seed),
        "note": "Land und Sprache sind vollstaendig konfundiert; Lager sind Arbeitskategorien bis zur POPPA-Verortung.",
        "charts": charts,
    }


def cohesion(df: pd.DataFrame, emb: np.ndarray, *, n_boot: int, seed: int) -> pd.DataFrame:
    """Thematic focus: mean pairwise similarity of an actor's own posts (size-unbiased)."""
    rng = np.random.default_rng(seed)
    rows = []
    for a, grp in df.groupby("actor_id", sort=True):
        x = emb[grp.index.to_numpy()]
        n = len(x)
        if n < 2:
            rows.append({"actor_id": a, "n_posts": n, "cohesion": None, "ci_low": None, "ci_high": None})
            continue
        # Leave-one-out mean similarity per post; averaging gives the mean pairwise similarity.
        loo = (x @ x.sum(axis=0) - np.einsum("ij,ij->i", x, x)) / (n - 1)
        codes, uniq = pd.factorize(grp["date_utc"].astype(str))
        g = len(uniq)
        s, c = _cluster_sums(loo, codes, g), np.bincount(codes, minlength=g)
        boot = np.concatenate([
            (w @ s) / (w @ c) for w in (rng.multinomial(g, np.full(g, 1 / g), size=m) for m in _blocks(n_boot, g))])
        lo, hi = np.quantile(boot, [0.025, 0.975])
        rows.append({"actor_id": a, "n_posts": n, "cohesion": round(float(loo.mean()), 4),
                     "ci_low": round(float(lo), 4), "ci_high": round(float(hi), 4)})
    return pd.DataFrame(rows)


def fightin_words(
    docs_a: list[list[str]], docs_b: list[list[str]], *, prior_strength: float = 500.0,
    min_count: int = 5, min_docs: int = 3,
) -> pd.DataFrame:
    """Log-odds with informative Dirichlet prior (Monroe, Colaresi & Quinn 2008)."""
    ca, cb = Counter(t for d in docs_a for t in d), Counter(t for d in docs_b for t in d)
    dfreq = Counter(t for d in [*docs_a, *docs_b] for t in set(d))
    pooled = ca + cb
    total = sum(pooled.values())
    na, nb = sum(ca.values()), sum(cb.values())
    cols = ["term", "log_odds", "z", "count_a", "count_b", "n_docs"]
    if na == 0 or nb == 0:
        return pd.DataFrame(columns=cols)
    rows = []
    for w, c in pooled.items():
        if c < min_count or dfreq[w] < min_docs:
            continue
        alpha = prior_strength * c / total
        ya, yb = ca[w] + alpha, cb[w] + alpha
        delta = math.log(ya / (na + prior_strength - ya)) - math.log(yb / (nb + prior_strength - yb))
        rows.append((w, round(delta, 4), round(delta / math.sqrt(1 / ya + 1 / yb), 4), ca[w], cb[w], dfreq[w]))
    return pd.DataFrame(rows, columns=cols).sort_values("z", ascending=False).reset_index(drop=True)


def keyness_tables(df: pd.DataFrame, subset: np.ndarray, top: int = 20) -> pd.DataFrame:
    """Compare only within one country, otherwise keyness would just separate languages."""
    toks = pd.Series([tokenize(t) for t in df["text"]], index=df.index)
    parts = []

    def add(contrast: str, country: str, a: pd.Series, b: pd.Series, name_a: str, name_b: str) -> None:
        if not a.any() or not b.any():
            return
        fw = fightin_words(toks[a].tolist(), toks[b].tolist())
        for name, sel in ((name_a, fw[fw["z"] > 0].head(top)), (name_b, fw[fw["z"] < 0].tail(top)[::-1])):
            for rank, r in enumerate(sel.itertuples(index=False), 1):
                parts.append({"contrast": contrast, "country": country, "typical_for": name, "rank": rank,
                              **r._asdict(), "exceeds_1_96": abs(r.z) > 1.96, "n_docs_group_a": int(a.sum()),
                              "n_docs_group_b": int(b.sum())})

    protest = pd.Series(subset, index=df.index)
    for ctry in sorted(df["country"].unique()):
        inc = df["country"] == ctry
        add("protest_vs_rest", ctry, inc & protest, inc & ~protest, "protest", "rest")
        actors = sorted(df.loc[inc, "actor_id"].unique())
        if len(actors) > 1:
            for a in actors:
                me = df["actor_id"] == a
                add("actor_vs_country_rest", ctry, me & inc, ~me & inc, a, f"rest_{ctry}")
    return pd.DataFrame(parts)


def run(*, artifacts: Path, out_dir: Path, n_perm: int = 5000, n_boot: int = 2000, seed: int = DEFAULT_SEED) -> dict[str, Any]:
    set_global_seed(seed)
    df, emb = load_analysis_frame(artifacts)
    results: dict[str, Any] = {}
    for tag, col in (("strict", "is_youth_protest_strict"), ("broad", "is_youth_protest_broad")):
        mask = df[col].to_numpy()
        res, info = before_after_permutation(df, emb, mask, n_perm=n_perm, seed=seed)
        save_table(res, out_dir / f"permutation_before_after_{tag}.csv", latex=True)
        results[f"before_after_{tag}"] = {**info, "n_after": int(mask.sum())}
        if mask.sum() >= 3:
            sub = df[mask].reset_index(drop=True)
            save_table(similarity_bootstrap(sub, emb[mask], n_boot=n_boot, seed=seed),
                       out_dir / f"similarity_ci_after_{tag}.csv")
            results[f"clustering_{tag}"] = cluster_actors(sub, emb[mask], out_dir, tag, n_perm=n_perm, seed=seed)
    save_table(similarity_bootstrap(df, emb, n_boot=n_boot, seed=seed), out_dir / "similarity_ci_all_posts.csv", latex=True)
    results["clustering_all_posts"] = cluster_actors(df, emb, out_dir, "all_posts", n_perm=n_perm, seed=seed)
    prof, glob = dimension_profile_tests(df, n_perm=min(n_perm, 2000), seed=seed)
    save_table(prof, out_dir / "dimension_profile_divergence.csv", latex=True)
    results["dimension_association"] = glob
    save_table(cohesion(df, emb, n_boot=n_boot, seed=seed), out_dir / "actor_cohesion.csv", latex=True)
    save_table(keyness_tables(df, df["is_youth_protest_strict"].to_numpy()), out_dir / "fightin_words.csv")
    # Longer posts contain more words and therefore match a lexicon more easily.
    chars = df["text"].str.len()
    rows = []
    for tag in ("strict", "broad"):
        m = df[f"is_youth_protest_{tag}"]
        for actor, g in [("ALL", df), *df.groupby("actor_id", sort=True)]:
            a, b = chars[g.index][m[g.index]], chars[g.index][~m[g.index]]
            rows.append({"filter": tag, "actor_id": actor, "n_protest": len(a), "n_rest": len(b),
                         "median_chars_protest": a.median() if len(a) else None, "median_chars_rest": b.median() if len(b) else None})
    length = pd.DataFrame(rows)
    save_table(length, out_dir / "filter_length_bias.csv", latex=True)
    results["filter_length_bias"] = length[length["actor_id"] == "ALL"].to_dict("records")
    ba = results["before_after_strict"]
    print(f"[tests] cos vorher={ba.get('mean_cos_before')} nachher={ba.get('mean_cos_after')} "
          f"zufall={ba.get('mean_cos_random_same_size')} p={ba.get('p_global')}")
    return write_run_manifest(out_dir / "run_manifest.json", stage="similarity_tests", seed=seed,
                              input_files=[artifacts / "embeddings" / "embeddings.npy"],
                              extra={"n_perm": n_perm, "n_boot": n_boot, "results": results})


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--artifacts-dir", type=Path, default=Path("artifacts"))
    p.add_argument("--out-dir", type=Path, default=None)
    p.add_argument("--n-perm", type=int, default=5000)
    p.add_argument("--n-boot", type=int, default=2000)
    p.add_argument("--seed", type=int, default=DEFAULT_SEED)
    a = p.parse_args()
    run(artifacts=a.artifacts_dir, out_dir=a.out_dir or a.artifacts_dir / "similarity_tests",
        n_perm=a.n_perm, n_boot=a.n_boot, seed=a.seed)


if __name__ == "__main__":
    main()
