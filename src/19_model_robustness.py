"""Do the RQ1/RQ2 findings survive a different embedding model or a plain TF-IDF space?

Variants: main model, main model centred per language (removes a constant language offset),
multilingual-e5-base, and TF-IDF (only meaningful within one language).
"""
from __future__ import annotations

import argparse
import itertools
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy import stats

_ROOT = Path(__file__).resolve().parent.parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from reproducibility import set_global_seed, write_run_manifest  # noqa: E402
from src.common import embed_cached, l2_normalize, load_analysis_frame, load_stage, save_table, tokenize  # noqa: E402
from src.config import DEFAULT_SEED, SECOND_EMBEDDING_MODEL, SEED_DICTIONARIES  # noqa: E402

DIMENSIONS = list(SEED_DICTIONARIES)


def centre_by_group(emb: np.ndarray, groups: np.ndarray) -> np.ndarray:
    out = np.array(emb, dtype=np.float32, copy=True)
    for g in np.unique(groups):
        out[groups == g] -= out[groups == g].mean(axis=0)
    return l2_normalize(out)


def tfidf_space(texts: list[str]) -> Any:
    """Sparse matrix: the dense version would need gigabytes for a large corpus."""
    from sklearn.feature_extraction.text import TfidfVectorizer

    return TfidfVectorizer(analyzer=tokenize, min_df=2, max_features=8000, sublinear_tf=True, dtype=np.float32).fit_transform(texts).tocsr()


def pair_similarities(df: pd.DataFrame, emb: Any) -> pd.Series:
    actor = df["actor_id"].to_numpy()
    cent = {a: l2_normalize(np.asarray(emb[np.flatnonzero(actor == a)].mean(axis=0)).ravel()) for a in sorted(set(actor))}
    return pd.Series({(a, b): float(cent[a] @ cent[b]) for a, b in itertools.combinations(cent, 2)}, dtype=float)


def second_model(texts: list[str], cache_dir: Path) -> tuple[np.ndarray, np.ndarray]:
    """Embeddings of posts and dimension seeds from the second model."""
    phrases = load_stage("04_deductive_classify").build_dimension_seed_phrases()

    def enc(x: list[str]) -> np.ndarray:
        # E5 was trained with this prefix for symmetric similarity.
        return embed_cached(x, SECOND_EMBEDDING_MODEL[0], revision=SECOND_EMBEDDING_MODEL[1], cache_dir=cache_dir,
                            batch_size=4, prefix="query: ")[0]

    terms = [t for d in DIMENSIONS for t in phrases[d]]
    both = enc([*terms, *texts])  # One call, so the model is loaded at most once.
    owner = np.repeat(np.arange(len(DIMENSIONS)), [len(phrases[d]) for d in DIMENSIONS])
    seeds = np.vstack([l2_normalize(both[: len(terms)][owner == i].mean(axis=0)) for i in range(len(DIMENSIONS))])
    return both[len(terms):], seeds


def run(*, artifacts: Path, out_dir: Path, use_second_model: bool = True, seed: int = DEFAULT_SEED) -> dict[str, Any]:
    from sklearn.metrics import cohen_kappa_score

    set_global_seed(seed)
    out_dir.mkdir(parents=True, exist_ok=True)
    df, emb = load_analysis_frame(artifacts)
    country = df["country"].to_numpy()
    spaces = {"main": emb, "main_language_centred": centre_by_group(emb, country), "tfidf": tfidf_space(df["text"].tolist())}
    info: dict[str, Any] = {}
    if use_second_model:
        e5, seeds = second_model(df["text"].tolist(), artifacts / "cache")
        spaces["second_model"] = e5
        # Absolute E5 similarities are compressed, so the 0.05 margin does not transfer.
        # Compare which dimension ranks first after standardising each dimension instead.
        z = stats.zscore(e5 @ seeds.T, axis=0)
        main_sim = df[[f"sim_{d}" for d in DIMENSIONS]].to_numpy(float)
        a, b = stats.zscore(main_sim, axis=0).argmax(axis=1), z.argmax(axis=1)
        clear = (df["dimension"] != "unclassified").to_numpy()
        info["dimension_top1_agreement"] = {
            "all_posts": {"n": len(df), "agreement": round(float((a == b).mean()), 4), "kappa": round(float(cohen_kappa_score(a, b)), 4)},
            "classified_posts": {"n": int(clear.sum()), "agreement": round(float((a[clear] == b[clear]).mean()), 4),
                                 "kappa": round(float(cohen_kappa_score(a[clear], b[clear])), 4)} if clear.any() else None,
        }
    rows, corr = [], []
    ctry = df.groupby("actor_id")["country"].first()
    for scope, mask in (("all_posts", np.ones(len(df), bool)), ("protest_strict", df["is_youth_protest_strict"].to_numpy())):
        sub = df[mask]
        if sub["actor_id"].nunique() < 2:
            continue
        sims = {k: pair_similarities(sub, v[np.flatnonzero(mask)]) for k, v in spaces.items()}
        tab = pd.DataFrame(sims)
        tab.index = tab.index.set_names(["actor_a", "actor_b"])
        tab = tab.reset_index()
        tab["same_country"] = [ctry[x] == ctry[y] for x, y in zip(tab["actor_a"], tab["actor_b"])]
        rows.append(tab.round(4).assign(scope=scope))
        for name in [k for k in spaces if k != "main"]:
            for pairs, t in (("all", tab), ("same_country", tab[tab["same_country"]])):
                if name == "tfidf" and pairs == "all":
                    continue  # Vocabulary differs across languages, so this would be misleading.
                ok = len(t) >= 4 and t["main"].nunique() > 1 and t[name].nunique() > 1
                corr.append({"scope": scope, "variant": name, "pairs": pairs, "n_pairs": len(t),
                             "spearman_vs_main": round(float(stats.spearmanr(t["main"], t[name]).statistic), 4) if ok else None})
    save_table(pd.concat(rows), out_dir / "actor_similarity_by_model.csv", latex=True)
    save_table(pd.DataFrame(corr), out_dir / "model_rank_agreement.csv", latex=True)
    info["rank_agreement"] = corr
    print(f"[robustness] {info}")
    return write_run_manifest(out_dir / "run_manifest.json", stage="model_robustness", seed=seed,
                              input_files=[artifacts / "embeddings" / "embeddings.npy"],
                              extra={"second_model": SECOND_EMBEDDING_MODEL if use_second_model else None, "results": info})


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--artifacts-dir", type=Path, default=Path("artifacts"))
    p.add_argument("--out-dir", type=Path, default=None)
    p.add_argument("--no-second-model", action="store_true")
    p.add_argument("--seed", type=int, default=DEFAULT_SEED)
    a = p.parse_args()
    run(artifacts=a.artifacts_dir, out_dir=a.out_dir or a.artifacts_dir / "model_robustness",
        use_second_model=not a.no_second_model, seed=a.seed)


if __name__ == "__main__":
    main()
