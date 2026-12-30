"""Compare caption, spoken word and on-screen text; analyse visual motifs and audio quality.

Input: artifacts/multimodal/ from stage 09. Modalities stay separate throughout.
"""
from __future__ import annotations

import argparse
import itertools
import json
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
from src.common import add_protest_flags, adjust_pvalues, l2_normalize, load_stage, read_table, save_table  # noqa: E402
from src.config import (  # noqa: E402
    BASELINE_DELTA,
    DEFAULT_EMBEDDING_MODEL,
    DEFAULT_MIN_TEXT_CHARS,
    DEFAULT_N_BOOTSTRAP,
    DEFAULT_SEED,
    SEED_DICTIONARIES,
)

MODALITIES = ("caption", "video_transcript", "ocr_text")
DIMENSIONS = list(SEED_DICTIONARIES)


def to_long(merged: pd.DataFrame, min_chars: int = DEFAULT_MIN_TEXT_CHARS) -> pd.DataFrame:
    keep = [c for c in ("true_post_id", "actor_id", "country", "date_utc", "rescued_by_media") if c in merged.columns]
    parts = [merged[keep].assign(modality=m, text=merged[m].fillna("").astype(str)) for m in MODALITIES]
    long = pd.concat(parts, ignore_index=True)
    return long[long["text"].str.len() >= min_chars].reset_index(drop=True)


def classify_dimensions(emb: np.ndarray, centroids: np.ndarray, thresholds: dict[str, float]) -> list[str]:
    """Apply the caption thresholds from stage 04, so modalities are measured on one scale."""
    sim = l2_normalize(emb) @ l2_normalize(centroids).T
    top = sim.argmax(axis=1)
    part = np.sort(sim, axis=1)
    thr = np.array([thresholds[d] for d in DIMENSIONS])
    ok = (part[:, -1] >= thr[top]) & (part[:, -1] - part[:, -2] >= BASELINE_DELTA)
    return [DIMENSIONS[t] if o else "unclassified" for t, o in zip(top, ok)]


def paired_comparison(long: pd.DataFrame) -> pd.DataFrame:
    """Same post, two modalities: difference in tone and agreement in content."""
    from sklearn.metrics import cohen_kappa_score

    rows = []
    for a, b in itertools.combinations(MODALITIES, 2):
        left, right = (long[long["modality"] == m].set_index("true_post_id") for m in (a, b))
        d = left.join(right, lsuffix="_a", rsuffix="_b", how="inner")
        rec: dict[str, Any] = {"modality_a": a, "modality_b": b, "n_pairs": len(d)}
        if len(d) < 6:
            rows.append({**rec, "status": "too_few_pairs"})
            continue
        diff = (d["sentiment_score_cont_b"] - d["sentiment_score_cont_a"]).to_numpy(float)
        nz = np.any(diff != 0)
        labels = pd.concat([d["dimension_a"], d["dimension_b"]]).nunique()
        rows.append({**rec, "status": "ok", "mean_sentiment_a": round(float(d["sentiment_score_cont_a"].mean()), 4),
                     "mean_sentiment_b": round(float(d["sentiment_score_cont_b"].mean()), 4),
                     "median_diff_b_minus_a": round(float(np.median(diff)), 4),
                     "p_wilcoxon": float(stats.wilcoxon(diff).pvalue) if nz else 1.0,
                     "dimension_kappa": round(float(cohen_kappa_score(d["dimension_a"], d["dimension_b"])), 4) if labels > 1 else None,
                     "protest_flag_agreement": round(float((d["is_youth_protest_strict_a"] == d["is_youth_protest_strict_b"]).mean()), 4)})
    out = pd.DataFrame(rows)
    if "p_wilcoxon" in out:
        out["p_holm"] = adjust_pvalues(out["p_wilcoxon"].to_numpy(float), "holm")
    return out


def added_value(long: pd.DataFrame) -> pd.DataFrame:
    """How many protest posts would a caption-only study miss?"""
    f = long.pivot_table(index=["true_post_id", "actor_id"], columns="modality", values="is_youth_protest_strict", aggfunc="max")
    f = f.reindex(columns=list(MODALITIES)).fillna(False).astype(bool)
    f["any"] = f.any(axis=1)
    f["only_audio_or_ocr"] = f["any"] & ~f["caption"]
    g = f.groupby("actor_id")
    return g.sum().astype(int).assign(n_posts=g.size()).reset_index()


def motif_tables(tags: pd.DataFrame, posts: pd.DataFrame, out_dir: Path) -> dict[str, Any]:
    d = tags.merge(posts[["true_post_id", "actor_id", "country", "is_youth_protest_strict"]], on="true_post_id")
    if d.empty:
        return {"status": "no_match_with_posts", "n_tags": len(tags)}
    for col in ("actor_id", "is_youth_protest_strict"):
        tab = pd.crosstab(d[col], d["top_visual_motif"])
        long = tab.stack().rename("n_media").reset_index()
        long["share_within_group"] = tab.div(tab.sum(axis=1), axis=0).stack().round(4).to_numpy()
        save_table(long, out_dir / f"visual_motifs_by_{'actor' if col == 'actor_id' else 'protest'}.csv")
    info: dict[str, Any] = {"status": "ok", "n_media": len(d), "n_unmatched": len(tags) - len(d)}
    if "image_text_alignment" in d and d["image_text_alignment"].notna().any():
        al = d.groupby("actor_id")["image_text_alignment"].agg(["count", "mean", "median"]).round(4).reset_index()
        save_table(al, out_dir / "image_text_alignment_by_actor.csv", latex=True)
    return info


def run(*, artifacts: Path, out_dir: Path, precomputed: dict[str, Any] | None = None,
        n_boot: int = DEFAULT_N_BOOTSTRAP, seed: int = DEFAULT_SEED) -> dict[str, Any]:
    """`precomputed` = {'embed': f(texts), 'sentiment': f(texts), 'centroids': array} for offline tests."""
    set_global_seed(seed)
    out_dir.mkdir(parents=True, exist_ok=True)
    mm = artifacts / "multimodal"
    merged_path = mm / "posts_multimodal_merged.csv"
    has_media = any((mm / f).exists() for f in ("transcripts.csv", "ocr_text.csv", "visual_tags.csv"))
    if not merged_path.exists() or not has_media:
        print("[multimodal] Noch keine ausgewerteten Medien. Zuerst Stufe 09 mit lokalen Dateien starten.")
        return write_run_manifest(out_dir / "run_manifest.json", stage="multimodal_analysis", seed=seed, extra={"status": "pending_no_media"})

    pre = precomputed or {}
    merged = read_table(merged_path)
    long = to_long(merged)
    if long.empty:
        return write_run_manifest(out_dir / "run_manifest.json", stage="multimodal_analysis", seed=seed,
                                  input_files=[merged_path], extra={"status": "no_text_in_any_modality"})
    long = add_protest_flags(long)
    texts = long["text"].tolist()
    s04, s05 = load_stage("04_deductive_classify"), load_stage("05_sentiment_bootstrap")
    emb = pre["embed"](texts) if "embed" in pre else load_stage("02_embed_xlmr").embed_texts(
        texts, DEFAULT_EMBEDDING_MODEL, 32, "cpu", cache_dir=artifacts / "cache")
    cent = pre["centroids"] if "centroids" in pre else s04.compute_seed_centroids_with_model(
        DEFAULT_EMBEDDING_MODEL, cache_dir=artifacts / "cache")[0]
    ded = json.loads((artifacts / "deductive" / "run_manifest.json").read_text(encoding="utf-8"))
    thr = ded["extra"]["baseline_thresholds"].get("global")
    if thr is None:
        raise ValueError("Stage 04 ran with language-specific thresholds; stage 18 needs --threshold-scope global.")
    long["dimension"] = classify_dimensions(emb, cent, thr)
    probs = pre["sentiment"](texts) if "sentiment" in pre else s05.score_texts_sentiment(texts, cache_dir=artifacts / "cache")[0]
    long["prob_negative"], long["prob_neutral"], long["prob_positive"] = np.round(probs[:, :3].T, 5)
    long["sentiment_label"] = [s05.SENTIMENT_LABELS[i] for i in probs.argmax(axis=1)]
    long["sentiment_score_cont"] = np.round(probs[:, 2] - probs[:, 0], 5)
    save_table(long, out_dir / "modality_scores.csv")

    cov = long.groupby(["actor_id", "modality"]).agg(n_posts=("true_post_id", "nunique"), mean_chars=("text", lambda s: round(s.str.len().mean(), 1)))
    save_table(cov.reset_index(), out_dir / "modality_coverage.csv", latex=True)
    specs = [("modality", ["modality"]), ("actor_modality", ["actor_id", "modality"]), ("actor_dimension_modality", ["actor_id", "dimension", "modality"])]
    save_table(s05.aggregate_sentiment_table(long, specs, n_bootstrap=n_boot, ci_level=0.95, seed=seed), out_dir / "sentiment_by_modality.csv", latex=True)
    dims = pd.crosstab([long["actor_id"], long["modality"]], long["dimension"]).reset_index()
    save_table(dims, out_dir / "dimensions_by_modality.csv")
    save_table(paired_comparison(long), out_dir / "paired_modality_tests.csv", latex=True)
    av = added_value(long)
    save_table(av, out_dir / "protest_detection_added_value.csv", latex=True)

    info: dict[str, Any] = {"status": "ok", "n_texts": long["modality"].value_counts().to_dict(),
                            "n_protest_only_audio_or_ocr": int(av["only_audio_or_ocr"].sum()),
                            "n_posts_rescued_by_media": int(merged.get("rescued_by_media", pd.Series(dtype=bool)).fillna(False).astype(bool).sum())}
    post_flags = merged.merge(long.groupby("true_post_id")["is_youth_protest_strict"].max().reset_index(), on="true_post_id", how="left")
    post_flags["is_youth_protest_strict"] = post_flags["is_youth_protest_strict"].eq(True)
    if (mm / "visual_tags.csv").exists():
        info["visual"] = motif_tables(read_table(mm / "visual_tags.csv"), post_flags, out_dir)
    if (mm / "transcripts.csv").exists():
        tr = read_table(mm / "transcripts.csv").merge(post_flags[["true_post_id", "actor_id"]], on="true_post_id")
        cols = [c for c in ("duration_sec", "speech_share", "words_per_minute", "loudness_dbfs", "mean_avg_logprob", "asr_lang_probability") if c in tr]
        if cols and len(tr):
            save_table(tr.groupby("actor_id")[cols].median().round(3).assign(n_files=tr.groupby("actor_id").size()).reset_index(),
                       out_dir / "audio_features_by_actor.csv", latex=True)
    print(f"[multimodal] {json.dumps(info, ensure_ascii=False)}")
    return write_run_manifest(out_dir / "run_manifest.json", stage="multimodal_analysis", seed=seed, input_files=[merged_path], extra=info)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--artifacts-dir", type=Path, default=Path("artifacts"))
    p.add_argument("--out-dir", type=Path, default=None)
    p.add_argument("--seed", type=int, default=DEFAULT_SEED)
    a = p.parse_args()
    run(artifacts=a.artifacts_dir, out_dir=a.out_dir or a.artifacts_dir / "multimodal_analysis", seed=a.seed)


if __name__ == "__main__":
    main()
