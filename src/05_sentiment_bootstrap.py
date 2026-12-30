from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

_ROOT = Path(__file__).resolve().parent.parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from reproducibility import seed_torch, set_global_seed, write_run_manifest  # noqa: E402
from src.common import MIN_N_INTERPRETABLE, RowCache, bootstrap_ratio  # noqa: E402
from src.config import (  # noqa: E402
    MODEL_REVISIONS,
    DEFAULT_CI_LEVEL,
    DEFAULT_N_BOOTSTRAP,
    DEFAULT_SEED,
    DEFAULT_SENTIMENT_MODEL,
    SENTIMENT_MAX_TOKENS,
    SENTIMENT_STRIDE_TOKENS,
)

SENTIMENT_LABELS = ("negative", "neutral", "positive")


def chunk_token_ids(
    token_ids: list[int],
    *,
    max_tokens: int = SENTIMENT_MAX_TOKENS,
    stride: int = SENTIMENT_STRIDE_TOKENS,
) -> list[list[int]]:
    """Split subword token IDs into overlapping chunks safely below 512 tokens."""
    if max_tokens <= 0:
        raise ValueError("max_tokens must be positive.")
    if stride < 0 or stride >= max_tokens:
        raise ValueError("stride must satisfy 0 <= stride < max_tokens.")
    if not token_ids:
        return [[]]
    if len(token_ids) <= max_tokens:
        return [token_ids]

    chunks: list[list[int]] = []
    step = max_tokens - stride
    start = 0
    while start < len(token_ids):
        chunk = token_ids[start : start + max_tokens]
        chunks.append(chunk)
        if start + max_tokens >= len(token_ids):
            break
        start += step
    return chunks


def _canonical_label_order(id2label: dict[int, str]) -> list[int]:
    """Map model output indices to canonical (negative, neutral, positive) order."""
    lower_map = {str(v).lower(): int(k) for k, v in id2label.items()}
    order: list[int] = []
    for target in SENTIMENT_LABELS:
        if target in lower_map:
            order.append(lower_map[target])
        else:
            # Fallback for cardiffnlp standard ordering: 0=neg, 1=neu, 2=pos
            return [0, 1, 2]
    return order


def score_texts_sentiment(
    texts: list[str],
    *,
    model_name: str = DEFAULT_SENTIMENT_MODEL,
    max_tokens: int = SENTIMENT_MAX_TOKENS,
    stride: int = SENTIMENT_STRIDE_TOKENS,
    device: str = "cpu",
    batch_size: int = 16,
    cache_dir: Path | None = None,
) -> tuple[np.ndarray, list[int]]:
    """Run token-chunked multilingual XLM-RoBERTa sentiment inference.

    Returns (probs_array[n, 3] in (neg, neu, pos) order, n_chunks_per_doc). The model is only
    loaded for texts that are not in the cache yet.
    """
    revision = MODEL_REVISIONS.get(model_name)
    loaded: list[Any] = []

    def compute(new: list[str]) -> np.ndarray:
        if not loaded:
            from transformers import AutoModelForSequenceClassification, AutoTokenizer

            seed_torch()
            loaded.append(AutoTokenizer.from_pretrained(model_name, revision=revision))
            loaded.append(AutoModelForSequenceClassification.from_pretrained(model_name, revision=revision).to(device).eval())
        probs, counts = _score_with_model(new, *loaded, max_tokens=max_tokens, stride=stride, device=device, batch_size=batch_size)
        return np.column_stack([probs, counts])

    rows = RowCache(cache_dir, "sentiment", [model_name, revision, max_tokens, stride]).get([str(t) for t in texts], compute)
    if not len(rows):
        return np.zeros((0, 3), dtype=np.float32), []
    return rows[:, :3].copy(), rows[:, 3].astype(int).tolist()


def _score_with_model(
    texts: list[str], tokenizer: Any, model: Any, *, max_tokens: int, stride: int, device: str, batch_size: int
) -> tuple[np.ndarray, list[int]]:
    import torch

    col_order = _canonical_label_order(model.config.id2label)
    all_probs: list[np.ndarray] = []
    chunk_counts: list[int] = []

    flat_chunks: list[list[int]] = []
    doc_slices: list[tuple[int, int, list[int]]] = []

    for text in texts:
        enc = tokenizer(
            str(text),
            add_special_tokens=False,
            truncation=False,
            return_attention_mask=False,
        )
        ids = enc["input_ids"]
        chunks = chunk_token_ids(ids, max_tokens=max_tokens, stride=stride)
        start_idx = len(flat_chunks)
        weights = [max(1, len(c)) for c in chunks]
        flat_chunks.extend(chunks)
        doc_slices.append((start_idx, len(flat_chunks), weights))
        chunk_counts.append(len(chunks))

    bos_id = tokenizer.bos_token_id if tokenizer.bos_token_id is not None else tokenizer.cls_token_id
    eos_id = tokenizer.eos_token_id if tokenizer.eos_token_id is not None else tokenizer.sep_token_id
    pad_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else 1
    prefix = [bos_id] if bos_id is not None else []
    suffix = [eos_id] if eos_id is not None else []

    # Similar lengths together: less padding means less computation. Order is restored below.
    order = sorted(range(len(flat_chunks)), key=lambda j: len(flat_chunks[j]))
    flat_probs = np.zeros((len(flat_chunks), 3), dtype=np.float32)
    with torch.inference_mode():
        for i in range(0, len(order), batch_size):
            batch_pos = order[i : i + batch_size]
            batch_ids = [flat_chunks[j] for j in batch_pos]
            wrapped = [prefix + c + suffix for c in batch_ids]
            max_len = max(len(x) for x in wrapped)
            input_ids = torch.full((len(wrapped), max_len), pad_id, dtype=torch.long)
            attn_mask = torch.zeros((len(wrapped), max_len), dtype=torch.long)
            for row_idx, seq in enumerate(wrapped):
                input_ids[row_idx, : len(seq)] = torch.tensor(seq, dtype=torch.long)
                attn_mask[row_idx, : len(seq)] = 1
            outputs = model(input_ids=input_ids.to(device), attention_mask=attn_mask.to(device))
            probs = torch.softmax(outputs.logits, dim=-1).cpu().numpy()[:, col_order]
            flat_probs[batch_pos] = probs

    for start_idx, end_idx, weights in doc_slices:
        w = np.asarray(weights, dtype=np.float32)
        w /= w.sum()
        weighted_mean = (flat_probs[start_idx:end_idx] * w[:, None]).sum(axis=0)
        all_probs.append(weighted_mean)

    return np.vstack(all_probs), chunk_counts


def compute_nss_metrics(labels: np.ndarray) -> dict[str, float]:
    """Compute Net Sentiment Score (pos - neg), class shares, and dispersion."""
    n = len(labels)
    if n == 0:
        return {
            "pos_share": 0.0,
            "neu_share": 0.0,
            "neg_share": 0.0,
            "nss": 0.0,
            "extreme_share": 0.0,
            "nss_variance": 0.0,
        }
    pos_share = float((labels == "positive").mean())
    neu_share = float((labels == "neutral").mean())
    neg_share = float((labels == "negative").mean())
    nss = pos_share - neg_share
    # Numeric values: -1 (neg), 0 (neu), +1 (pos)
    numeric = np.where(labels == "positive", 1.0, np.where(labels == "negative", -1.0, 0.0))
    return {
        "pos_share": pos_share,
        "neu_share": neu_share,
        "neg_share": neg_share,
        "nss": nss,
        "extreme_share": pos_share + neg_share,
        "nss_variance": float(np.var(numeric)),
    }


def cluster_bootstrap_nss_ci(
    labels: np.ndarray,
    clusters: np.ndarray,
    *,
    n_bootstrap: int = DEFAULT_N_BOOTSTRAP,
    ci_level: float = DEFAULT_CI_LEVEL,
    seed: int = DEFAULT_SEED,
) -> tuple[float, float, int]:
    """Non-parametric cluster/block bootstrap CI for Net Sentiment Score (pos - neg)."""
    unique_clusters, codes = np.unique(clusters, return_inverse=True)
    n_clusters = len(unique_clusters)
    if len(labels) == 0 or n_clusters == 0:
        return 0.0, 0.0, 0
    if n_clusters == 1:
        # One cluster carries no information about sampling variation: the interval is unknown.
        return float("nan"), float("nan"), 1

    # Per-cluster totals are enough for exact resampling.
    numeric = np.where(labels == "positive", 1.0, np.where(labels == "negative", -1.0, 0.0))
    c_sums = np.bincount(codes, weights=numeric, minlength=n_clusters)
    c_counts = np.bincount(codes, minlength=n_clusters).astype(np.float64)
    boot_nss = bootstrap_ratio(c_sums, c_counts, n_boot=n_bootstrap, seed=seed)

    alpha = 1.0 - ci_level
    low = float(np.quantile(boot_nss, alpha / 2.0))
    high = float(np.quantile(boot_nss, 1.0 - alpha / 2.0))
    return low, high, int(n_clusters)


def aggregate_sentiment_table(
    df: pd.DataFrame,
    group_specs: list[tuple[str, list[str]]],
    *,
    n_bootstrap: int,
    ci_level: float,
    seed: int,
    cluster_col: str | None = None,
) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    if cluster_col is None:
        cluster_col = "date_utc" if "date_utc" in df.columns else "true_post_id"

    for group_level, cols in group_specs:
        if any(c not in df.columns for c in cols):
            continue
        for keys, grp in df.groupby(cols, sort=True) if cols else [((), df)]:
            key_tuple = keys if isinstance(keys, tuple) else (keys,)
            labels = grp["sentiment_label"].to_numpy()
            clusters = grp[cluster_col].fillna("unknown").astype(str).to_numpy()
            metrics = compute_nss_metrics(labels)
            ci_low, ci_high, n_clusters = cluster_bootstrap_nss_ci(
                labels,
                clusters,
                n_bootstrap=n_bootstrap,
                ci_level=ci_level,
                seed=seed,
            )
            rec: dict[str, Any] = {
                "group_level": group_level,
                "actor_id": "ALL",
                "country": "ALL",
                "dimension": "ALL",
            }
            for c, v in zip(cols, key_tuple):
                rec[c] = str(v)
            rec.update(
                {
                    "n_posts": len(grp),
                    "n_day_clusters": int(n_clusters),
                    "bootstrap_unit": cluster_col,
                    "low_n": bool(n_clusters < MIN_N_INTERPRETABLE),
                    "pos_share": round(metrics["pos_share"], 6),
                    "neu_share": round(metrics["neu_share"], 6),
                    "neg_share": round(metrics["neg_share"], 6),
                    "nss": round(metrics["nss"], 6),
                    "nss_ci_low": round(ci_low, 6),
                    "nss_ci_high": round(ci_high, 6),
                    "extreme_share": round(metrics["extreme_share"], 6),
                    "nss_variance": round(metrics["nss_variance"], 6),
                    **{
                        f"mean_{r}_ratio": round(float(grp[f"{r}_ratio"].mean()), 6)
                        if f"{r}_ratio" in grp.columns and grp[f"{r}_ratio"].notna().any()
                        else None
                        for r in ("angry", "love", "haha", "sad")
                    },
                }
            )
            rows.append(rec)

    return pd.DataFrame(rows)


def compute_reaction_correlations(df: pd.DataFrame) -> dict[str, Any]:
    """Descriptive Spearman correlations between post NSS score (p_pos - p_neg) and reactions."""
    score = df["prob_positive"] - df["prob_negative"]
    corrs: dict[str, Any] = {}
    for r_col in ("angry_ratio", "love_ratio", "haha_ratio", "sad_ratio"):
        if r_col not in df.columns:
            continue
        valid = df[r_col].notna()
        if valid.sum() >= 5:
            stat = spearmanr(score[valid], df.loc[valid, r_col])
            rho = float(stat.statistic) if np.isfinite(stat.statistic) else None
            corrs[r_col] = {
                "n": int(valid.sum()),
                "spearman_rho": round(rho, 6) if rho is not None else None,
            }
        else:
            corrs[r_col] = {"n": int(valid.sum()), "spearman_rho": None}
    return corrs


def run_sentiment_pipeline(
    *,
    posts_path: Path,
    out_dir: Path,
    model_name: str = DEFAULT_SENTIMENT_MODEL,
    precomputed_probs_path: Path | None = None,
    max_tokens: int = SENTIMENT_MAX_TOKENS,
    stride: int = SENTIMENT_STRIDE_TOKENS,
    n_bootstrap: int = DEFAULT_N_BOOTSTRAP,
    ci_level: float = DEFAULT_CI_LEVEL,
    seed: int = DEFAULT_SEED,
    device: str = "cpu",
    batch_size: int = 16,
) -> dict[str, Any]:
    set_global_seed(seed)
    out_dir.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(posts_path, dtype={"true_post_id": str})
    if len(df) == 0:
        raise ValueError("Input posts dataset is empty.")

    texts = df["text"].fillna("").astype(str).tolist()
    if precomputed_probs_path is not None:
        probs = np.load(precomputed_probs_path).astype(np.float32)
        if probs.shape != (len(df), 3):
            raise ValueError(f"Expected probs shape {(len(df), 3)}, got {probs.shape}")
        chunk_counts = [1] * len(df)
        prob_source = precomputed_probs_path.as_posix()
    else:
        probs, chunk_counts = score_texts_sentiment(
            texts,
            model_name=model_name,
            max_tokens=max_tokens,
            stride=stride,
            device=device,
            batch_size=batch_size,
            cache_dir=out_dir.parent / "cache",
        )
        prob_source = model_name

    pred_idx = np.argmax(probs, axis=1)
    df["prob_negative"] = np.round(probs[:, 0], 6)
    df["prob_neutral"] = np.round(probs[:, 1], 6)
    df["prob_positive"] = np.round(probs[:, 2], 6)
    df["sentiment_label"] = [SENTIMENT_LABELS[int(i)] for i in pred_idx]
    df["sentiment_score_cont"] = np.round(probs[:, 2] - probs[:, 0], 6)
    df["sentiment_n_chunks"] = chunk_counts

    group_specs = [
        ("overall", []),
        ("actor", ["actor_id", "country"]),
        ("country", ["country"]),
        ("dimension", ["dimension"]),
        ("actor_dimension", ["actor_id", "country", "dimension"]),
        ("country_dimension", ["country", "dimension"]),
    ]
    cluster_col = "date_utc" if "date_utc" in df.columns else "true_post_id"
    nss_df = aggregate_sentiment_table(
        df,
        group_specs,
        n_bootstrap=n_bootstrap,
        ci_level=ci_level,
        seed=seed,
    )
    overall = nss_df.iloc[0]
    ov_nss, ov_low, ov_high = (float(overall[c]) for c in ("nss", "nss_ci_low", "nss_ci_high"))

    reaction_corrs = compute_reaction_correlations(df)

    posts_out = out_dir / "sentiment_by_post.csv"
    nss_out = out_dir / "sentiment_nss_bootstrap.csv"
    corr_out = out_dir / "sentiment_reaction_correlations.json"
    manifest_out = out_dir / "run_manifest.json"

    df.to_csv(posts_out, index=False, encoding="utf-8")
    nss_df.to_csv(nss_out, index=False, encoding="utf-8")
    corr_out.write_text(json.dumps(reaction_corrs, indent=2, ensure_ascii=False), encoding="utf-8")

    input_files = [posts_path]
    if precomputed_probs_path is not None:
        input_files.append(precomputed_probs_path)

    manifest = write_run_manifest(
        manifest_out,
        stage="sentiment_bootstrap",
        seed=seed,
        input_files=input_files,
        extra={
            "model_source": prob_source,
            "max_tokens_per_chunk": max_tokens,
            "stride_tokens": stride,
            "n_bootstrap": n_bootstrap,
            "ci_level": ci_level,
            "bootstrap_cluster_unit": cluster_col,
            "nss_note": "NSS = Anteil(pos) - Anteil(neg); alias 'Polarization Index' in Vorlage A6.",
            "overall_nss": ov_nss,
            "overall_ci_95": [ov_low, ov_high] if np.isfinite(ov_low) else None,
            "sentiment_label_counts": df["sentiment_label"].value_counts().to_dict(),
            "reaction_correlations": reaction_corrs,
            "outputs": {
                "sentiment_by_post": posts_out.as_posix(),
                "sentiment_nss_bootstrap": nss_out.as_posix(),
                "sentiment_reaction_correlations": corr_out.as_posix(),
            },
        },
    )
    print(
        f"[sentiment] n={len(df)} nss={ov_nss:.4f} "
        f"95%CI=[{ov_low:.4f}, {ov_high:.4f}] (clusters={overall['n_day_clusters']})"
    )
    return manifest


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Token-chunked sentiment scoring with cluster-bootstrap NSS CIs.")
    parser.add_argument("--posts", type=Path, default=Path("artifacts/deductive/posts_classified.csv"))
    parser.add_argument("--out-dir", type=Path, default=Path("artifacts/sentiment"))
    parser.add_argument("--model", type=str, default=DEFAULT_SENTIMENT_MODEL)
    parser.add_argument("--precomputed-probs", type=Path, default=None)
    parser.add_argument("--max-tokens", type=int, default=SENTIMENT_MAX_TOKENS)
    parser.add_argument("--stride", type=int, default=SENTIMENT_STRIDE_TOKENS)
    parser.add_argument("--n-bootstrap", type=int, default=DEFAULT_N_BOOTSTRAP)
    parser.add_argument("--ci-level", type=float, default=DEFAULT_CI_LEVEL)
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    parser.add_argument("--device", type=str, default="cpu")
    parser.add_argument("--batch-size", type=int, default=16)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    run_sentiment_pipeline(
        posts_path=args.posts,
        out_dir=args.out_dir,
        model_name=args.model,
        precomputed_probs_path=args.precomputed_probs,
        max_tokens=args.max_tokens,
        stride=args.stride,
        n_bootstrap=args.n_bootstrap,
        ci_level=args.ci_level,
        seed=args.seed,
        device=args.device,
        batch_size=args.batch_size,
    )


if __name__ == "__main__":
    main()
