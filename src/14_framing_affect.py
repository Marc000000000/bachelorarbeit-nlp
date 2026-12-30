"""RQ1/RQ3: stance, Entman frames, moral foundations, populism (zero-shot NLI), emotion, toxicity.

These are model predictions, not findings, until stage 16 has validated them against human codes.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

_ROOT = Path(__file__).resolve().parent.parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from reproducibility import seed_torch, set_global_seed, sha256_file, write_run_manifest  # noqa: E402
from src.common import (  # noqa: E402
    MIN_N_INTERPRETABLE,
    RowCache,
    bootstrap_ratio,
    chunk_texts,
    load_analysis_frame,
    pool_chunks,
    save_table,
)
from src.config import DEFAULT_SEED, EMOTION_MODEL, NLI_MODEL, TOXICITY_MODEL  # noqa: E402

# Two separate questions; if neither applies the text is neutral. Wording chosen on invented sentences.
STANCE = {
    "support": "The author supports the young people who are protesting.",
    "oppose": "The author criticises the young people who are protesting.",
}
STANCE_LABELS = [*STANCE, "neutral", "uncertain"]
# Exclusive task: who is the main target? Asked one by one (PROTEST_TASKS["criticism"]), the model
# says yes to "protesters" as soon as criticism and protesters occur in the same text.
TARGET = {
    "government": "The author criticises the government.",
    "protesters": "The author criticises the protesters.",
    "police": "The author criticises the police.",
    "other_party": "The author criticises another political party.",
    "nobody": "The author does not criticise anyone.",
}
TARGET_LABELS = [*TARGET, "uncertain"]
ANY_CRITICISM = "The author criticises someone."
# Multi-label tasks: every statement is judged on its own. "criticism" is kept for comparison only.
PROTEST_TASKS = {
    "criticism": {
        "government": "The author criticises the government.",
        "protesters": "The author criticises the protesters.",
        "police": "The author criticises the police.",
    },
    "entman": {
        "problem_definition": "The text describes a social or political problem.",
        "causal_attribution": "The text blames someone for a problem.",
        "moral_evaluation": "The text makes a moral judgement.",
        "treatment_recommendation": "The text demands a concrete solution or action.",
    },
}
GENERAL_TASKS = {
    "populism": {
        "people_centrism": "The text claims to speak for the ordinary people.",
        "anti_elitism": "The text attacks political or economic elites.",
        "outgroup_exclusion": "The text portrays a social group as a threat.",
    },
    "moral": {
        "care": "The text is about protecting people from harm.",
        "fairness": "The text is about justice or equality.",
        "loyalty": "The text is about loyalty to the nation or group.",
        "authority": "The text is about respect for law, order or authority.",
        "sanctity": "The text is about purity, sacredness or moral decay.",
    },
}


def _load(model_id: str, revision: str):
    from transformers import AutoModelForSequenceClassification, AutoTokenizer

    seed_torch()
    tok = AutoTokenizer.from_pretrained(model_id, revision=revision)
    model = AutoModelForSequenceClassification.from_pretrained(model_id, revision=revision)
    return tok, model.float().eval()


def make_batches(lengths: list[int], batch_size: int, max_chars: int = 6000) -> list[np.ndarray]:
    """Length-sorted batches capped by row count and by padded characters.

    Attention memory grows with rows x length^2, so long texts must run in small batches.
    """
    batches: list[np.ndarray] = []
    cur: list[int] = []
    for i in np.argsort(lengths, kind="stable"):
        # Ascending order: the new text is the longest and sets the padded width.
        if cur and (len(cur) >= batch_size or (len(cur) + 1) * lengths[i] > max_chars):
            batches.append(np.array(cur))
            cur = []
        cur.append(int(i))
    if cur:
        batches.append(np.array(cur))
    return batches


def _logits(tok: Any, model: Any, first: list[str], second: list[str] | None, batch_size: int, max_length: int) -> np.ndarray:
    """Length-sorted batching keeps padding (and CPU time) low; order is restored afterwards."""
    import torch

    out: np.ndarray | None = None
    with torch.inference_mode():
        for idx in make_batches([len(t) for t in first], batch_size):
            args = [[first[j] for j in idx]]
            if second is not None:
                args.append([second[j] for j in idx])
            enc = tok(*args, padding=True, truncation="only_first" if second is not None else True,
                      max_length=max_length, return_tensors="pt")
            res = model(**enc).logits.numpy()
            if out is None:
                out = np.zeros((len(first), res.shape[1]), dtype=np.float32)
            out[idx] = res
    return out if out is not None else np.zeros((0, 0), dtype=np.float32)


def softmax(x: np.ndarray) -> np.ndarray:
    e = np.exp(x - x.max(axis=-1, keepdims=True))
    return e / e.sum(axis=-1, keepdims=True)


class NLI:
    def __init__(self, batch_size: int = 16, max_length: int = 384) -> None:
        self.tok, self.model = _load(*NLI_MODEL)
        lab = {str(v).lower(): int(k) for k, v in self.model.config.id2label.items()}
        self.ent, self.con = lab["entailment"], lab["contradiction"]
        self.bs, self.ml = batch_size, max_length

    def score(self, texts: list[str], hypotheses: list[str], *, exclusive: bool) -> np.ndarray:
        """Exclusive tasks average over the text; multi-label tasks ask if a frame occurs at all."""
        chunks, owner, weight = chunk_texts(self.tok, texts, self.ml - 40)
        n, h = len(chunks), len(hypotheses)
        logits = _logits(self.tok, self.model, [t for t in chunks for _ in range(h)], hypotheses * n, self.bs, self.ml)
        logits = logits.reshape(n, h, -1)
        if exclusive:
            return pool_chunks(softmax(logits[:, :, self.ent]), owner, weight, len(texts), "mean")
        return pool_chunks(softmax(logits[:, :, [self.con, self.ent]])[:, :, 1], owner, weight, len(texts), "max")


class CachedNLI:
    """Scores every text only once and loads the model only if a text is new."""

    def __init__(self, cache_dir: Path | None) -> None:
        self.cache_dir = cache_dir
        self._nli: NLI | None = None

    def score(self, texts: list[str], hypotheses: list[str], *, exclusive: bool) -> np.ndarray:
        def compute(new: list[str]) -> np.ndarray:
            self._nli = self._nli or NLI()
            return self._nli.score(new, hypotheses, exclusive=exclusive)

        tag = [*NLI_MODEL, hypotheses, exclusive]
        # Small blocks: progress is saved every few minutes even without a GPU.
        return RowCache(self.cache_dir, "nli", tag).get(texts, compute, block=250)


def stance_labels(p: np.ndarray, threshold: float) -> np.ndarray:
    """p = (support, oppose). Neither reaches the threshold: neutral. Both do and are close: uncertain."""
    label = np.where(p.max(axis=1) < threshold, "neutral", np.where(p[:, 0] > p[:, 1], "support", "oppose"))
    return np.where((p.min(axis=1) >= threshold) & (np.abs(p[:, 0] - p[:, 1]) < 0.1), "uncertain", label)


def target_labels(p: np.ndarray, any_criticism: np.ndarray) -> np.ndarray:
    """Main target of criticism; without a majority the case is 'uncertain', never forced."""
    label = np.array(list(TARGET))[p.argmax(axis=1)]
    return np.where(any_criticism < 0.5, "nobody", np.where(p.max(axis=1) < 0.5, "uncertain", label))


def resolve_contradictions(stance: np.ndarray, target: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Support and criticism of the protesters exclude each other; 'against the protesters' is
    doubtful if the text mainly criticises somebody else. Such cases become 'uncertain'."""
    s = np.where((stance == "oppose") & np.isin(target, ["government", "police", "other_party"]), "uncertain", stance)
    t = np.where((target == "protesters") & (stance == "support"), "uncertain", target)
    return s, t


def stance_and_target(nli: Any, texts: list[str], threshold: float = 0.7) -> pd.DataFrame:
    s = nli.score(texts, list(STANCE.values()), exclusive=False)
    t = nli.score(texts, list(TARGET.values()), exclusive=True)
    crit = nli.score(texts, [ANY_CRITICISM], exclusive=False)[:, 0]
    stance, target = resolve_contradictions(stance_labels(s, threshold), target_labels(t, crit))
    return pd.DataFrame({
        **{f"stance_{k}": s[:, j].round(4) for j, k in enumerate(STANCE)}, "stance_label": stance,
        **{f"target_{k}": t[:, j].round(4) for j, k in enumerate(TARGET)}, "any_criticism": crit.round(4),
        "target_label": target,
    })


def classify_texts(texts: list[str], model_ref: tuple[str, str], *, batch_size: int = 16, pool: str = "mean",
                   cache_dir: Path | None = None) -> pd.DataFrame:
    """Probabilities of a standard sequence classifier, one column per model label."""
    loaded: list[Any] = []

    def compute(new: list[str]) -> tuple[np.ndarray, list[str]]:
        if not loaded:
            loaded.extend(_load(*model_ref))
        tok, model = loaded
        chunks, owner, weight = chunk_texts(tok, new, 450)
        probs = pool_chunks(softmax(_logits(tok, model, chunks, None, batch_size, 512)), owner, weight, len(new), pool)
        return probs, [str(model.config.id2label[i]).lower() for i in range(probs.shape[1])]

    cache = RowCache(cache_dir, "classifier", [*model_ref, pool])
    rows = cache.get(texts, compute, block=1000)
    return pd.DataFrame(rows, columns=cache.columns)


def toxicity_column(df: pd.DataFrame) -> str:
    """Resolve the toxic class; fail loudly rather than guess for unknown label names."""
    for c in ("toxic", "label_1", "1"):
        if c in df.columns:
            return c
    raise ValueError(f"Unknown toxicity labels: {list(df.columns)}")


def cluster_mean_ci(values: np.ndarray, clusters: np.ndarray, *, n_boot: int, seed: int) -> tuple[float, float, int]:
    codes, uniq = pd.factorize(clusters)
    g = len(uniq)
    if g < 2:
        return float("nan"), float("nan"), g
    s = np.bincount(codes, weights=values, minlength=g)
    c = np.bincount(codes, minlength=g)
    boot = bootstrap_ratio(s, c, n_boot=n_boot, seed=seed)
    lo, hi = np.quantile(boot, [0.025, 0.975])
    return float(lo), float(hi), g


def summarize(df: pd.DataFrame, cols: list[str], *, group: str, threshold: float | None, n_boot: int, seed: int,
              cluster_col: str = "date_utc") -> pd.DataFrame:
    """Share of documents above the threshold (or mean score if threshold is None) with CI."""
    rows = []
    for key, grp in [("ALL", df), *df.groupby(group, sort=True)]:
        clusters = grp[cluster_col].astype(str).to_numpy()
        for c in cols:
            v = grp[c].to_numpy(float)
            v = (v >= threshold).astype(float) if threshold is not None else v
            lo, hi, g = cluster_mean_ci(v, clusters, n_boot=n_boot, seed=seed)
            rows.append({group: key, "variable": c, "n": len(v), "n_clusters": g,
                         "share" if threshold is not None else "mean": round(float(v.mean()), 4),
                         "ci_low": round(lo, 4), "ci_high": round(hi, 4), "low_n": len(v) < MIN_N_INTERPRETABLE})
    return pd.DataFrame(rows)


def run(*, artifacts: Path, out_dir: Path, parts: list[str], threshold: float = 0.7, limit: int | None = None,
        n_boot: int = 2000, seed: int = DEFAULT_SEED) -> dict[str, Any]:
    set_global_seed(seed)
    df, _ = load_analysis_frame(artifacts)
    if limit:
        df = df.head(limit)
    src = artifacts / "sentiment" / "sentiment_by_post.csv"
    src = src if src.exists() else artifacts / "deductive" / "posts_classified.csv"
    df = df.assign(n_chars=df["text"].str.len())
    base_cols = ["n_chars", "true_post_id", "actor_id", "country", "date_utc", "is_youth_protest_strict", "is_youth_protest_broad"]
    info: dict[str, Any] = {}

    if {"stance", "general"} & set(parts):
        nli = CachedNLI(artifacts / "cache")
        if "stance" in parts:
            sub = df[df["is_youth_protest_broad"]].reset_index(drop=True)
            if len(sub):
                res = pd.concat([sub[base_cols], stance_and_target(nli, sub["text"].tolist(), threshold)], axis=1)
                cols = []
                for task, hyp in PROTEST_TASKS.items():
                    q = nli.score(sub["text"].tolist(), list(hyp.values()), exclusive=False)
                    for j, k in enumerate(hyp):
                        res[f"{task}_{k}"] = q[:, j].round(4)
                        if task != "criticism":  # Known to confuse the targets: only in the table by post.
                            cols.append(f"{task}_{k}")
                save_table(res, out_dir / "stance_frames_by_post.csv")
                for tag in ("strict", "broad"):
                    s = res[res[f"is_youth_protest_{tag}"]]
                    if len(s):
                        for name, col, labels in (("stance", "stance_label", STANCE_LABELS), ("criticism_target", "target_label", TARGET_LABELS)):
                            dist = pd.crosstab(s["actor_id"], s[col]).reindex(columns=labels, fill_value=0)
                            save_table(dist.assign(n=dist.sum(axis=1)).reset_index(), out_dir / f"{name}_by_actor_{tag}.csv", latex=True)
                        save_table(summarize(s, cols, group="actor_id", threshold=threshold, n_boot=n_boot, seed=seed),
                                   out_dir / f"protest_frames_by_actor_{tag}.csv", latex=True)
                info["stance"] = {"n": len(res), "labels": res["stance_label"].value_counts().to_dict(),
                                  "targets": res["target_label"].value_counts().to_dict()}
                print(f"[framing] Stance: {info['stance']}")
        if "general" in parts:
            res = df[base_cols].copy()
            cols = []
            for task, hyp in GENERAL_TASKS.items():
                q = nli.score(df["text"].tolist(), list(hyp.values()), exclusive=False)
                for j, k in enumerate(hyp):
                    res[f"{task}_{k}"] = q[:, j].round(4)
                    cols.append(f"{task}_{k}")
            save_table(res, out_dir / "moral_populism_by_post.csv")
            save_table(summarize(res, cols, group="actor_id", threshold=threshold, n_boot=n_boot, seed=seed),
                       out_dir / "moral_populism_by_actor.csv", latex=True)
            info["general"] = {"n": len(res)}
            print(f"[framing] Moral/Populismus: n={len(res)}")
        del nli

    for part, ref in (("emotion", EMOTION_MODEL), ("toxicity", TOXICITY_MODEL)):
        if part not in parts:
            continue
        # Mean pooling for both: with "max", long posts would look more toxic just by length.
        probs = classify_texts(df["text"].tolist(), ref, cache_dir=artifacts / "cache")
        res = pd.concat([df[base_cols].reset_index(drop=True), probs.round(4)], axis=1)
        if part == "emotion":
            cols, thr = list(probs.columns), None
            res["emotion_label"] = probs.idxmax(axis=1)
            info[part] = {"n": len(res), "labels": res["emotion_label"].value_counts().to_dict()}
        else:
            res = res.rename(columns={toxicity_column(probs): "p_toxic"})
            cols, thr = ["p_toxic"], 0.5
            info[part] = {"n": len(res), "share_toxic": round(float((res["p_toxic"] >= 0.5).mean()), 4)}
        save_table(res, out_dir / f"{part}_by_post.csv")
        save_table(summarize(res, cols, group="actor_id", threshold=thr, n_boot=n_boot, seed=seed),
                   out_dir / f"{part}_by_actor.csv", latex=True)
        print(f"[framing] {part}: {info[part]}")

    manifest = out_dir / f"run_manifest_{'_'.join(sorted(parts))}.json"
    return write_run_manifest(manifest, stage="framing_affect", seed=seed, input_files=[src], extra={
        "parts": parts, "threshold_multilabel": threshold, "limit": limit,
        "models": {"nli": NLI_MODEL, "emotion": EMOTION_MODEL, "toxicity": TOXICITY_MODEL},
        "hypotheses": {"stance": STANCE, "target": TARGET, "any_criticism": ANY_CRITICISM, **PROTEST_TASKS, **GENERAL_TASKS},
        "pooling": "Kritikziel/Emotion/Toxizitaet: Mittel ueber Textabschnitte; Haltung und Multi-Label-Frames: Maximum (Anteile steigen mit der Textlaenge)",
        "validation_status": "pending_human_coding", "results": info,
        "script_sha256": sha256_file(Path(__file__)),
    })


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--artifacts-dir", type=Path, default=Path("artifacts"))
    p.add_argument("--out-dir", type=Path, default=None)
    p.add_argument("--parts", nargs="+", default=["stance", "general", "emotion", "toxicity"],
                   choices=["stance", "general", "emotion", "toxicity"])
    p.add_argument("--threshold", type=float, default=0.7, help="Cut-off for multi-label NLI tasks")
    p.add_argument("--limit", type=int, default=None, help="Only the first N posts (smoke test)")
    p.add_argument("--seed", type=int, default=DEFAULT_SEED)
    a = p.parse_args()
    run(artifacts=a.artifacts_dir, out_dir=a.out_dir or a.artifacts_dir / "framing", parts=a.parts,
        threshold=a.threshold, limit=a.limit, seed=a.seed)


if __name__ == "__main__":
    main()
