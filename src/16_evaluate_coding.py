"""Human coding: create coder sheets, then compute reliability and model validity.

  prepare   -> identical blind sheets for coder A and B (never overwrites existing codes)
  evaluate  -> Krippendorff's alpha, Cohen's kappa, precision/recall/F1 (also projected to the corpus),
               stance and target of criticism per actor from the human codes, WER

Gold labels come from `<task>_adjudicated.csv` if present. Otherwise only units on which both
coders agree are used, which is flagged because it makes the model look better than it is.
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
from src.common import MIN_N_INTERPRETABLE, assert_not_coded, load_analysis_frame, read_table, save_table  # noqa: E402
from src.config import DEFAULT_SEED, SEED_DICTIONARIES  # noqa: E402

TASKS: dict[str, dict[str, Any]] = {
    "dimension": {"id": "sample_id", "label": "human_label", "pred": "dimension",
                  "values": [*SEED_DICTIONARIES, "unclassified"]},
    "filter": {"id": "val_id", "label": "human_is_youth_protest", "pred": "is_youth_protest_strict", "values": ["1", "0"]},
    "stance": {"id": "stance_id", "label": "human_stance", "pred": "stance_label", "values": ["support", "oppose", "neutral"]},
    # Second question on the same sheet as the stance.
    "target": {"sheet": "stance", "id": "stance_id", "label": "human_target", "pred": "target_label",
               "values": ["government", "protesters", "police", "other_party", "nobody"]},
}


def krippendorff_alpha_nominal(ratings: np.ndarray) -> float | None:
    """Nominal alpha for an (n_coders, n_units) object array; None/NaN = missing."""
    units = [[v for v in col if v is not None and v == v] for col in np.asarray(ratings, dtype=object).T]
    units = [u for u in units if len(u) >= 2]
    if not units:
        return None
    vals = sorted({v for u in units for v in u})
    pos = {v: i for i, v in enumerate(vals)}
    coin = np.zeros((len(vals), len(vals)))
    for u in units:
        c = np.bincount([pos[v] for v in u], minlength=len(vals)).astype(float)
        coin += (np.outer(c, c) - np.diag(c)) / (len(u) - 1)
    marg = coin.sum(axis=1)
    n = marg.sum()
    d_exp = (n**2 - (marg**2).sum()) / (n * (n - 1))
    if d_exp == 0:
        return None  # No variation at all: reliability is undefined, not perfect.
    d_obs = (n - np.trace(coin)) / n
    return float(1 - d_obs / d_exp)


def word_error_rate(reference: str, hypothesis: str) -> float:
    r, h = reference.lower().split(), hypothesis.lower().split()
    if not r:
        raise ValueError("Empty reference transcript.")
    prev = list(range(len(h) + 1))
    for i, rw in enumerate(r, 1):
        cur = [i]
        for j, hw in enumerate(h, 1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (rw != hw)))
        prev = cur
    return prev[-1] / len(r)


def _norm(s: pd.Series, task: str) -> pd.Series:
    v = s.fillna("").astype(str).str.strip().str.lower()
    if task == "filter":
        v = v.replace({"true": "1", "ja": "1", "yes": "1", "1.0": "1", "false": "0", "nein": "0", "no": "0", "0.0": "0"})
    return v


def prepare(artifacts: Path, coding: Path, *, n_stance: int | None = None, seed: int = DEFAULT_SEED) -> dict[str, Any]:
    coding.mkdir(parents=True, exist_ok=True)
    done: dict[str, Any] = {}
    sources = {
        "dimension": (artifacts / "deductive" / "human_validation_sample.csv", artifacts / "deductive" / "human_validation_key.csv"),
        "filter": (artifacts / "youth_protests" / "filter_audit_sample_blind.csv", artifacts / "youth_protests" / "filter_audit_key.csv"),
    }
    sheets: dict[str, tuple[pd.DataFrame, pd.DataFrame]] = {}
    for task, (blind, key) in sources.items():
        if blind.exists() and key.exists():
            sheets[task] = (pd.read_csv(blind, dtype=str), pd.read_csv(key, dtype=str))
        else:
            done[task] = "pending_no_sample"
    pred = artifacts / "framing" / "stance_frames_by_post.csv"
    if pred.exists():
        df, _ = load_analysis_frame(artifacts)
        s = read_table(pred).merge(df[["true_post_id", "text", "lang_meta"]], on="true_post_id", validate="one_to_one")
        # All protest posts by default: then the human codes are the result and need no model.
        s = s.sample(n=len(s) if n_stance is None else min(n_stance, len(s)), random_state=seed).reset_index(drop=True)
        s.insert(0, "stance_id", [f"ST_{i + 1:04d}" for i in range(len(s))])
        sheets["stance"] = (s[["stance_id", "lang_meta", "text"]].assign(human_stance="", human_target="", coder_notes=""),
                            s[["stance_id", "true_post_id", "actor_id", "country", "lang_meta", "is_youth_protest_strict",
                               "stance_label", "target_label"]])
    else:
        done["stance"] = "pending_run_stage_14"
    # Check everything first so that a refused overwrite leaves no half-written set behind.
    for task in sheets:
        labels = [t["label"] for name, t in TASKS.items() if t.get("sheet", name) == task]
        for f in (f"{task}_coder_A.csv", f"{task}_coder_B.csv", f"{task}_adjudicated.csv"):
            assert_not_coded(coding / f, (*labels, "coder_notes"))
    for task, (blind, key) in sheets.items():
        for coder in "AB":
            # utf-8-sig so that Excel shows accents correctly.
            blind.to_csv(coding / f"{task}_coder_{coder}.csv", index=False, encoding="utf-8-sig")
        key.to_csv(coding / f"{task}_key.csv", index=False, encoding="utf-8")
        done[task] = {"n_units": len(blind)}
    return done


def _confusion(gold: np.ndarray, pred: np.ndarray, weight: np.ndarray, k: int) -> np.ndarray:
    """Weighted counts, gold in rows; the last column holds predictions that are no gold category ('uncertain')."""
    return np.bincount(gold * (k + 1) + pred, weights=weight, minlength=k * (k + 1)).reshape(k, k + 1)


def _finite_mean(x: np.ndarray) -> float:
    x = x[np.isfinite(x)]
    return float(x.mean()) if len(x) else np.nan


def class_metrics(conf: np.ndarray) -> np.ndarray:
    """Precision, recall and F1 per category; the last row is the mean over categories that occur in gold."""
    tp, gold, pred = np.diag(conf), conf.sum(axis=1), conf[:, :-1].sum(axis=0)
    with np.errstate(divide="ignore", invalid="ignore"):
        m = np.column_stack([tp / pred, tp / gold, 2 * tp / (gold + pred)])
    # A class the model never predicts has undefined precision but counts as F1 = 0.
    return np.vstack([m, [_finite_mean(m[gold > 0, j]) for j in range(3)]])


def validity(d: pd.DataFrame, values: list[str], *, n_boot: int = 0, seed: int = DEFAULT_SEED) -> pd.DataFrame:
    """Model against gold, for all units and per language.

    Without `n_boot` the coded units are simply counted. With `n_boot` every unit stands for the posts
    of its stratum (size of the stratum / coded units), so that oversampled rare groups do not distort
    the result; the intervals redraw units within the strata.
    """
    k = len(values)
    d = d.sort_values("stratum") if n_boot else d
    code = {v: i for i, v in enumerate(values)}
    g, p = (d[c].map(code).fillna(k).to_numpy(int) for c in ("gold", "pred"))
    subsets = {"ALL": np.ones(len(d), dtype=bool)}
    if "lang_meta" in d:
        lang = d["lang_meta"].where(d["lang_meta"].isin(["de", "fr", "it"]), "other")  # Same groups as in the filter sample.
        subsets |= {f"lang_{v}": (lang == v).to_numpy() for v in sorted(lang.unique())}
    w, boot = np.ones(len(d)), None
    if n_boot:
        by = d.groupby("stratum")["gold"]
        size = by.transform("size").to_numpy()
        start = np.arange(len(d)) - by.cumcount().to_numpy()
        w = d["stratum_population"].astype(float).to_numpy() / size
        rng = np.random.default_rng(seed)
        boot = {s: np.empty((n_boot, k + 1, 3)) for s in subsets}
        for b in range(n_boot):
            i = start + (rng.random(len(d)) * size).astype(int)
            for s, mask in subsets.items():
                j = i[mask[i]]
                boot[s][b] = class_metrics(_confusion(g[j], p[j], w[j], k))
    rows = []
    for s, mask in subsets.items():
        m = class_metrics(_confusion(g[mask], p[mask], w[mask], k))
        n_gold = np.bincount(g[mask], minlength=k)
        for i, label in enumerate([*values, "MACRO"]):
            row: dict[str, Any] = {"label": label}
            for j, name in enumerate(("precision", "recall", "f1")):
                row[name] = m[i, j]
                if boot is not None:
                    v = boot[s][:, i, j]
                    v = v[np.isfinite(v)]
                    row[f"{name}_low"], row[f"{name}_high"] = np.quantile(v, [0.025, 0.975]) if len(v) else (np.nan, np.nan)
            n = int(n_gold.sum() if label == "MACRO" else n_gold[i])
            rows.append({**row, "n_gold": n, "low_n": n < MIN_N_INTERPRETABLE, "subset": s})
    return pd.DataFrame(rows)


def corpus_summary(table: pd.DataFrame, label: str, key: pd.DataFrame, d: pd.DataFrame) -> dict[str, Any]:
    """Headline numbers of the weighted table for the manifest, overall and per language."""
    num = lambda x: round(float(x), 4) if np.isfinite(x) else None  # noqa: E731
    by = {}
    for r in table[table["label"] == label].to_dict("records"):
        by[r["subset"]] = {"n_gold": r["n_gold"]}
        for name in ("precision", "recall", "f1"):
            by[r["subset"]] |= {name: num(r[name]), f"{name}_ci": [num(r[f"{name}_low"]), num(r[f"{name}_high"])]}
    pop = key.groupby("stratum")["stratum_population"].first().astype(int)
    return {**by.pop("ALL"), "label": label, "by_language": by, "strata": pop.to_dict(),
            "share_of_corpus_covered": round(float(pop[pop.index.isin(d["stratum"])].sum() / pop.sum()), 4),
            "note": "Nur belastbar, wenn alle Schichten codiert sind (share_of_corpus_covered = 1)."}


def human_by_actor(key: pd.DataFrame, gold: pd.Series, task: str, out_dir: Path, source: str) -> None:
    """Result table from the human codes alone, for tasks in which all protest posts are coded."""
    values = TASKS[task]["values"]
    d = key.join(gold.rename("gold"))
    d["gold"] = d["gold"].replace("", np.nan)
    subsets = {"broad": d}
    if "is_youth_protest_strict" in d:
        subsets["strict"] = d[d["is_youth_protest_strict"].str.lower() == "true"]
    for tag, sub in subsets.items():
        actors = sorted(sub["actor_id"].unique())
        t = pd.crosstab(sub["actor_id"], sub["gold"]).reindex(index=actors, columns=values, fill_value=0)
        n = t.sum(axis=1)
        share = t.div(n.where(n > 0), axis=0).round(4).add_prefix("share_")
        # Posts without an agreed code are shown: leaving them out silently would hide the difficult cases.
        t = pd.concat([t, share], axis=1).assign(n_coded=n, n_open=sub.groupby("actor_id").size() - n,
                                                 low_n=n < MIN_N_INTERPRETABLE, gold_source=source)
        save_table(t.rename_axis("actor_id").reset_index(), out_dir / f"{task}_human_by_actor_{tag}.csv", latex=True)


def evaluate_task(task: str, coding: Path, out_dir: Path, *, n_boot: int, seed: int) -> dict[str, Any]:
    from sklearn.metrics import cohen_kappa_score

    spec = TASKS[task]
    sheet = spec.get("sheet", task)
    files = [coding / f"{sheet}_coder_{c}.csv" for c in "AB"]
    key_path = coding / f"{sheet}_key.csv"
    if not key_path.exists() or not all(f.exists() for f in files):
        return {"status": "pending_prepare"}
    uid, lab = spec["id"], spec["label"]
    # sep=None detects semicolons, which Excel writes with German regional settings.
    read = lambda f: pd.read_csv(f, dtype=str, sep=None, engine="python", encoding="utf-8-sig")  # noqa: E731
    sheets = [read(f).set_index(uid) for f in files]
    if any(lab not in s for s in sheets):
        return {"status": "pending_prepare"}  # Sheets from before this question existed.
    a, b = (s[lab].pipe(_norm, task) for s in sheets)
    if not (a.ne("").any() or b.ne("").any()):
        return {"status": "pending_not_coded"}
    bad = sorted((set(a) | set(b)) - set(spec["values"]) - {""})
    if bad:
        return {"status": "invalid_labels", "invalid": bad, "allowed": spec["values"]}
    both = pd.concat({"a": a, "b": b}, axis=1).fillna("")
    full = both[(both["a"] != "") & (both["b"] != "")]
    res: dict[str, Any] = {"status": "ok", "n_double_coded": len(full), "n_units": len(both)}
    if len(full) >= 2:
        arr = full.to_numpy(dtype=object)
        rng = np.random.default_rng(seed)
        boot = [krippendorff_alpha_nominal(arr[rng.integers(0, len(arr), len(arr))].T) for _ in range(n_boot)]
        boot = [x for x in boot if x is not None]
        alpha = krippendorff_alpha_nominal(arr.T)
        kappa = cohen_kappa_score(full["a"], full["b"]) if full.stack().nunique() > 1 else np.nan
        res["reliability"] = {
            "krippendorff_alpha": None if alpha is None else round(alpha, 4),
            "alpha_ci": [round(float(q), 4) for q in np.quantile(boot, [0.025, 0.975])] if boot else None,
            "cohen_kappa": round(float(kappa), 4) if np.isfinite(kappa) else None,
            "percent_agreement": round(float((full["a"] == full["b"]).mean()), 4),
            "meets_0_70": alpha is not None and alpha >= 0.70,
        }
        dis = full[full["a"] != full["b"]].reset_index()
        save_table(dis, out_dir / f"{task}_disagreements.csv")
    adj = coding / f"{sheet}_adjudicated.csv"
    if adj.exists():
        gold, res["gold_source"] = read(adj).set_index(uid)[lab].pipe(_norm, task), "adjudicated"
        bad = sorted(set(gold) - set(spec["values"]) - {""})
        if bad:
            return {"status": "invalid_labels", "invalid": bad, "allowed": spec["values"]}
    else:
        gold, res["gold_source"] = full.loc[full["a"] == full["b"], "a"], "agreement_only_optimistic"
    key = pd.read_csv(key_path, dtype=str).set_index(uid)
    if sheet == "stance":
        human_by_actor(key, gold, task, out_dir, res["gold_source"])
    d = key.join(gold.rename("gold"), how="inner")
    d = d[d["gold"].fillna("") != ""].copy()
    if d.empty:
        return res
    d["pred"] = _norm(d[spec["pred"]], task)
    table = validity(d, spec["values"])
    save_table(table.round(4), out_dir / f"{task}_validity.csv", latex=True)
    conf = pd.crosstab(d["gold"], d["pred"]).reset_index()
    save_table(conf, out_dir / f"{task}_confusion.csv")
    macro = table.query("subset == 'ALL' and label == 'MACRO'").iloc[0]
    res["validity"] = {"n_gold": len(d), "macro_f1": round(float(macro["f1"]), 4)}
    if "stratum" in d:
        weighted = validity(d, spec["values"], n_boot=n_boot, seed=seed)
        save_table(weighted.round(4), out_dir / f"{task}_validity_weighted.csv", latex=True)
        res["corpus_weighted"] = corpus_summary(weighted, "1" if task == "filter" else "MACRO", key, d)
    return res


def evaluate_wer(coding: Path, artifacts: Path, out_dir: Path) -> dict[str, Any]:
    ref_p, hyp_p = coding / "transcript_reference.csv", artifacts / "multimodal" / "transcripts.csv"
    if not ref_p.exists() or not hyp_p.exists():
        return {"status": "pending", "needs": "coding/transcript_reference.csv mit filename,reference_text und Stufe 09 (ASR)"}
    m = pd.read_csv(ref_p, dtype=str).merge(pd.read_csv(hyp_p, dtype=str), on="filename").fillna("")
    m = m[m["reference_text"].str.strip() != ""].copy()
    if m.empty:
        return {"status": "pending_no_overlap"}
    m["wer"] = [word_error_rate(r, h) for r, h in zip(m["reference_text"], m["video_transcript"])]
    m["n_words"] = m["reference_text"].str.split().str.len()
    save_table(m[["filename", "detected_asr_lang", "n_words", "wer"]].round(4), out_dir / "asr_wer.csv")
    return {"status": "ok", "n_files": len(m), "wer_word_weighted": round(float(np.average(m["wer"], weights=m["n_words"])), 4)}


def evaluate(artifacts: Path, coding: Path, out_dir: Path, *, n_boot: int = 2000, seed: int = DEFAULT_SEED) -> dict[str, Any]:
    out_dir.mkdir(parents=True, exist_ok=True)
    res = {t: evaluate_task(t, coding, out_dir, n_boot=n_boot, seed=seed) for t in TASKS}
    res["asr_wer"] = evaluate_wer(coding, artifacts, out_dir)
    return write_run_manifest(out_dir / "run_manifest.json", stage="evaluate_coding", seed=seed,
                              input_files=sorted(coding.glob("*.csv")) if coding.exists() else [], extra={"results": res})


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("action", choices=["prepare", "evaluate"])
    p.add_argument("--artifacts-dir", type=Path, default=Path("artifacts"))
    p.add_argument("--coding-dir", type=Path, default=None, help="default: <artifacts>/coding")
    p.add_argument("--n-stance", type=int, default=None, help="Only N random protest posts (default: all)")
    p.add_argument("--seed", type=int, default=DEFAULT_SEED)
    a = p.parse_args()
    set_global_seed(a.seed)
    coding = a.coding_dir or a.artifacts_dir / "coding"
    if a.action == "prepare":
        print("[coding]", json.dumps(prepare(a.artifacts_dir, coding, n_stance=a.n_stance, seed=a.seed), ensure_ascii=False))
    else:
        m = evaluate(a.artifacts_dir, coding, a.artifacts_dir / "coding_evaluation", seed=a.seed)
        print("[coding]", json.dumps(m["extra"]["results"], ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
