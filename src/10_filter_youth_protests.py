from __future__ import annotations

import argparse
import re
import sys
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

_ROOT = Path(__file__).resolve().parent.parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from reproducibility import set_global_seed, write_run_manifest  # noqa: E402
from src.common import match_form  # noqa: E402
from src.config import DEFAULT_SEED  # noqa: E402

VALID_CATEGORIES = {
    "core_youth_protest",
    "protest_action",
    "youth_actor",
    "exclusion_homonym",
}
VALID_TIERS = {"high_precision", "cooccurrence", "exclude"}
DEFAULT_LEXICON_FILES = {
    "de": Path("lexicons/youth_protests_de.csv"),
    "fr": Path("lexicons/youth_protests_fr.csv"),
    "it": Path("lexicons/youth_protests_it.csv"),
}


@dataclass(frozen=True)
class CompiledTerm:
    lang: str
    term: str
    match_type: str
    category: str
    tier: str
    theoretical_domain: str
    pattern: re.Pattern[str]


def load_lexicons(lexicon_paths: dict[str, Path]) -> list[CompiledTerm]:
    """Load and validate DE/FR/IT CSV lexicons and compile Unicode-aware regexes."""
    compiled: list[CompiledTerm] = []
    for lang, path in sorted(lexicon_paths.items()):
        if not path.exists():
            raise FileNotFoundError(f"Lexicon file not found: {path}")
        df = pd.read_csv(path, encoding="utf-8")
        required = {"term", "match_type", "category", "tier", "theoretical_domain"}
        missing = required - set(df.columns)
        if missing:
            raise ValueError(f"Lexicon {path} missing required columns: {sorted(missing)}")

        for row_idx, row in df.iterrows():
            raw_term = str(row["term"]).strip()
            match_type = str(row["match_type"]).strip().lower()
            category = str(row["category"]).strip()
            tier = str(row["tier"]).strip()
            domain = str(row["theoretical_domain"]).strip()

            if not raw_term:
                raise ValueError(f"Empty term at {path}:{row_idx}")
            if category not in VALID_CATEGORIES:
                raise ValueError(f"Invalid category '{category}' at {path}:{row_idx}")
            if tier not in VALID_TIERS:
                raise ValueError(f"Invalid tier '{tier}' at {path}:{row_idx}")

            regex_str = (
                raw_term
                if match_type == "regex"
                else r"\b" + re.escape(raw_term) + r"\b"
            )
            pat = re.compile(regex_str, flags=re.IGNORECASE)
            compiled.append(
                CompiledTerm(
                    lang=lang,
                    term=raw_term,
                    match_type=match_type,
                    category=category,
                    tier=tier,
                    theoretical_domain=domain,
                    pattern=pat,
                )
            )
    return compiled


def evaluate_text(
    text: str,
    compiled_terms: list[CompiledTerm],
) -> dict[str, Any]:
    """Apply the tiered youth-protest matching rule across all compiled lexicons."""
    s = match_form(text)
    hits: dict[str, list[CompiledTerm]] = {c: [] for c in VALID_CATEGORIES}
    for ct in compiled_terms:
        if ct.pattern.search(s):
            hits[ct.category].append(ct)

    # Remove homonym phrases from the text and check the other terms again, so that
    # e.g. "manifestation culturelle" alone does not trigger.
    excl = hits["exclusion_homonym"]
    for ct in excl:
        s = ct.pattern.sub(" ", s)
    core, action, youth = (
        [ct for ct in hits[c] if not excl or ct.pattern.search(s)]
        for c in ("core_youth_protest", "protest_action", "youth_actor")
    )

    is_cooc = bool(action and youth)
    is_strict = bool(core) or is_cooc
    if core:
        rule = "core_and_cooccurrence" if is_cooc else "core_only"
    elif is_cooc:
        rule = "cooccurrence_only"
    elif action:
        rule = "protest_only_no_youth"
    else:
        rule = "excluded_homonym" if excl else "no_match"

    def names(group: list[CompiledTerm]) -> str:
        return ";".join(sorted({f"{h.lang}:{h.term}" for h in group}))

    return {
        "is_youth_protest_strict": is_strict,
        "is_youth_protest_broad": is_strict or bool(action),
        "match_rule": rule,
        "matched_langs": ";".join(sorted({h.lang for h in core + action + youth})),
        "n_core_hits": len(core),
        "n_action_hits": len(action),
        "n_youth_hits": len(youth),
        "n_exclusion_hits": len(excl),
        "matched_core_terms": names(core),
        "matched_action_terms": names(action),
        "matched_youth_terms": names(youth),
        "matched_exclusion_terms": names(excl),
        "_raw_hit_keys": [(h.lang, h.category, h.term) for h in core + action + youth + excl],
    }


def build_validation_sheet(
    df_all: pd.DataFrame,
    out_path: Path,
    *,
    n_strict: int = 25,
    n_near_miss: int = 25,
    n_no_match: int = 25,
    seed: int = DEFAULT_SEED,
) -> dict[str, Any]:
    """Create a blind validation sheet from three strata in every language.

    Strict hits measure precision; near-misses and non-matches are both needed to
    estimate recall. Drawing per language keeps the largest language from filling the sheet.
    Actor and post ID stay in the key file so coders are blind.
    """
    from src.common import assert_not_coded

    assert_not_coded(out_path, ("human_is_youth_protest", "coder_notes"))
    rng = np.random.default_rng(seed)
    targets = {"strict": n_strict, "near_miss": n_near_miss, "no_match": n_no_match}
    rule = np.select([df_all["is_youth_protest_strict"], df_all["match_rule"] == "protest_only_no_youth"],
                     ["strict", "near_miss"], "no_match")
    lang = df_all["lang_meta"].where(df_all["lang_meta"].isin(list(DEFAULT_LEXICON_FILES)), "other")
    df_all = df_all.assign(stratum=lang + "|" + rule)
    df_all["stratum_population"] = df_all["stratum"].map(df_all["stratum"].value_counts())
    picks = {}
    for name, grp in df_all.groupby("stratum", sort=True):
        picks[name] = rng.choice(grp.index.to_numpy(), size=min(targets[name.split("|")[1]], len(grp)), replace=False)
    combined = np.concatenate(list(picks.values()))
    rng.shuffle(combined)

    val_cols = [c for c in ["lang_meta", "text"] if c in df_all.columns]
    blind_df = df_all.loc[combined, val_cols].reset_index(drop=True)
    blind_df.insert(0, "val_id", [f"YP_{i+1:04d}" for i in range(len(blind_df))])
    blind_df["human_is_youth_protest"] = ""
    blind_df["coder_notes"] = ""
    blind_df.to_csv(out_path, index=False, encoding="utf-8")

    # Separate key file for post-coding Precision/Recall computation
    key_cols = [
        c for c in ["true_post_id", "actor_id", "country", "lang_meta", "is_youth_protest_strict", "match_rule",
                    "stratum", "stratum_population"]
        if c in df_all.columns
    ]
    key_df = df_all.loc[combined, key_cols].reset_index(drop=True)
    key_df.insert(0, "val_id", blind_df["val_id"])
    key_df.to_csv(out_path.with_name("filter_audit_key.csv"), index=False, encoding="utf-8")
    return {**{f"n_{t}_sampled": sum(len(p) for name, p in picks.items() if name.endswith(f"|{t}")) for t in targets},
            "n_by_stratum": {name: len(p) for name, p in picks.items()}}


def run_filter(
    *,
    posts_path: Path,
    lexicon_paths: dict[str, Path],
    out_dir: Path,
    enrich_path: Path | None = None,
    n_per_stratum: int = 25,
    seed: int = DEFAULT_SEED,
) -> dict[str, Any]:
    set_global_seed(seed)
    out_dir.mkdir(parents=True, exist_ok=True)

    compiled_terms = load_lexicons(lexicon_paths)
    df = pd.read_csv(posts_path, dtype={"true_post_id": str})

    # Optionally enrich with dimension & sentiment labels without altering row count
    if enrich_path is not None and enrich_path.exists():
        edf = pd.read_csv(enrich_path, dtype={"true_post_id": str})
        extra_cols = [
            c for c in ("dimension", "keyword_dimension", "sentiment_label", "sentiment_score_cont", "prob_positive", "prob_neutral", "prob_negative")
            if c in edf.columns and c not in df.columns
        ]
        if extra_cols:
            df = df.merge(edf[["true_post_id", *extra_cols]].drop_duplicates("true_post_id"), on="true_post_id", how="left")

    hit_counter: Counter[tuple[str, str, str]] = Counter()
    eval_rows: list[dict[str, Any]] = []
    for text in df["text"].fillna("").astype(str).tolist():
        res = evaluate_text(text, compiled_terms)
        hit_counter.update(res.pop("_raw_hit_keys"))
        eval_rows.append(res)

    eval_df = pd.DataFrame(eval_rows)
    df_all = pd.concat([df.reset_index(drop=True), eval_df], axis=1)

    df_strict = df_all[df_all["is_youth_protest_strict"]].copy()
    df_broad = df_all[df_all["is_youth_protest_broad"] | (df_all["match_rule"] == "excluded_homonym")].copy()

    # Term hit frequency table (strictly aggregate — zero post text / PII)
    term_rows: list[dict[str, Any]] = []
    for ct in compiled_terms:
        key = (ct.lang, ct.category, ct.term)
        term_rows.append(
            {
                "lang": ct.lang,
                "category": ct.category,
                "tier": ct.tier,
                "theoretical_domain": ct.theoretical_domain,
                "term": ct.term,
                "n_posts_matched": int(hit_counter.get(key, 0)),
            }
        )
    term_df = pd.DataFrame(term_rows).sort_values(
        by=["lang", "category", "n_posts_matched", "term"],
        ascending=[True, True, False, True],
    )

    # Actor summary table
    summary_rows: list[dict[str, Any]] = []
    for actor_id, grp in df_all.groupby("actor_id", sort=True):
        rc = grp["match_rule"].value_counts().to_dict()
        n_tot = len(grp)
        n_strict = int(grp["is_youth_protest_strict"].sum())
        n_broad = int(grp["is_youth_protest_broad"].sum())
        summary_rows.append(
            {
                "actor_id": str(actor_id),
                "country": str(grp["country"].iloc[0]) if "country" in grp.columns else "UNK",
                "n_posts_total": int(n_tot),
                "n_youth_protest_strict": n_strict,
                "share_strict": round(float(n_strict / n_tot), 4) if n_tot else 0.0,
                "n_broad_with_general_protest": n_broad,
                "share_broad": round(float(n_broad / n_tot), 4) if n_tot else 0.0,
                "n_core_only": int(rc.get("core_only", 0)),
                "n_cooccurrence_only": int(rc.get("cooccurrence_only", 0)),
                "n_core_and_cooccurrence": int(rc.get("core_and_cooccurrence", 0)),
                "n_protest_only_no_youth": int(rc.get("protest_only_no_youth", 0)),
                "n_excluded_homonym": int(rc.get("excluded_homonym", 0)),
            }
        )
    summary_df = pd.DataFrame(summary_rows)

    strict_path = out_dir / "youth_protests_strict.csv"
    broad_path = out_dir / "youth_protests_broad_audit.csv"
    summary_path = out_dir / "youth_protests_filter_summary.csv"
    terms_path = out_dir / "term_hit_frequencies.csv"
    val_path = out_dir / "filter_audit_sample_blind.csv"
    manifest_path = out_dir / "run_manifest.json"

    df_strict.to_csv(strict_path, index=False, encoding="utf-8")
    df_broad.to_csv(broad_path, index=False, encoding="utf-8")
    summary_df.to_csv(summary_path, index=False, encoding="utf-8")
    term_df.to_csv(terms_path, index=False, encoding="utf-8")
    val_info = build_validation_sheet(df_all, val_path, n_strict=n_per_stratum, n_near_miss=n_per_stratum,
                                      n_no_match=n_per_stratum, seed=seed)

    rule_counts = df_all["match_rule"].value_counts().to_dict()
    lex_term_counts = {
        lang: sum(1 for ct in compiled_terms if ct.lang == lang)
        for lang in sorted(lexicon_paths.keys())
    }
    input_files = [posts_path, *sorted(lexicon_paths.values())]
    if enrich_path is not None and enrich_path.exists():
        input_files.append(enrich_path)

    manifest = write_run_manifest(
        manifest_path,
        stage="filter_youth_protests",
        seed=seed,
        input_files=input_files,
        extra={
            "lexicon_term_counts": lex_term_counts,
            "n_posts_input": len(df_all),
            "n_youth_protest_strict": len(df_strict),
            "share_strict": round(float(len(df_strict) / len(df_all)), 4) if len(df_all) else 0.0,
            "n_broad_including_general_protest": int(df_all["is_youth_protest_broad"].sum()),
            "match_rule_counts": rule_counts,
            "validation_sample": val_info,
            "outputs": {
                "youth_protests_strict": strict_path.as_posix(),
                "youth_protests_broad_audit": broad_path.as_posix(),
                "youth_protests_filter_summary": summary_path.as_posix(),
                "term_hit_frequencies": terms_path.as_posix(),
                "filter_audit_sample_blind": val_path.as_posix(),
            },
        },
    )
    print(
        f"[youth-filter] total={len(df_all)} strict={len(df_strict)} "
        f"({manifest['extra']['share_strict']:.1%}) "
        f"broad={manifest['extra']['n_broad_including_general_protest']} "
        f"rules={rule_counts}"
    )
    return manifest


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Build clean youth/Gen-Z protest dataset using academically structured DE/FR/IT lexicons."
    )
    parser.add_argument("--posts", type=Path, default=Path("artifacts/ingest/posts_clean.csv"))
    parser.add_argument("--enrich", type=Path, default=Path("artifacts/sentiment/sentiment_by_post.csv"))
    parser.add_argument("--lex-de", type=Path, default=DEFAULT_LEXICON_FILES["de"])
    parser.add_argument("--lex-fr", type=Path, default=DEFAULT_LEXICON_FILES["fr"])
    parser.add_argument("--lex-it", type=Path, default=DEFAULT_LEXICON_FILES["it"])
    parser.add_argument("--out-dir", type=Path, default=Path("artifacts/youth_protests"))
    parser.add_argument("--n-per-stratum", type=int, default=25, help="Audit sample: posts per language and match group")
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    run_filter(
        posts_path=args.posts,
        lexicon_paths={"de": args.lex_de, "fr": args.lex_fr, "it": args.lex_it},
        out_dir=args.out_dir,
        enrich_path=args.enrich,
        seed=args.seed,
    )


if __name__ == "__main__":
    main()
