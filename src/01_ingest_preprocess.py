from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
from collections import Counter
from importlib.util import find_spec
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

_ROOT = Path(__file__).resolve().parent.parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from reproducibility import set_global_seed, write_run_manifest  # noqa: E402
from src.common import detect_encoding_and_delim, match_actor, match_protest_keywords  # noqa: E402
from src.config import (  # noqa: E402
    DEFAULT_MIN_TEXT_CHARS,
    DEFAULT_SEED,
    SEED_DICTIONARIES,
    SEED_DICTIONARY_VERSION,
    WINDOW_END_UTC,
    WINDOW_START_UTC,
)

# Only these export columns are used; skipping the rest saves memory.
_EXPORT_COLUMNS = {
    "id", "mcl_url", "creation_time", "lang", "content_type", "is_branded_content", "post_owner.name",
    "post_owner.username", "text", "multimedia", "link_attachment.link", "statistics.views",
    *(f"statistics.{k}_count" for k in (
        "reaction", "like", "care", "love", "haha", "wow", "sad", "angry", "comment", "share")),
}
_MCL_POST_ID_RE = re.compile(r"/facebook/post/([0-9]+)/?")
_FALLBACK_ID_RE = re.compile(r"/([0-9]{8,})/?(?:\?|$)")


def extract_true_post_id(mcl_url: Any, fallback_id: Any = None) -> tuple[str, str]:
    """Reconstruct exact post ID string from mcl_url to prevent float64 rounding."""
    if pd.notna(mcl_url):
        url_str = str(mcl_url).strip()
        match = _MCL_POST_ID_RE.search(url_str)
        if match:
            return match.group(1), "mcl_url_exact"
        match_fb = _FALLBACK_ID_RE.search(url_str)
        if match_fb:
            return match_fb.group(1), "mcl_url_fallback"
    if pd.notna(fallback_id):
        val = str(fallback_id).strip()
        if val.endswith(".0"):
            val = val[:-2]
        # Scientific notation means the export already rounded the ID, so it identifies nothing.
        if val and not re.fullmatch(r"[0-9.]+[eE]\+?[0-9]+", val):
            return val, "csv_id_fallback"
    return "", "missing"


def map_actor(owner_name: Any, owner_username: Any) -> tuple[str, str, str, str]:
    """Map raw public account metadata to canonical actor metadata."""
    haystack = f"{'' if pd.isna(owner_name) else owner_name} {'' if pd.isna(owner_username) else owner_username}".lower()
    actor = match_actor(owner_name, owner_username)
    if actor is not None:
        return actor.actor_id, actor.display_name, actor.country, actor.party
    # Privacy-safe hashed fallback for any unexpected account
    digest = hashlib.sha256(haystack.strip().encode("utf-8")).hexdigest()[:8]
    return f"unknown_{digest}", f"Unknown ({digest})", "UNK", "UNK"


def parse_multimedia_cell(cell: Any) -> list[dict[str, str]]:
    """Parse JSON multimedia column into privacy-safe type + hashed reference dicts."""
    if pd.isna(cell):
        return []
    raw = str(cell).strip()
    if not raw:
        return []
    try:
        parsed = json.loads(raw)
    except json.JSONDecodeError:
        return []
    if isinstance(parsed, dict):
        parsed = [parsed]
    if not isinstance(parsed, list):
        return []
    items: list[dict[str, str]] = []
    for idx, entry in enumerate(parsed):
        if not isinstance(entry, dict):
            continue
        m_type = str(entry.get("type", "unknown")).strip().lower() or "unknown"
        url = str(entry.get("url", ""))
        url_hash = hashlib.sha256(url.encode("utf-8")).hexdigest()[:12] if url else ""
        items.append({"index": str(idx), "media_type": m_type, "media_ref_sha256_12": url_hash})
    return items


def export_seed_dictionary(out_path: Path) -> Path:
    rows = [
        {"seed_version": SEED_DICTIONARY_VERSION, "dimension": dimension, "lang": lang, "term": term}
        for dimension, lang_map in SEED_DICTIONARIES.items()
        for lang, terms in lang_map.items()
        for term in terms
    ]
    out_path.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(out_path, index=False, encoding="utf-8")
    return out_path


def _safe_num_series(df: pd.DataFrame, col: str) -> pd.Series:
    """Counts as numbers. A missing count stays missing: it is unknown, not zero."""
    if col not in df.columns:
        return pd.Series(np.nan, index=df.index, dtype=float)
    return pd.to_numeric(df[col], errors="coerce").astype(float)


def ingest_posts(
    *,
    input_paths: list[Path],
    out_dir: Path,
    start_utc: str = WINDOW_START_UTC,
    end_utc: str = WINDOW_END_UTC,
    min_text_chars: int = DEFAULT_MIN_TEXT_CHARS,
    seed: int = DEFAULT_SEED,
) -> dict[str, Any]:
    """Ingest, deduplicate, filter, and audit MCL Facebook post CSV exports."""
    set_global_seed(seed)
    out_dir.mkdir(parents=True, exist_ok=True)

    frames: list[pd.DataFrame] = []
    source_meta: list[dict[str, Any]] = []
    for path in input_paths:
        enc, delim = detect_encoding_and_delim(path)
        raw_cols = len(pd.read_csv(path, sep=delim, encoding=enc, nrows=0).columns)
        df = pd.read_csv(path, sep=delim, encoding=enc, low_memory=False, usecols=lambda c: c in _EXPORT_COLUMNS,
                         dtype={"id": str, "mcl_url": str, "text": str})
        df["_source_file"] = path.name
        frames.append(df)
        source_meta.append(
            {
                "file": path.name,
                "encoding": enc,
                "delimiter": delim,
                "rows": len(df),
                "cols": raw_cols,
            }
        )

    if not frames:
        raise ValueError("No input CSV files provided.")

    raw_df = pd.concat(frames, ignore_index=True)
    n_raw = len(raw_df)

    # Reconstruct exact post IDs strictly as strings
    id_pairs = [
        extract_true_post_id(url, fid)
        for url, fid in zip(
            raw_df.get("mcl_url", pd.Series(pd.NA, index=raw_df.index)),
            raw_df.get("id", pd.Series(pd.NA, index=raw_df.index)),
        )
    ]
    raw_df["true_post_id"] = [p[0] for p in id_pairs]
    raw_df["id_source"] = [p[1] for p in id_pairs]

    id_source_counts = raw_df["id_source"].value_counts().to_dict()

    # Deterministic deduplication by true_post_id (keep earliest row if exact id present)
    has_id = raw_df["true_post_id"].str.len() > 0
    df_with_id = raw_df[has_id].drop_duplicates(subset=["true_post_id"], keep="first")
    df_without_id = raw_df[~has_id].copy()
    # A placeholder keeps posts without a usable ID apart in every later join.
    df_without_id["true_post_id"] = [f"noid_{i:06d}" for i in range(1, len(df_without_id) + 1)]
    n_duplicates = int(has_id.sum() - len(df_with_id))
    dedup_df = pd.concat([df_with_id, df_without_id], ignore_index=True)

    # UTC timestamp parsing & strict analysis window filtering
    ts_start = pd.Timestamp(start_utc)
    ts_end = pd.Timestamp(end_utc)
    creation_utc = pd.to_datetime(
        dedup_df.get("creation_time", pd.Series(pd.NA, index=dedup_df.index)),
        utc=True,
        errors="coerce",
    )
    dedup_df["creation_time_utc"] = creation_utc.dt.strftime("%Y-%m-%dT%H:%M:%SZ")
    dedup_df["date_utc"] = creation_utc.dt.strftime("%Y-%m-%d")

    n_invalid_ts = int(creation_utc.isna().sum())
    n_before_window = int((creation_utc < ts_start).sum())
    n_after_window = int((creation_utc > ts_end).sum())
    in_window_mask = creation_utc.notna() & (creation_utc >= ts_start) & (creation_utc <= ts_end)
    df_win = dedup_df[in_window_mask].copy()

    # Canonical actor mapping (no raw owner IDs exposed)
    def column(name: str, default: Any = pd.NA) -> pd.Series:
        return df_win.get(name, pd.Series(default, index=df_win.index))

    owner_names, owner_users = column("post_owner.name"), column("post_owner.username")
    actor_tuples = [map_actor(n, u) for n, u in zip(owner_names, owner_users)]
    df_win["actor_id"] = [t[0] for t in actor_tuples]
    df_win["actor_name"] = [t[1] for t in actor_tuples]
    df_win["country"] = [t[2] for t in actor_tuples]
    df_win["party"] = [t[3] for t in actor_tuples]

    # Several accounts for one actor may be fan or party pages: worth a manual check.
    owners = pd.DataFrame({"actor": df_win["actor_id"], "account": owner_names.astype(str) + "|" + owner_users.astype(str)})
    accounts_per_actor = {str(k): int(v) for k, v in owners.groupby("actor")["account"].nunique().items()}
    n_unknown_actor = int(df_win["actor_id"].str.startswith("unknown_").sum())

    # Text normalization (keep raw caption separate; no silent loss of link text)
    df_win["text"] = column("text", "").fillna("").astype(str).str.replace(r"\s+", " ", regex=True).str.strip()
    df_win["text_char_len"] = df_win["text"].str.len().astype(int)
    df_win["word_count"] = df_win["text"].map(lambda s: len(s.split())).astype(int)
    for src, dst in (("lang", "lang_meta"), ("content_type", "content_type")):
        df_win[dst] = column(src, "unknown").fillna("unknown").astype(str).str.strip().str.lower()
    df_win["is_branded_content"] = column("is_branded_content", False).fillna(False).astype(bool)
    df_win["has_link_attachment"] = column("link_attachment.link").notna()

    # Reaction metrics & explicit denominator (Thesis_guidelines.txt)
    missing_counts: dict[str, int] = {}
    reactions = [f"{r}_count" for r in ("like", "care", "love", "haha", "wow", "sad", "angry")]
    for name in ("reaction_count", *reactions, "comment_count", "share_count", "views"):
        df_win[name] = _safe_num_series(df_win, f"statistics.{name}")
        missing_counts[name] = int(df_win[name].isna().sum())
    sum_individual = df_win[reactions].sum(axis=1, skipna=False)
    denom = np.where(df_win["reaction_count"] > 0, df_win["reaction_count"], sum_individual)
    df_win["reaction_denominator"] = denom
    for r_name in ("angry", "haha", "love", "sad"):
        df_win[f"{r_name}_ratio"] = np.where(
            denom > 0, df_win[f"{r_name}_count"] / denom, np.nan
        )

    # Privacy-safe multimedia manifest (no lookaside URLs stored!)
    packages = {"lingua_language_detector": "lingua", "faster_whisper": "faster_whisper", "easyocr": "easyocr"}
    available = {name: find_spec(module) is not None for name, module in packages.items()}
    asr, ocr = ("ready" if available[p] else "pending_optional_package" for p in ("faster_whisper", "easyocr"))
    status = {"video": (asr, ocr), "image": ("not_applicable", ocr), "other": ("unknown_type", "unknown_type")}
    media_rows: list[dict[str, Any]] = []
    media_counts: list[Counter[str]] = []
    for post_id, actor_id, country, cell in zip(
        df_win["true_post_id"], df_win["actor_id"], df_win["country"], column("multimedia")
    ):
        kinds: Counter[str] = Counter()
        for item in parse_multimedia_cell(cell):
            mtype = item["media_type"]
            kind = "video" if "video" in mtype else "image" if "photo" in mtype or "image" in mtype else "other"
            kinds[kind] += 1
            media_rows.append(
                {
                    "true_post_id": post_id,
                    "actor_id": actor_id,
                    "country": country,
                    "media_index": int(item["index"]),
                    "media_type": mtype,
                    "media_ref_sha256_12": item["media_ref_sha256_12"],
                    "asr_status": status[kind][0],
                    "ocr_status": status[kind][1],
                }
            )
        media_counts.append(kinds)
    df_win["n_images"] = [k["image"] for k in media_counts]
    df_win["n_videos"] = [k["video"] for k in media_counts]

    # Protest keyword subset tagging
    protest_matches = [match_protest_keywords(t) for t in df_win["text"]]
    df_win["is_protest_keyword"] = [m[0] for m in protest_matches]
    df_win["matched_protest_terms"] = [";".join(m[1]) for m in protest_matches]

    # Exclusion flag for short/empty posts (< min_text_chars without transcript/OCR)
    df_win["is_excluded_short"] = df_win["text_char_len"] < min_text_chars
    n_excluded_short = int(df_win["is_excluded_short"].sum())

    # Sort deterministically
    df_win = df_win.sort_values(
        by=["creation_time_utc", "actor_id", "true_post_id"], kind="mergesort"
    ).reset_index(drop=True)

    clean_cols = [
        "true_post_id",
        "id_source",
        "actor_id",
        "actor_name",
        "country",
        "party",
        "creation_time_utc",
        "date_utc",
        "lang_meta",
        "content_type",
        "is_branded_content",
        "has_link_attachment",
        "text",
        "text_char_len",
        "word_count",
        "n_images",
        "n_videos",
        "reaction_count",
        "reaction_denominator",
        "like_count",
        "care_count",
        "love_count",
        "haha_count",
        "wow_count",
        "sad_count",
        "angry_count",
        "comment_count",
        "share_count",
        "views",
        "angry_ratio",
        "haha_ratio",
        "love_ratio",
        "sad_ratio",
        "is_protest_keyword",
        "matched_protest_terms",
        "is_excluded_short",
        "_source_file",
    ]
    df_clean = df_win[~df_win["is_excluded_short"]][clean_cols].copy()
    df_excluded = df_win[df_win["is_excluded_short"]][
        ["true_post_id", "actor_id", "country", "date_utc", "content_type", "text_char_len", "n_images", "n_videos"]
    ].copy()

    # Build corpus overview table (analog Table A1)
    overview_rows: list[dict[str, Any]] = []
    for actor_id, grp_all in df_win.groupby("actor_id", sort=True):
        grp_clean = grp_all[~grp_all["is_excluded_short"]]
        vocab = set()
        for t in grp_clean["text"]:
            vocab.update(re.findall(r"[a-zA-ZÀ-ÿ]{3,}", t.lower()))
        overview_rows.append(
            {
                "actor_id": actor_id,
                "actor_name": grp_all["actor_name"].iloc[0],
                "country": grp_all["country"].iloc[0],
                "party": grp_all["party"].iloc[0],
                "posts_in_window": len(grp_all),
                "posts_excluded_short": int(grp_all["is_excluded_short"].sum()),
                "posts_clean": len(grp_clean),
                "protest_keyword_posts": int(grp_clean["is_protest_keyword"].sum()),
                "protest_keyword_share": round(
                    float(grp_clean["is_protest_keyword"].mean()) if len(grp_clean) else 0.0, 4
                ),
                "total_words": int(grp_clean["word_count"].sum()),
                "mean_words_per_post": round(
                    float(grp_clean["word_count"].mean()) if len(grp_clean) else 0.0, 2
                ),
                "vocab_size": len(vocab),
                "n_images": int(grp_all["n_images"].sum()),
                "n_videos": int(grp_all["n_videos"].sum()),
                "total_reactions": int(grp_clean["reaction_denominator"].sum()),
                "total_comments": int(grp_clean["comment_count"].sum()),
                "date_min_utc": str(grp_all["date_utc"].min()),
                "date_max_utc": str(grp_all["date_utc"].max()),
            }
        )

    posts_clean_path = out_dir / "posts_clean.csv"
    excluded_path = out_dir / "excluded_short_posts_audit.csv"
    overview_path = out_dir / "corpus_overview.csv"
    media_manifest_path = out_dir / "media_manifest.csv"
    seed_dict_path = out_dir / "seed_dictionaries_de_fr_it.csv"
    audit_path = out_dir / "exclusion_audit.json"
    manifest_path = out_dir / "run_manifest.json"

    df_clean.to_csv(posts_clean_path, index=False, encoding="utf-8")
    df_excluded.to_csv(excluded_path, index=False, encoding="utf-8")
    pd.DataFrame(overview_rows).to_csv(overview_path, index=False, encoding="utf-8")
    pd.DataFrame(media_rows).to_csv(media_manifest_path, index=False, encoding="utf-8")
    export_seed_dictionary(seed_dict_path)

    audit: dict[str, Any] = {
        "window_start_utc": start_utc,
        "window_end_utc": end_utc,
        "min_text_chars": min_text_chars,
        "n_raw_rows": n_raw,
        "n_duplicates_removed": n_duplicates,
        "n_invalid_timestamps": n_invalid_ts,
        "n_before_window": n_before_window,
        "n_after_window": n_after_window,
        "n_in_window": len(df_win),
        "n_excluded_short": n_excluded_short,
        "n_posts_clean": len(df_clean),
        "n_protest_keyword_posts": int(df_clean["is_protest_keyword"].sum()),
        "n_media_items": len(media_rows),
        "n_posts_without_id": int((~has_id).sum()),
        "n_unknown_actor_posts": n_unknown_actor,
        "n_accounts_per_actor": accounts_per_actor,
        "n_missing_counts": missing_counts,
        "id_source_counts": id_source_counts,
        "lang_meta_counts_clean": df_clean["lang_meta"].value_counts().to_dict(),
        "optional_packages_available": available,
        "source_files": source_meta,
    }
    audit_path.write_text(json.dumps(audit, indent=2, ensure_ascii=False), encoding="utf-8")

    manifest = write_run_manifest(
        manifest_path,
        stage="ingest_preprocess",
        seed=seed,
        input_files=input_paths,
        extra={
            "audit": audit,
            "outputs": {
                "posts_clean": posts_clean_path.as_posix(),
                "corpus_overview": overview_path.as_posix(),
                "media_manifest": media_manifest_path.as_posix(),
                "seed_dictionaries": seed_dict_path.as_posix(),
                "exclusion_audit": audit_path.as_posix(),
            },
        },
    )
    print(
        f"[ingest] raw={n_raw} dedup_removed={n_duplicates} "
        f"out_of_window={n_before_window + n_after_window} "
        f"excluded_short={n_excluded_short} clean={len(df_clean)} "
        f"protest_kw={int(df_clean['is_protest_keyword'].sum())} media={len(media_rows)}"
    )
    if n_unknown_actor:
        print(f"[ingest] HINWEIS: {n_unknown_actor} Posts gehoeren zu keinem der neun Akteure (actor_id unknown_*).")
    return manifest


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Ingest and preprocess MCL Facebook CSV exports.")
    parser.add_argument("--input-dir", type=Path, default=Path(".data"), help="Directory containing MCL CSVs")
    parser.add_argument("--inputs", type=Path, nargs="+", default=None, help="Explicit CSV paths (overrides --input-dir)")
    parser.add_argument("--out-dir", type=Path, default=Path("artifacts/ingest"))
    parser.add_argument("--start-utc", type=str, default=WINDOW_START_UTC)
    parser.add_argument("--end-utc", type=str, default=WINDOW_END_UTC)
    parser.add_argument("--min-text-chars", type=int, default=DEFAULT_MIN_TEXT_CHARS)
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.inputs:
        input_paths = sorted(args.inputs)
    else:
        input_paths = sorted(args.input_dir.glob("*.csv"))
    if not input_paths:
        raise FileNotFoundError(f"No CSV files found in {args.input_dir}")
    ingest_posts(
        input_paths=input_paths,
        out_dir=args.out_dir,
        start_utc=args.start_utc,
        end_utc=args.end_utc,
        min_text_chars=args.min_text_chars,
        seed=args.seed,
    )


if __name__ == "__main__":
    main()
