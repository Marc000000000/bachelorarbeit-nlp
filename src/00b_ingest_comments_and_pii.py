from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import secrets
import sys
from pathlib import Path
from typing import Any

import pandas as pd

_ROOT = Path(__file__).resolve().parent.parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from reproducibility import set_global_seed, write_run_manifest  # noqa: E402
from src.common import detect_encoding_and_delim, match_protest_keywords  # noqa: E402
from src.config import DEFAULT_SEED, WINDOW_END_UTC, WINDOW_START_UTC  # noqa: E402

_MENTION_RE = re.compile(r"@[A-Za-z0-9_.\-À-ÿ]+")
_EMAIL_RE = re.compile(r"\b[A-Za-z0-9._%+\-]+@[A-Za-z0-9.\-]+\.[A-Za-z]{2,}\b")
_URL_RE = re.compile(r"https?://\S+|www\.\S+", flags=re.IGNORECASE)
_PHONE_RE = re.compile(r"(?<!\w)(?:\+?\d[\d\s\-()/]{7,}\d)(?!\w)")
_MCL_POST_ID_RE = re.compile(r"/facebook/post/([0-9]+)/?")
_COMMENT_ID_RE = re.compile(r"(?:/comment/|[?&]comment_id=)([0-9]+)")
_DATE_RE = re.compile(r"\d{4}([\-/])\d{1,2}\1\d{1,2}|\d{1,2}([\-/])\d{1,2}\2\d{4}|(?:19|20)\d{2}\s?[\-/]\s?(?:19|20)\d{2}")
_THOUSANDS_RE = re.compile(r"[1-9]\d{0,2}(?: \d{3})+")
_UNIT_RE = re.compile(r"\s*(?:€|\$|%|euros?\b|eur\b|mio\b|menschen\b|personnes\b|persone\b)", flags=re.IGNORECASE)
# Only these columns are loaded: names and other personal columns never enter memory.
_COLUMNS = {
    "comment_url", "comment_id", "id", "mcl_url", "parent_post_id", "post_id", "creation_time", "text",
    "author_id", "comment_owner.id", "author_name",
}


def _phone_token(m: re.Match[str]) -> str:
    """Dates, year ranges and grouped amounts look like phone numbers but are kept."""
    s = m.group(0).strip()
    if _DATE_RE.fullmatch(s):
        return m.group(0)
    if _THOUSANDS_RE.fullmatch(s) and (s.endswith(" 000") or _UNIT_RE.match(m.string, m.end())):
        return m.group(0)
    return "[PHONE]"


def scrub_pii_text(text: str) -> tuple[str, int]:
    """Redact emails, URLs, @mentions, and phone-like sequences from comment text."""
    s = str(text)
    redactions = 0
    for pattern, token in (
        (_EMAIL_RE, "[EMAIL]"),
        (_URL_RE, "[URL]"),
        (_MENTION_RE, "@USER"),
    ):
        s, count = pattern.subn(token, s)
        redactions += count
    before = s.count("[PHONE]")
    s = _PHONE_RE.sub(_phone_token, s)
    redactions += s.count("[PHONE]") - before
    s = re.sub(r"\s+", " ", s).strip()
    return s, redactions


def pseudonymize_id(raw_value: Any, salt: str) -> str:
    """Return a deterministic salted SHA-256 pseudonym (16 hex chars) or empty marker."""
    if pd.isna(raw_value) or not str(raw_value).strip():
        return "anon_unknown"
    payload = f"{salt}::{str(raw_value).strip()}".encode("utf-8")
    return "anon_" + hashlib.sha256(payload).hexdigest()[:16]


def _clean_id(value: Any) -> str:
    """ID as text. Values in scientific notation are already rounded and therefore useless."""
    if value is None or value != value:
        return ""
    val = str(value).strip()
    val = val[:-2] if val.endswith(".0") else val
    return "" if re.fullmatch(r"[0-9.]+[eE]\+?[0-9]+", val) else val


def _extract_id_str(mcl_url: Any, fallback_id: Any) -> str:
    if pd.notna(mcl_url):
        m = _MCL_POST_ID_RE.search(str(mcl_url))
        if m:
            return m.group(1)
    return _clean_id(fallback_id)


def _extract_comment_id(comment_url: Any, comment_id: Any) -> str:
    """The explicit ID wins; a link to the post alone does not identify a comment."""
    val = _clean_id(comment_id)
    if val or pd.isna(comment_url):
        return val
    m = _COMMENT_ID_RE.search(str(comment_url))
    return m.group(1) if m else ""


def _read_table(path: Path) -> pd.DataFrame:
    if path.suffix.lower() == ".parquet":
        import pyarrow.parquet as pq

        return pd.read_parquet(path, columns=[c for c in pq.read_schema(path).names if c in _COLUMNS])
    enc, delim = detect_encoding_and_delim(path)
    # dtype=str: one empty ID would otherwise turn the whole column into rounded floats.
    return pd.read_csv(path, sep=delim, encoding=enc, dtype=str, usecols=lambda c: c in _COLUMNS)


def ingest_comments(
    *,
    input_paths: list[Path],
    posts_clean_path: Path | None,
    out_dir: Path,
    start_utc: str = WINDOW_START_UTC,
    end_utc: str = WINDOW_END_UTC,
    min_text_chars: int = 5,
    salt: str | None = None,
    seed: int = DEFAULT_SEED,
) -> dict[str, Any]:
    """Ingest, deduplicate, PII-scrub, filter, and join comments to cleaned posts."""
    set_global_seed(seed)
    out_dir.mkdir(parents=True, exist_ok=True)

    # Never log the salt value!
    env_salt = os.environ.get("PII_HASH_SALT", "").strip()
    effective_salt = salt if salt is not None else (env_salt or secrets.token_hex(16))
    salt_source = "arg" if salt is not None else ("env_PII_HASH_SALT" if env_salt else "ephemeral_random")

    frames = [_read_table(p) for p in input_paths]
    raw_df = pd.concat(frames, ignore_index=True)
    n_raw = len(raw_df)

    # Exact string IDs for comment and parent post
    c_ids = [
        _extract_comment_id(u, cid)
        for u, cid in zip(
            raw_df.get("comment_url", pd.Series(pd.NA, index=raw_df.index)),
            raw_df.get("comment_id", raw_df.get("id", pd.Series(pd.NA, index=raw_df.index))),
        )
    ]
    p_ids = [
        _extract_id_str(u, pid)
        for u, pid in zip(
            raw_df.get("mcl_url", pd.Series(pd.NA, index=raw_df.index)),
            raw_df.get("parent_post_id", raw_df.get("post_id", pd.Series(pd.NA, index=raw_df.index))),
        )
    ]
    raw_df["true_comment_id"] = c_ids
    raw_df["true_post_id"] = p_ids

    # Deterministic dedup by comment ID
    has_cid = raw_df["true_comment_id"].str.len() > 0
    dedup_df = pd.concat(
        [raw_df[has_cid].drop_duplicates(subset=["true_comment_id"], keep="first"), raw_df[~has_cid]],
        ignore_index=True,
    )
    n_dups = int(n_raw - len(dedup_df))

    # Strict UTC window filter
    ts = pd.to_datetime(
        dedup_df.get("creation_time", pd.Series(pd.NA, index=dedup_df.index)),
        utc=True,
        errors="coerce",
    )
    dedup_df["creation_time_utc"] = ts.dt.strftime("%Y-%m-%dT%H:%M:%SZ")
    dedup_df["date_utc"] = ts.dt.strftime("%Y-%m-%d")
    in_win = ts.notna() & (ts >= pd.Timestamp(start_utc)) & (ts <= pd.Timestamp(end_utc))
    n_out_of_window = int((~in_win).sum())
    df_win = dedup_df[in_win].copy()

    # PII scrubbing & author pseudonymization (raw author columns are dropped!)
    author_src = df_win.get(
        "author_id",
        df_win.get("comment_owner.id", df_win.get("author_name", pd.Series(pd.NA, index=df_win.index))),
    )
    df_win["author_hash"] = [pseudonymize_id(v, effective_salt) for v in author_src]

    scrubbed = [scrub_pii_text(t) for t in df_win.get("text", pd.Series("", index=df_win.index)).fillna("")]
    df_win["text"] = [s[0] for s in scrubbed]
    total_redactions = int(sum(s[1] for s in scrubbed))
    df_win["text_char_len"] = df_win["text"].str.len().astype(int)

    # Protest keyword subset flag (enables before/after comparison on comments!)
    pm = [match_protest_keywords(t) for t in df_win["text"]]
    df_win["is_protest_keyword"] = [m[0] for m in pm]
    df_win["matched_protest_terms"] = [";".join(m[1]) for m in pm]

    # Join metadata from cleaned posts (never dropping orphans silently)
    n_matched_posts = 0
    if posts_clean_path is not None and posts_clean_path.exists():
        posts_df = pd.read_csv(
            posts_clean_path,
            dtype={"true_post_id": str},
            usecols=["true_post_id", "actor_id", "country", "party"],
        )
        df_win = df_win.merge(posts_df, on="true_post_id", how="left")
        n_matched_posts = int(df_win["actor_id"].notna().sum())
        df_win["post_matched"] = df_win["actor_id"].notna()
    else:
        df_win["post_matched"] = False

    keep_mask = df_win["text_char_len"] >= min_text_chars
    n_excluded_short = int((~keep_mask).sum())
    df_clean = df_win[keep_mask].copy()

    out_cols = [
        c
        for c in (
            "true_comment_id",
            "true_post_id",
            "post_matched",
            "actor_id",
            "country",
            "party",
            "author_hash",
            "creation_time_utc",
            "date_utc",
            "text",
            "text_char_len",
            "is_protest_keyword",
            "matched_protest_terms",
        )
        if c in df_clean.columns
    ]
    out_csv = out_dir / "comments_clean_anon.csv"
    df_clean[out_cols].to_csv(out_csv, index=False, encoding="utf-8")

    audit = {
        "window_start_utc": start_utc,
        "window_end_utc": end_utc,
        "salt_source": salt_source,
        "n_raw_comments": n_raw,
        "n_duplicates_removed": n_dups,
        "n_without_comment_id": int((~has_cid).sum()),
        "n_without_post_id": int((raw_df["true_post_id"].str.len() == 0).sum()),
        "n_out_of_window": n_out_of_window,
        "n_excluded_short": n_excluded_short,
        "n_comments_clean": len(df_clean),
        "n_matched_to_posts_before_short_filter": n_matched_posts,
        "n_protest_keyword_comments": int(df_clean["is_protest_keyword"].sum()),
        "n_pii_redactions_applied": total_redactions,
    }
    audit_path = out_dir / "comments_audit.json"
    audit_path.write_text(json.dumps(audit, indent=2, ensure_ascii=False), encoding="utf-8")

    input_files = list(input_paths)
    if posts_clean_path is not None and posts_clean_path.exists():
        input_files.append(posts_clean_path)

    manifest = write_run_manifest(
        out_dir / "run_manifest.json",
        stage="ingest_comments_and_pii",
        seed=seed,
        input_files=input_files,
        extra={
            "audit": audit,
            "outputs": {"comments_clean_anon": out_csv.as_posix(), "audit": audit_path.as_posix()},
        },
    )
    print(
        f"[comments] raw={n_raw} dedup={n_dups} clean={len(df_clean)} "
        f"pii_redactions={total_redactions} protest_kw={audit['n_protest_keyword_comments']}"
    )
    return manifest


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Ingest, PII-anonymize, and join MCL comments to posts.")
    parser.add_argument("--input-dir", type=Path, default=Path(".data/comments"))
    parser.add_argument("--posts-clean", type=Path, default=Path("artifacts/ingest/posts_clean.csv"))
    parser.add_argument("--out-dir", type=Path, default=Path("artifacts/comments"))
    parser.add_argument("--start-utc", type=str, default=WINDOW_START_UTC)
    parser.add_argument("--end-utc", type=str, default=WINDOW_END_UTC)
    parser.add_argument("--min-text-chars", type=int, default=5)
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    files = sorted(
        p for p in args.input_dir.glob("*")
        if p.is_file() and p.suffix.lower() in {".csv", ".parquet"}
    ) if args.input_dir.exists() else []
    if not files:
        print(f"[comments] No comment CSV/Parquet files found in {args.input_dir}. Nothing to do.")
        return
    ingest_comments(
        input_paths=files,
        posts_clean_path=args.posts_clean,
        out_dir=args.out_dir,
        start_utc=args.start_utc,
        end_utc=args.end_utc,
        min_text_chars=args.min_text_chars,
        seed=args.seed,
    )


if __name__ == "__main__":
    main()
