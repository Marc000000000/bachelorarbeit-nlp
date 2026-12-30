from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path
from typing import Any

import pandas as pd

_ROOT = Path(__file__).resolve().parent.parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from reproducibility import set_global_seed, sha256_file, write_run_manifest  # noqa: E402
from src.common import detect_encoding_and_delim, match_actor  # noqa: E402
from src.config import ACTORS, DEFAULT_SEED, WINDOW_END_UTC, WINDOW_START_UTC  # noqa: E402

REQUIRED_POST_COLUMNS: tuple[str, ...] = (
    "mcl_url",
    "creation_time",
    "text",
    "post_owner.name",
)
RECOMMENDED_POST_COLUMNS: tuple[str, ...] = (
    "id",
    "lang",
    "content_type",
    "post_owner.username",
    "multimedia",
    "statistics.reaction_count",
    "statistics.like_count",
    "statistics.love_count",
    "statistics.haha_count",
    "statistics.angry_count",
    "statistics.sad_count",
    "statistics.comment_count",
    "statistics.share_count",
    "statistics.views",
)
REQUIRED_COMMENT_COLUMNS: tuple[str, ...] = (
    "text",
    "creation_time",
)
_MCL_ID_RE = re.compile(r"/facebook/post/([0-9]+)/?")


def _load_table(path: Path, columns: tuple[str, ...]) -> tuple[pd.DataFrame, list[str], str, str]:
    """Load only the needed columns; also returns all column names of the file."""
    if path.suffix.lower() == ".parquet":
        import pyarrow.parquet as pq

        header = list(pq.read_schema(path).names)
        # The first column keeps the row count correct if none of the wanted columns exists.
        use = [c for c in header if c in columns] or header[:1]
        return pd.read_parquet(path, columns=use), header, "parquet", "parquet"
    enc, delim = detect_encoding_and_delim(path)
    header = list(pd.read_csv(path, sep=delim, encoding=enc, nrows=0).columns)
    use = [c for c in header if c in columns] or header[:1]
    return pd.read_csv(path, sep=delim, encoding=enc, usecols=use, dtype=str), header, enc, delim


def classify_export_kind(columns: set[str], filename: str) -> str:
    low = filename.lower()
    if "comment" in low or ("parent_post_id" in columns or "post_id" in columns):
        return "comments"
    if {"mcl_url", "post_owner.name"}.issubset(columns):
        return "posts"
    return "unknown"


def validate_file_schema(path: Path) -> dict[str, Any]:
    """Validate file schema strictly without logging or exposing any row content or PII."""
    df, header, enc, delim = _load_table(path, ("mcl_url", "creation_time", "text", "lang", "multimedia"))
    col_set = set(header)
    kind = classify_export_kind(col_set, path.name)

    report: dict[str, Any] = {
        "file": path.name,
        "kind": kind,
        "encoding": enc,
        "delimiter": delim,
        "n_rows": len(df),
        "n_cols": len(header),
        "sha256": sha256_file(path),
        "missing_required_cols": [],
        "missing_recommended_cols": [],
        "mcl_url_exact_id_rate": None,
        "valid_utc_timestamp_rate": None,
        "date_min_utc": None,
        "date_max_utc": None,
        "null_rates_key_cols": {},
        "schema_ok": False,
    }

    if kind == "posts":
        missing_req = [c for c in REQUIRED_POST_COLUMNS if c not in col_set]
        missing_rec = [c for c in RECOMMENDED_POST_COLUMNS if c not in col_set]
        report["missing_required_cols"] = missing_req
        report["missing_recommended_cols"] = missing_rec
        if "mcl_url" in col_set and len(df):
            hits = df["mcl_url"].astype(str).str.extract(_MCL_ID_RE, expand=False).notna().sum()
            report["mcl_url_exact_id_rate"] = round(float(hits / len(df)), 4)
        report["schema_ok"] = len(missing_req) == 0
    elif kind == "comments":
        missing_req = [c for c in REQUIRED_COMMENT_COLUMNS if c not in col_set]
        report["missing_required_cols"] = missing_req
        report["schema_ok"] = len(missing_req) == 0
    else:
        report["missing_required_cols"] = ["unrecognized_schema"]
        report["schema_ok"] = False

    if "creation_time" in col_set and len(df):
        ts = pd.to_datetime(df["creation_time"], utc=True, errors="coerce")
        report["valid_utc_timestamp_rate"] = round(float(ts.notna().mean()), 4)
        if ts.notna().any():
            report["date_min_utc"] = ts.min().strftime("%Y-%m-%dT%H:%M:%SZ")
            report["date_max_utc"] = ts.max().strftime("%Y-%m-%dT%H:%M:%SZ")

    for k_col in ("text", "lang", "multimedia", "mcl_url"):
        if k_col in col_set and len(df):
            report["null_rates_key_cols"][k_col] = round(float(df[k_col].isna().mean()), 4)

    return report


def detect_actor_country_coverage(paths: list[Path]) -> dict[str, Any]:
    """Check which target countries/actors appear without exposing any raw account IDs."""
    found_actors: set[str] = set()
    found_countries: set[str] = set()

    for path in paths:
        df, header, _, _ = _load_table(path, ("post_owner.name", "post_owner.username"))
        if classify_export_kind(set(header), path.name) != "posts":
            continue
        empty = pd.Series(None, index=df.index, dtype=object)
        owners = set(zip(df.get("post_owner.name", empty), df.get("post_owner.username", empty)))
        for name, user in owners:
            actor = match_actor(name, user)
            if actor is not None:
                found_actors.add(actor.actor_id)
                found_countries.add(actor.country)

    all_actors = {a.actor_id for a in ACTORS}
    all_countries = {a.country for a in ACTORS}
    return {
        "found_countries": sorted(found_countries),
        "missing_countries": sorted(all_countries - found_countries),
        "found_actors": sorted(found_actors),
        "missing_actors": sorted(all_actors - found_actors),
    }


def write_mcl_export_spec(out_path: Path) -> Path:
    """Write a documented, sanctioned Meta Content Library export checklist (no scraping)."""
    spec = {
        "acquisition_policy": "Sanctioned Meta Content Library (MCL) UI/API export only. No scraping or auth bypass.",
        "analysis_window_utc": {"start": WINDOW_START_UTC, "end": WINDOW_END_UTC},
        "target_actors": [
            {"actor_id": a.actor_id, "country": a.country, "party": a.party, "display_name": a.display_name}
            for a in ACTORS
        ],
        "required_exports": {
            "posts": {
                "format": "CSV (UTF-8-SIG) or Parquet",
                "required_columns": list(REQUIRED_POST_COLUMNS),
                "recommended_columns": list(RECOMMENDED_POST_COLUMNS),
                "target_dir": ".data/ (posts CSVs)",
            },
            "comments": {
                "format": "CSV (UTF-8-SIG) or Parquet",
                "required_columns": ["comment_id or mcl_url", "parent post_id or mcl_url", "creation_time", "text"],
                "privacy_note": "Run src/00b_ingest_comments_and_pii.py immediately before any downstream analysis.",
                "target_dir": ".data/comments/",
            },
            "local_media_optional": {
                "format": "mp4/wav/jpg/png named by <true_post_id>_* or mapped via CSV",
                "policy": "Do not scrape expiring lookaside URLs; place only authorized local exports.",
                "target_dir": "data/media/",
            },
        },
        "snapshot_documentation_required": [
            "MCL export UTC timestamp (MCL_SNAPSHOT_UTC)",
            "Exact query/filter parameters used inside MCL",
            "SHA-256 hash recorded automatically via src/00_acquire_and_validate.py",
        ],
    }
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(spec, indent=2, ensure_ascii=False), encoding="utf-8")
    return out_path


def run_intake_validation(
    *,
    input_dir: Path,
    out_dir: Path,
    write_spec: bool = False,
    seed: int = DEFAULT_SEED,
) -> dict[str, Any]:
    set_global_seed(seed)
    out_dir.mkdir(parents=True, exist_ok=True)

    if write_spec:
        spec_path = write_mcl_export_spec(out_dir / "mcl_export_specification.json")
        print(f"[intake] Wrote sanctioned MCL export specification to {spec_path}")

    files = sorted(
        p for p in input_dir.rglob("*")
        if p.is_file() and p.suffix.lower() in {".csv", ".parquet"}
    ) if input_dir.exists() else []

    file_reports = [validate_file_schema(p) for p in files]
    coverage = detect_actor_country_coverage(files) if files else {
        "found_countries": [],
        "missing_countries": sorted({a.country for a in ACTORS}),
        "found_actors": [],
        "missing_actors": sorted({a.actor_id for a in ACTORS}),
    }

    posts_files = [r["file"] for r in file_reports if r["kind"] == "posts"]
    comment_files = [r["file"] for r in file_reports if r["kind"] == "comments"]
    all_ok = bool(file_reports) and all(r["schema_ok"] for r in file_reports)

    summary: dict[str, Any] = {
        "input_dir": input_dir.as_posix(),
        "n_files_found": len(file_reports),
        "n_posts_files": len(posts_files),
        "n_comment_files": len(comment_files),
        "all_schemas_valid": all_ok,
        "coverage": coverage,
        "files": file_reports,
    }
    report_path = out_dir / "schema_validation_report.json"
    report_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")

    manifest = write_run_manifest(
        out_dir / "intake_manifest.json",
        stage="acquire_and_validate",
        seed=seed,
        input_files=files,
        extra={
            "all_schemas_valid": all_ok,
            "n_posts_files": len(posts_files),
            "n_comment_files": len(comment_files),
            "coverage": coverage,
            "report_path": report_path.as_posix(),
        },
    )
    print(
        f"[intake] files={len(file_reports)} posts_files={len(posts_files)} "
        f"comment_files={len(comment_files)} valid={all_ok} "
        f"missing_countries={coverage['missing_countries']}"
    )
    return manifest


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Validate sanctioned MCL exports and generate intake manifest.")
    parser.add_argument("--input-dir", type=Path, default=Path(".data"))
    parser.add_argument("--out-dir", type=Path, default=Path("artifacts/intake"))
    parser.add_argument("--write-spec", action="store_true", help="Write MCL export query/schema specification JSON.")
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    run_intake_validation(
        input_dir=args.input_dir,
        out_dir=args.out_dir,
        write_spec=args.write_spec,
        seed=args.seed,
    )


if __name__ == "__main__":
    main()
