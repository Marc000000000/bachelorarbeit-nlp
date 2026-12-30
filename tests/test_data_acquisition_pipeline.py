from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import pandas as pd

REPO_ROOT = Path(__file__).resolve().parent.parent


def _load(rel_path: str, name: str):
    spec = importlib.util.spec_from_file_location(name, REPO_ROOT / rel_path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_acquire_and_validate_schema_and_spec(tmp_path: Path) -> None:
    mod = _load("src/00_acquire_and_validate.py", "acquire_mod")
    in_dir = tmp_path / "exports"
    in_dir.mkdir()
    pd.DataFrame(
        [
            {
                "mcl_url": "https://www.facebook.com/demo/content-library/dataset/1111111111111111/facebook/post/9990000000000001/",
                "creation_time": "2026-10-15T12:00:00+00:00",
                "text": "Synthetic post about democracy and youth.",
                "post_owner.name": "Giorgia Meloni",
                "post_owner.username": "meloni_demo",
                "lang": "it",
            }
        ]
    ).to_csv(in_dir / "it_posts.csv", index=False, encoding="utf-8-sig")

    out_dir = tmp_path / "intake"
    manifest = mod.run_intake_validation(input_dir=in_dir, out_dir=out_dir, write_spec=True, seed=42)
    assert manifest["extra"]["all_schemas_valid"] is True
    assert manifest["extra"]["coverage"]["found_countries"] == ["IT"]
    assert "DE" in manifest["extra"]["coverage"]["missing_countries"]
    assert (out_dir / "mcl_export_specification.json").exists()
    report = json.loads((out_dir / "schema_validation_report.json").read_text(encoding="utf-8"))
    assert report["files"][0]["mcl_url_exact_id_rate"] == 1.0


def test_comments_ingest_pii_scrubbing_and_join(tmp_path: Path) -> None:
    mod = _load("src/00b_ingest_comments_and_pii.py", "comments_mod")
    posts_csv = tmp_path / "posts_clean.csv"
    pd.DataFrame(
        [
            {"true_post_id": "9990000000000001", "actor_id": "fr_macron", "country": "FR", "party": "RE"}
        ]
    ).to_csv(posts_csv, index=False, encoding="utf-8")

    comments_csv = tmp_path / "comments_raw.csv"
    pd.DataFrame(
        [
            {
                "comment_id": "1000000000000001",
                "parent_post_id": "9990000000000001",
                "author_id": "private_user_42",
                "creation_time": "2026-10-16T08:00:00+00:00",
                "text": "Hey @JohnDoe write me at test@example.org or +49 170 1234567 https://example.invalid Gen Z manif!",
            },
            # Duplicate
            {
                "comment_id": "1000000000000001",
                "parent_post_id": "9990000000000001",
                "author_id": "private_user_42",
                "creation_time": "2026-10-16T08:00:00+00:00",
                "text": "Duplicate row.",
            },
            # Orphan comment (no matching post)
            {
                "comment_id": "1000000000000002",
                "parent_post_id": "8880000000000009",
                "author_id": "private_user_99",
                "creation_time": "2026-10-17T08:00:00+00:00",
                "text": "Routine unrelated comment text here.",
            },
        ]
    ).to_csv(comments_csv, index=False, encoding="utf-8")

    out_dir = tmp_path / "comments_out"
    manifest = mod.ingest_comments(
        input_paths=[comments_csv],
        posts_clean_path=posts_csv,
        out_dir=out_dir,
        salt="unit_test_salt_only",
        seed=42,
    )
    audit = manifest["extra"]["audit"]
    assert audit["n_raw_comments"] == 3
    assert audit["n_duplicates_removed"] == 1
    assert audit["n_comments_clean"] == 2
    assert audit["n_matched_to_posts_before_short_filter"] == 1
    assert audit["n_protest_keyword_comments"] == 1
    assert audit["n_pii_redactions_applied"] >= 4

    out_text = (out_dir / "comments_clean_anon.csv").read_text(encoding="utf-8")
    assert "private_user_42" not in out_text
    assert "@JohnDoe" not in out_text
    assert "test@example.org" not in out_text
    assert "example.invalid" not in out_text
    assert "unit_test_salt_only" not in (out_dir / "run_manifest.json").read_text(encoding="utf-8")


def test_multimodal_graceful_fallback_and_dedup(tmp_path: Path) -> None:
    mod = _load("src/09_multimodal_extract.py", "mm_mod")
    posts_csv = tmp_path / "posts_clean.csv"
    pd.DataFrame(
        [{"true_post_id": "1111222233334444", "lang_meta": "de", "text": "Kurztext zur Demonstration."}]
    ).to_csv(posts_csv, index=False, encoding="utf-8")

    # Test deduplication helper (burned-in subtitles appearing in both ASR and OCR)
    merged = mod.deduplicate_text_segments(
        [
            "Wir demonstrieren heute fuer unsere Zukunft in Berlin",
            "Wir demonstrieren heute fuer unsere Zukunft in Berlin",
            "Neues Plakat mit Forderung nach Klimagerechtigkeit",
        ]
    )
    assert merged.count("Wir demonstrieren heute") == 1
    assert "Klimagerechtigkeit" in merged

    out_dir = tmp_path / "mm_out"
    manifest = mod.run_multimodal_pipeline(
        posts_path=posts_csv,
        media_dir=tmp_path / "no_media_here",
        out_dir=out_dir,
        run_lang=True,
        run_asr=True,
        run_ocr=True,
        run_vision=True,
        do_merge=True,
        seed=42,
    )
    assert manifest["extra"]["language_detection"]["status"] in {"ok", "pending_optional_package"}
    assert (out_dir / "posts_multimodal_merged.csv").exists()
    merged_df = pd.read_csv(out_dir / "posts_multimodal_merged.csv", dtype={"true_post_id": str})
    assert {"caption", "video_transcript", "ocr_text", "top_visual_motif", "text_combined_dedup"}.issubset(
        set(merged_df.columns)
    )
