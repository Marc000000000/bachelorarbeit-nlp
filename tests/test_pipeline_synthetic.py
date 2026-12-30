from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

REPO_ROOT = Path(__file__).resolve().parent.parent


def _load(rel_path: str, name: str):
    spec = importlib.util.spec_from_file_location(name, REPO_ROOT / rel_path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _write_synthetic_mcl_csv(path: Path) -> None:
    rows = [
        # Valid DE protest / pluralism
        {
            "id": 123456789012345000.0,  # Intentionally rounded float64!
            "mcl_url": "https://www.facebook.com/demo/content-library/dataset/1111111111111111/facebook/post/9990000000000001/",
            "creation_time": "2026-10-10T10:00:00+00:00",
            "lang": "de",
            "content_type": "videos",
            "is_branded_content": False,
            "post_owner.name": "Alice Weidel",
            "post_owner.username": "alice_demo",
            "text": "Pluralismus und Meinungsfreiheit bei der Demonstration heute fuer die Zivilgesellschaft.",
            "multimedia": json.dumps([{"type": "video", "url": "https://example.invalid/vid1"}]),
            "statistics.reaction_count": 100,
            "statistics.like_count": 50,
            "statistics.care_count": 0,
            "statistics.love_count": 10,
            "statistics.haha_count": 5,
            "statistics.wow_count": 5,
            "statistics.sad_count": 10,
            "statistics.angry_count": 20,
            "statistics.comment_count": 15,
            "statistics.share_count": 7,
            "statistics.views": 1000,
        },
        # Duplicate of post 1 (same mcl_url ID)
        {
            "id": 123456789012345000.0,
            "mcl_url": "https://www.facebook.com/demo/content-library/dataset/1111111111111111/facebook/post/9990000000000001/",
            "creation_time": "2026-10-10T10:00:00+00:00",
            "lang": "de",
            "content_type": "videos",
            "is_branded_content": False,
            "post_owner.name": "Alice Weidel",
            "post_owner.username": "alice_demo",
            "text": "Duplicate row should be removed deterministically.",
            "multimedia": "",
            "statistics.reaction_count": 100,
            "statistics.like_count": 50,
            "statistics.care_count": 0,
            "statistics.love_count": 10,
            "statistics.haha_count": 5,
            "statistics.wow_count": 5,
            "statistics.sad_count": 10,
            "statistics.angry_count": 20,
            "statistics.comment_count": 15,
            "statistics.share_count": 7,
            "statistics.views": 1000,
        },
        # Out-of-window post (December 2026)
        {
            "id": 2.0,
            "mcl_url": "https://www.facebook.com/demo/content-library/dataset/1111111111111111/facebook/post/9990000000000002/",
            "creation_time": "2026-12-02T12:00:00+00:00",
            "lang": "de",
            "content_type": "photos",
            "is_branded_content": False,
            "post_owner.name": "Lars Klingbeil",
            "post_owner.username": "lars_demo",
            "text": "Dieser Beitrag liegt ausserhalb des Zeitfensters und muss gezaehlt werden.",
            "multimedia": "",
            "statistics.reaction_count": 10,
            "statistics.like_count": 10,
            "statistics.care_count": 0,
            "statistics.love_count": 0,
            "statistics.haha_count": 0,
            "statistics.wow_count": 0,
            "statistics.sad_count": 0,
            "statistics.angry_count": 0,
            "statistics.comment_count": 1,
            "statistics.share_count": 1,
            "statistics.views": 100,
        },
        # Short excluded post (<15 chars)
        {
            "id": 3.0,
            "mcl_url": "https://www.facebook.com/demo/content-library/dataset/1111111111111111/facebook/post/9990000000000003/",
            "creation_time": "2026-10-11T09:00:00+00:00",
            "lang": "fr",
            "content_type": "status",
            "is_branded_content": False,
            "post_owner.name": "Emmanuel Macron",
            "post_owner.username": "em_demo",
            "text": "Salut!",
            "multimedia": "",
            "statistics.reaction_count": 0,
            "statistics.like_count": 0,
            "statistics.care_count": 0,
            "statistics.love_count": 0,
            "statistics.haha_count": 0,
            "statistics.wow_count": 0,
            "statistics.sad_count": 0,
            "statistics.angry_count": 0,
            "statistics.comment_count": 0,
            "statistics.share_count": 0,
            "statistics.views": 10,
        },
    ]

    # Add synthetic parliamentarism / constitutionalism / pluralism posts across DE & FR
    templates = [
        ("Alice Weidel", "de", "2026-10-12T10:00:00+00:00", "Parlament Bundestag Regierung Opposition Abstimmung Gesetzgebung Mandat"),
        ("Lars Klingbeil", "de", "2026-10-13T10:00:00+00:00", "Verfassung Grundgesetz Rechtsstaat Gewaltenteilung Gericht Grundrechte"),
        ("Lars Klingbeil", "de", "2026-10-14T10:00:00+00:00", "Pluralismus Vielfalt Demonstration Protest Solidarität Menschenrechte"),
        ("Marine Le Pen", "fr", "2026-10-15T10:00:00+00:00", "Parlement gouvernement opposition élection vote majorité manifestation"),
        ("Marine Le Pen", "fr", "2026-10-16T10:00:00+00:00", "Constitution justice tribunal loi souveraineté république institution"),
        ("Emmanuel Macron", "fr", "2026-10-17T10:00:00+00:00", "Pluralisme diversité liberté société civile citoyens mobilisation"),
        ("Emmanuel Macron", "fr", "2026-10-18T10:00:00+00:00", "Parlement sénat députés démocratie législation scrutin gouvernement"),
        ("Jean-Luc Mélenchon", "fr", "2026-10-19T10:00:00+00:00", "Manifestation grève colère sociale protestation jeunesse droits humains"),
        ("Jean-Luc Mélenchon", "fr", "2026-10-20T10:00:00+00:00", "Constitution état de droit séparation des pouvoirs conseil constitutionnel"),
        ("Alice Weidel", "de", "2026-10-21T10:00:00+00:00", "Verfassungsgericht Rechtsstaat Grundgesetz Gesetz Kontrolle"),
        ("Lars Klingbeil", "de", "2026-10-22T10:00:00+00:00", "Bundestag Fraktion Koalition Debatte Verantwortung Demokratie"),
    ]
    for i, (owner, lang, ts, txt) in enumerate(templates, start=4):
        rows.append(
            {
                "id": float(i),
                "mcl_url": f"https://www.facebook.com/demo/content-library/dataset/1111111111111111/facebook/post/999000000000{i:04d}/",
                "creation_time": ts,
                "lang": lang,
                "content_type": "photos",
                "is_branded_content": False,
                "post_owner.name": owner,
                "post_owner.username": f"user_{i}",
                "text": txt,
                "multimedia": json.dumps([{"type": "photo", "url": f"https://example.invalid/img_{i}"}]),
                "statistics.reaction_count": 20 + i,
                "statistics.like_count": 10,
                "statistics.care_count": 1,
                "statistics.love_count": 2,
                "statistics.haha_count": 1,
                "statistics.wow_count": 1,
                "statistics.sad_count": 1,
                "statistics.angry_count": 4 + i,
                "statistics.comment_count": 5,
                "statistics.share_count": 2,
                "statistics.views": 250,
            }
        )

    pd.DataFrame(rows).to_csv(path, index=False, encoding="utf-8-sig")


def test_ingest_dedup_window_and_privacy(tmp_path: Path) -> None:
    ingest = _load("src/01_ingest_preprocess.py", "ingest_mod")
    csv_in = tmp_path / "synthetic_mcl.csv"
    _write_synthetic_mcl_csv(csv_in)
    out_dir = tmp_path / "artifacts" / "ingest"

    manifest = ingest.ingest_posts(input_paths=[csv_in], out_dir=out_dir, seed=42)
    audit = manifest["extra"]["audit"]

    assert audit["n_raw_rows"] == 15
    assert audit["n_duplicates_removed"] == 1
    assert audit["n_after_window"] == 1
    assert audit["n_excluded_short"] == 1
    assert audit["n_posts_clean"] == 12

    clean_df = pd.read_csv(out_dir / "posts_clean.csv", dtype={"true_post_id": str})
    # Exact string ID preserved despite float64 rounding in CSV `id`
    assert "9990000000000001" in set(clean_df["true_post_id"])
    # Reaction ratios computed with explicit denominator
    row0 = clean_df[clean_df["true_post_id"] == "9990000000000001"].iloc[0]
    assert row0["angry_ratio"] == pytest.approx(0.20)
    assert bool(row0["is_protest_keyword"]) is True

    # Media manifest must not contain raw URLs
    media_text = (out_dir / "media_manifest.csv").read_text(encoding="utf-8")
    assert "example.invalid" not in media_text
    assert (out_dir / "seed_dictionaries_de_fr_it.csv").exists()
    assert (out_dir / "corpus_overview.csv").exists()


def test_full_offline_pipeline_stages_01_04_05_06(tmp_path: Path) -> None:
    ingest = _load("src/01_ingest_preprocess.py", "ingest_mod")
    deductive = _load("src/04_deductive_classify.py", "deductive_mod")
    sentiment = _load("src/05_sentiment_bootstrap.py", "sentiment_mod")
    report = _load("src/06_visualize_report.py", "report_mod")

    csv_in = tmp_path / "synthetic_mcl.csv"
    _write_synthetic_mcl_csv(csv_in)
    art = tmp_path / "artifacts"

    ingest.ingest_posts(input_paths=[csv_in], out_dir=art / "ingest", seed=42)
    clean_df = pd.read_csv(art / "ingest" / "posts_clean.csv")
    n = len(clean_df)

    # Synthetic L2-normalized embeddings & 3 seed centroids aligned to text keywords
    rng = np.random.default_rng(42)
    dim = 12
    centroids = np.eye(3, dim, dtype=np.float32)
    emb = rng.normal(0.0, 0.15, size=(n, dim)).astype(np.float32)
    for i, txt in enumerate(clean_df["text"].tolist()):
        low = txt.lower()
        if "parlament" in low or "parlement" in low or "bundestag" in low:
            emb[i] += centroids[1] * 2.0
        elif "verfassung" in low or "constitution" in low or "grundgesetz" in low:
            emb[i] += centroids[2] * 2.0
        else:
            emb[i] += centroids[0] * 2.0
    emb /= np.linalg.norm(emb, axis=1, keepdims=True)

    emb_path = art / "embeddings" / "embeddings.npy"
    emb_path.parent.mkdir(parents=True, exist_ok=True)
    np.save(emb_path, emb)
    cent_path = tmp_path / "seed_centroids.npy"
    np.save(cent_path, centroids)

    # Stage 04
    ded_manifest = deductive.run_deductive_pipeline(
        posts_path=art / "ingest" / "posts_clean.csv",
        embeddings_path=emb_path,
        out_dir=art / "deductive",
        seed_centroids_path=cent_path,
        threshold_scope="global",
        sample_per_actor=2,
        seed=42,
    )
    assert ded_manifest["stage"] == "deductive_classify"
    assert (art / "deductive" / "robustness_classification.csv").exists()
    rob_df = pd.read_csv(art / "deductive" / "robustness_classification.csv")
    assert len(rob_df) == 9  # 3 percentiles x 3 deltas
    assert (art / "deductive" / "robustness_pmi.csv").exists()
    assert (art / "deductive" / "pmi_salience_by_actor.csv").exists()
    assert (art / "deductive" / "expanded_terms.csv").exists()

    # Double-blind check: coder sheet has NO model prediction column
    blind_df = pd.read_csv(art / "deductive" / "human_validation_sample.csv")
    key_df = pd.read_csv(art / "deductive" / "human_validation_key.csv")
    assert "dimension" not in blind_df.columns
    assert "dimension" in key_df.columns
    assert len(blind_df) == len(key_df)

    # Stage 05 (precomputed probs offline)
    probs = rng.dirichlet([1.0, 1.0, 1.0], size=n).astype(np.float32)
    probs_path = tmp_path / "probs.npy"
    np.save(probs_path, probs)

    sent_manifest = sentiment.run_sentiment_pipeline(
        posts_path=art / "deductive" / "posts_classified.csv",
        out_dir=art / "sentiment",
        precomputed_probs_path=probs_path,
        n_bootstrap=200,
        seed=42,
    )
    assert sent_manifest["stage"] == "sentiment_bootstrap"
    nss_df = pd.read_csv(art / "sentiment" / "sentiment_nss_bootstrap.csv")
    ov = nss_df[nss_df["group_level"] == "overall"].iloc[0]
    assert ov["nss"] == pytest.approx(ov["pos_share"] - ov["neg_share"], abs=1e-5)
    assert ov["nss_ci_low"] <= ov["nss_ci_high"]

    # Stage 06
    rep_manifest = report.generate_report(artifacts_dir=art, out_dir=art / "report", seed=42)
    assert len(rep_manifest["extra"]["charts"]) >= 2
    assert (art / "report" / "results_summary.md").exists()


def test_token_chunking_bounds() -> None:
    sentiment = _load("src/05_sentiment_bootstrap.py", "sentiment_mod")
    tokens = list(range(1000))
    chunks = sentiment.chunk_token_ids(tokens, max_tokens=450, stride=64)
    assert len(chunks) == 3
    assert all(len(c) <= 450 for c in chunks)
    assert chunks[0][0] == 0
    assert chunks[-1][-1] == 999
    # Overlap check
    assert chunks[0][-64:] == chunks[1][:64]
