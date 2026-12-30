"""Regression tests: exact IDs, filter gaps, missing values, caches. All data are synthetic."""
from __future__ import annotations

import itertools
import unicodedata
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src.common import ROOT, RowCache, bootstrap_ratio, l2_normalize, load_stage, match_actor, umap_2d

POST = "123456789012345678"
IDS = [f"90000000000000{i:03d}" for i in range(1, 21)]


def ingest_comments(tmp_path: Path, rows: list[dict]) -> tuple[pd.DataFrame, dict]:
    src = tmp_path / "comments.csv"
    pd.DataFrame(rows).to_csv(src, index=False)
    m = load_stage("00b_ingest_comments_and_pii").ingest_comments(input_paths=[src], posts_clean_path=None, out_dir=tmp_path / "c", salt="x")
    return pd.read_csv(tmp_path / "c" / "comments_clean_anon.csv", dtype=str), m["extra"]["audit"]


def comment(cid: str, **extra: str) -> dict:
    return {"comment_id": cid, "parent_post_id": POST, "creation_time": "2026-10-01T10:00:00Z", "text": "Ein Beispielkommentar", **extra}


# --- IDs -----------------------------------------------------------------------------------

def test_one_empty_comment_id_does_not_round_all_others(tmp_path: Path) -> None:
    df, audit = ingest_comments(tmp_path, [*map(comment, IDS), comment("", parent_post_id="")])
    assert len(df) == 21 and set(IDS) <= set(df["true_comment_id"].dropna())
    assert (df["true_post_id"] == POST).sum() == 20
    assert audit["n_without_comment_id"] == 1 and audit["n_without_post_id"] == 1


def test_post_link_in_comment_url_is_no_comment_id(tmp_path: Path) -> None:
    url = f"https://x.example/facebook/post/{POST}/"
    df, _ = ingest_comments(tmp_path, [comment(i, comment_url=url) for i in IDS])
    assert len(df) == 20
    df, _ = ingest_comments(tmp_path, [comment("", comment_url=f"{url}?comment_id={i}") for i in IDS])
    assert sorted(df["true_comment_id"]) == IDS
    df, _ = ingest_comments(tmp_path, [comment("9e+16"), comment("9e+16")])  # Rounded by the export: keep both.
    assert len(df) == 2


def raw_post(i: int, **extra: object) -> dict:
    return {"mcl_url": f"https://x.example/facebook/post/{int(POST) + i}/", "id": None, "creation_time": "2026-10-01T10:00:00Z",
            "post_owner.name": "Alice Weidel", "post_owner.username": None, "text": f"Ein synthetischer Beitrag Nummer {i}",
            "statistics.reaction_count": 10, "statistics.angry_count": 5, **extra}


def test_posts_without_id_and_missing_counts(tmp_path: Path) -> None:
    src = tmp_path / "p.csv"
    pd.DataFrame([raw_post(0), raw_post(1, mcl_url=None), raw_post(2, **{"statistics.angry_count": None}),
                  raw_post(3, **{"post_owner.name": "Brigitte Macron"})]).to_csv(src, index=False)
    before = src.read_bytes()
    audit = load_stage("01_ingest_preprocess").ingest_posts(input_paths=[src], out_dir=tmp_path / "i")["extra"]["audit"]
    assert src.read_bytes() == before  # The original export is never touched.
    df = pd.read_csv(tmp_path / "i" / "posts_clean.csv", dtype={"true_post_id": str}).set_index("true_post_id")
    assert {POST, str(int(POST) + 2), "noid_000001"} <= set(df.index)
    assert df.loc[POST, "angry_ratio"] == 0.5
    assert np.isnan(df.loc[str(int(POST) + 2), "angry_count"]) and np.isnan(df.loc[str(int(POST) + 2), "angry_ratio"])
    assert audit["n_unknown_actor_posts"] == 1 and audit["n_missing_counts"]["angry_count"] == 1


@pytest.mark.parametrize("name,user,expected", [
    ("Emmanuel Macron", None, "fr_macron"), ("Jean-Luc Mélenchon", None, "fr_melenchon"), (None, "MarineLePen", "fr_lepen"),
    ("Lars Klingbeil", float("nan"), "de_klingbeil"), ("Giorgia Meloni", "", "it_meloni"),
    ("Brigitte Macron", None, None), ("Jean-Luc Beispiel", None, None), ("Marion Maréchal Le Pen", None, None),
])
def test_actor_needs_full_name(name: object, user: object, expected: str | None) -> None:
    hit = match_actor(name, user)
    assert (hit.actor_id if hit else None) == expected


# --- word lists ----------------------------------------------------------------------------

@pytest.fixture(scope="module")
def rule():
    f = load_stage("10_filter_youth_protests")
    terms = f.load_lexicons({k: ROOT / v for k, v in f.DEFAULT_LEXICON_FILES.items()})
    return lambda t: f.evaluate_text(t, terms)


@pytest.mark.parametrize("text", [
    "Schulstreik in vielen Städten", "Jugend im Generalstreik", "Massenproteste der Jugend", "Großdemo der Studierenden",
    "Junge Leute gehen auf die Strasse", "Les lycéennes sont en grève", "Les jeunes manifestent à Paris", "Les jeunes ont manifesté",
    "La jeunesse manifeste", "I giovani manifestano a Roma", "Gli studenti hanno manifestato",
])
def test_filter_finds_inflected_and_compound_forms(rule, text: str) -> None:
    for variant in (text, unicodedata.normalize("NFD", text)):
        assert rule(variant)["is_youth_protest_strict"], variant


@pytest.mark.parametrize("text", [
    "Die protestantische Jugend feiert", "La jeunesse protestante se réunit", "Un manifeste pour les jeunes",
    "Haushalt und Rente im Bundestag", "Occupazione giovanile in crescita",
])
def test_filter_ignores_homonyms(rule, text: str) -> None:
    assert not rule(text)["is_youth_protest_strict"]


def test_typographic_apostrophe_is_matched() -> None:
    label = load_stage("04_deductive_classify").keyword_baseline_classify
    assert label(["liberté d'expression", "liberté d\u2019expression"]) == ["pluralism", "pluralism"]


@pytest.mark.parametrize("text,redacted", [
    ("Demo am 2026-11-15 um 14 Uhr", False), ("am 15-11-2026 dort", False), ("in 2026-2027 geplant", False), ("Kosten von 10 000 000 Euro", False),
    ("Ruf an: 0151 23456789", True), ("+49 170 1234567", True), ("333 123 4567", True), ("tel 612 345 678", True),
])
def test_phone_numbers_but_not_dates_are_redacted(text: str, redacted: bool) -> None:
    out, n = load_stage("00b_ingest_comments_and_pii").scrub_pii_text(text)
    assert ("[PHONE]" in out) is redacted and n == int(redacted)


# --- statistics: economical versions give the same numbers ---------------------------------

def test_single_day_has_no_confidence_interval() -> None:
    lo, hi, g = load_stage("05_sentiment_bootstrap").cluster_bootstrap_nss_ci(np.array(["positive"] * 3), np.array(["d"] * 3))
    assert np.isnan(lo) and np.isnan(hi) and g == 1


def test_block_size_does_not_change_the_bootstrap() -> None:
    s, c = np.random.default_rng(0).normal(size=30), np.full(30, 4.0)
    idx = np.random.default_rng(7).integers(0, 30, size=(500, 30))
    plain = s[idx].sum(axis=1) / c[idx].sum(axis=1)
    for cells in (31, 700, 10**6):
        assert bootstrap_ratio(s, c, n_boot=500, seed=7, max_cells=cells) == pytest.approx(plain)


def test_memory_bounded_similarity_matches_direct_computation(monkeypatch: pytest.MonkeyPatch) -> None:
    m = load_stage("12_similarity_tests")
    rng = np.random.default_rng(1)
    emb = l2_normalize(rng.normal(size=(60, 8)))
    order = np.argsort(np.random.default_rng(3).random((200, 60)), axis=1)[:, :9]
    direct = l2_normalize(np.stack([emb[o].sum(axis=0) for o in order]))
    monkeypatch.setattr(m, "MAX_CELLS", 500)
    assert m._random_centroids(emb, 9, 200, np.random.default_rng(3)) == pytest.approx(direct, abs=1e-5)

    df = pd.DataFrame({"actor_id": ["a", "b"] * 30, "date_utc": [f"2026-10-{1 + i // 6:02d}" for i in range(60)]})
    small = (m.similarity_bootstrap(df, emb, n_boot=200, seed=5), m.cohesion(df, emb, n_boot=200, seed=5))
    monkeypatch.setattr(m, "MAX_CELLS", 10**7)
    pd.testing.assert_frame_equal(small[0], m.similarity_bootstrap(df, emb, n_boot=200, seed=5))
    pd.testing.assert_frame_equal(small[1], m.cohesion(df, emb, n_boot=200, seed=5))


def test_npmi_matches_plain_counting() -> None:
    m = load_stage("11_topic_models")
    docs = [["a", "b"], ["a", "b", "c"], ["c"], ["a"], ["d", "c"]]
    vals = []
    for x, y in itertools.combinations(["a", "b", "c"], 2):
        px, py, pxy = (np.mean([set(w) <= set(d) for d in docs]) for w in ([x], [y], [x, y]))
        vals.append(-1.0 if pxy == 0 else np.log(pxy / (px * py)) / -np.log(pxy))
    assert m.npmi_coherence([["a", "b", "c"]], docs) == pytest.approx(np.mean(vals), abs=1e-4)


# --- caches --------------------------------------------------------------------------------

def test_row_cache_computes_only_new_texts_and_survives_interruption(tmp_path: Path) -> None:
    seen: list[str] = []

    def compute(texts: list[str]) -> tuple[np.ndarray, list[str]]:
        if "kaputt" in texts:
            raise RuntimeError("interrupted")
        seen.extend(texts)
        return np.array([[len(t), 1] for t in texts]), ["n", "one"]

    assert RowCache(tmp_path, "t", ["m", 1]).get(["aa", "b", "aa"], compute)[:, 0].tolist() == [2, 1, 2]
    assert seen == ["aa", "b"]
    with pytest.raises(RuntimeError):
        RowCache(tmp_path, "t", ["m", 1]).get(["ccc", "kaputt"], compute, block=1)
    again = RowCache(tmp_path, "t", ["m", 1])
    assert again.get(["ccc", "b"], compute)[:, 0].tolist() == [3, 1] and again.columns == ["n", "one"]
    assert seen == ["aa", "b", "ccc"]
    RowCache(tmp_path, "t", ["m", 2]).get(["b"], compute)  # Another model or setting never reuses old rows.
    assert seen[-1] == "b"
    assert not any(b"aa" == p.read_bytes()[:2] for p in tmp_path.iterdir())


def test_umap_and_media_caches(tmp_path: Path) -> None:
    emb = l2_normalize(np.random.default_rng(0).normal(size=(30, 6)))
    first = umap_2d(emb, n_neighbors=5, seed=1, cache_dir=tmp_path)
    assert (umap_2d(emb, n_neighbors=5, seed=1, cache_dir=tmp_path) == first).all() and len(list(tmp_path.glob("umap2d_*"))) == 1

    m = load_stage("09_multimodal_extract")
    c = m.FileCache(tmp_path, "asr", ["small"])
    c.add("k", {"video_transcript": "Prüfung"})
    with c.path.open("a", encoding="utf-8") as fh:
        fh.write('\n{"key": "halb')  # Interrupted while writing.
    c = m.FileCache(tmp_path, "asr", ["small"])
    assert c.rows == {"k": {"video_transcript": "Prüfung"}}
    c.add("k2", {"x": 1})
    assert set(m.FileCache(tmp_path, "asr", ["small"]).rows) == {"k", "k2"}


def test_long_videos_are_covered_with_a_bounded_number_of_frames(tmp_path: Path) -> None:
    cv2 = pytest.importorskip("cv2")
    m = load_stage("09_multimodal_extract")
    path = tmp_path / "900000001.mp4"
    out = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), 5, (64, 48))
    for i in range(300):  # 60 seconds; brightness grows over time.
        out.write(np.full((48, 64, 3), i * 255 // 300, np.uint8))
    out.release()
    means = [f.mean() for f in m._video_frames(path, 2.0, 10)]
    assert len(means) == 10 and means[-1] > 200 and means == sorted(means)
    assert len(list(m._video_frames(path, 2.0, 60))) == 30
    static = tmp_path / "900000002.mp4"
    out = cv2.VideoWriter(str(static), cv2.VideoWriter_fourcc(*"mp4v"), 5, (64, 48))
    for _ in range(100):
        out.write(np.full((48, 64, 3), 90, np.uint8))
    out.release()
    assert len(list(m._ocr_frames(static, 2.0, True))) == 1  # Identical frames are read once.


def test_runner_detects_changed_originals(tmp_path: Path) -> None:
    m = load_stage("20_run_all_analyses")
    (tmp_path / "a.csv").write_text("x\n1\n", encoding="utf-8")
    before = m.fingerprint([tmp_path])
    assert m.fingerprint([tmp_path]) == before
    (tmp_path / "a.csv").write_text("x\n2\n", encoding="utf-8")
    assert m.fingerprint([tmp_path]) != before


def test_report_lists_only_what_is_really_missing(tmp_path: Path) -> None:
    r = load_stage("06_visualize_report")
    (tmp_path / "ingest").mkdir()
    pd.DataFrame({"actor_id": ["fr_macron"], "posts_clean": [3]}).to_csv(tmp_path / "ingest" / "corpus_overview.csv", index=False)
    text = "\n".join(r.open_components(tmp_path))
    assert "Giorgia Meloni" in text and "Macron" not in text and "Kommentare" in text
    (tmp_path / "comments").mkdir()
    (tmp_path / "comments" / "comments_clean_anon.csv").write_text("x\n", encoding="utf-8")
    assert "Kommentare" not in "\n".join(r.open_components(tmp_path))


@pytest.mark.parametrize("bom", [b"", b"\xef\xbb\xbf"])
def test_umlaut_at_the_edge_of_the_sample_keeps_utf8(tmp_path: Path, bom: bytes) -> None:
    """The 8 KB sample may end inside a character; the file must still be read as UTF-8."""
    head = b"mcl_url,creation_time,text\nu,2026-10-01,"
    path = tmp_path / "comments.csv"
    path.write_bytes(bom + head + b"a" * (8191 - len(bom) - len(head)) + "é übergroß\n".encode("utf-8"))
    for stem in ("00_acquire_and_validate", "01_ingest_preprocess"):
        assert load_stage(stem).detect_encoding_and_delim(path)[0].startswith("utf-8")
    assert load_stage("00b_ingest_comments_and_pii")._read_table(path)["text"].iloc[0].endswith("é übergroß")


def test_fast_permutation_arithmetic_matches_the_definition() -> None:
    m = load_stage("12_similarity_tests")
    rng = np.random.default_rng(0)
    p, q = rng.dirichlet(np.ones(4), 50), rng.dirichlet(np.ones(4), 50)
    p[0], q[0] = [1, 0, 0, 0], [0, 1, 0, 0]
    assert m._js_rows(p, q) == pytest.approx([m.js_divergence(a, b) for a, b in zip(p, q)])
