"""Tests for stages 11-20. All texts are synthetic."""
from __future__ import annotations

import json
import re
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from src.common import adjust_pvalues, assert_not_coded, l2_normalize, load_stage, tokenize

DIMS = ("pluralism", "parliamentarism", "constitutionalism")


@pytest.fixture()
def artifacts(tmp_path: Path) -> Path:
    """Four actors, two countries, 160 posts; a quarter is about youth protests."""
    rng = np.random.default_rng(0)
    actors = [("de_weidel", "DE"), ("de_klingbeil", "DE"), ("fr_lepen", "FR"), ("fr_macron", "FR")]
    text = {
        ("DE", True): "Schülerstreik heute: die Jugend protestiert gegen Kürzungen an Schulen",
        ("DE", False): "Haushalt Steuern Wirtschaft Energie Rente Debatte im Bundestag",
        ("FR", True): "Grève lycéenne: la jeunesse manifeste contre les coupes budgétaires",
        ("FR", False): "Budget impôts économie énergie retraites débat parlement",
    }
    # Protest posts share one topic; every actor has a different everyday topic.
    shared = l2_normalize(rng.normal(size=24))
    own = l2_normalize(rng.normal(size=(4, 24)))
    rows, emb = [], []
    for i in range(160):
        a, c = actors[i % 4]
        prot = (i // 4) % 4 == 0
        rows.append({
            "true_post_id": f"99900000000{i:05d}", "actor_id": a, "country": c, "date_utc": f"2026-10-{1 + i % 28:02d}",
            "lang_meta": c.lower(), "text": f"{text[(c, prot)]} {rng.choice(['alpha', 'beta', 'gamma'])} #thema{i % 3}",
            "word_count": 10 + i % 5, "n_videos": i % 2, "n_images": (i // 2) % 2,
            "reaction_count": int(rng.integers(10, 900)), "comment_count": int(rng.integers(1, 90)), "share_count": int(rng.integers(1, 60)),
            "views": 5000 + i, "angry_ratio": rng.random() / 3, "love_ratio": rng.random() / 3, "haha_ratio": rng.random() / 3,
            "sad_ratio": rng.random() / 3, "dimension": "pluralism" if prot else ["parliamentarism", "unclassified"][i % 2],
            "sentiment_score_cont": float(rng.uniform(-1, 1)), **{f"sim_{d}": rng.random() for d in DIMS},
        })
        emb.append((shared if prot else own[i % 4]) + rng.normal(0, 0.12, 24))
    art = tmp_path / "artifacts"
    for d in ("sentiment", "embeddings", "deductive", "ingest"):
        (art / d).mkdir(parents=True)
    pd.DataFrame(rows).to_csv(art / "sentiment" / "sentiment_by_post.csv", index=False)
    np.save(art / "embeddings" / "embeddings.npy", l2_normalize(np.array(emb)))
    return art


def fake_probs(n: int, seed: int = 1) -> np.ndarray:
    return np.random.default_rng(seed).dirichlet([1, 1, 1], n).astype(np.float32)


# --- shared statistics ---------------------------------------------------------------------

def test_pvalue_adjustment_matches_known_values() -> None:
    p = [0.01, 0.04, 0.03, np.nan]
    assert adjust_pvalues(p, "bh")[:3] == pytest.approx([0.03, 0.04, 0.04])
    assert adjust_pvalues(p, "holm")[:3] == pytest.approx([0.03, 0.06, 0.06])
    assert np.isnan(adjust_pvalues(p)[3])


def test_tokenize_keeps_ligatures_and_drops_placeholders() -> None:
    assert tokenize("Œuvre @USER [URL] https://example.invalid/abc protest") == ["œuvre", "protest"]


def test_permutation_controls_for_sample_size(artifacts: Path) -> None:
    from src.common import load_analysis_frame

    m = load_stage("12_similarity_tests")
    df, emb = load_analysis_frame(artifacts)
    assert df["is_youth_protest_strict"].sum() == 40
    _, topic = m.before_after_permutation(df, emb, df["is_youth_protest_strict"].to_numpy(), n_perm=500, seed=1)
    assert topic["p_global"] < 0.05  # A coherent topic subset differs from random subsets.
    ps = []
    for s in range(20):
        rnd = np.random.default_rng(s).random(len(df)) < 0.25
        ps.append(m.before_after_permutation(df, emb, rnd, n_perm=200, seed=s)[1]["p_global"])
    assert np.mean(np.array(ps) < 0.05) <= 0.2  # Random subsets must rarely look significant.


def test_divergence_mantel_and_fightin_words() -> None:
    m = load_stage("12_similarity_tests")
    assert m.js_divergence([1, 0], [0, 1]) == pytest.approx(1.0)
    assert m.js_divergence([2, 2], [5, 5]) == pytest.approx(0.0)
    grp = np.array([0, 0, 0, 1, 1, 1])
    same = grp[:, None] == grp[None, :]
    res = m.mantel(np.where(same, 0.1, 0.9) * (1 - np.eye(6)), same, n_perm=1000, seed=0)
    assert res["exact"] and res["mantel_r"] == pytest.approx(-1.0) and res["p_one_sided_closer"] == pytest.approx(0.1)
    fw = m.fightin_words([["streik", "wort"]] * 10, [["steuer", "wort"]] * 10)
    assert fw.iloc[0]["term"] == "streik" and fw.iloc[-1]["term"] == "steuer"
    assert abs(fw.set_index("term").loc["wort", "z"]) < 0.1


def test_cluster_robust_ols_recovers_effect_and_reports_dropped_columns() -> None:
    m = load_stage("13_engagement_events")
    rng = np.random.default_rng(3)
    x = pd.DataFrame({"intercept": 1.0, "a": rng.normal(size=400)})
    x["copy"] = 2 * x["a"]
    y = 1 + 0.5 * x["a"].to_numpy() + rng.normal(0, 0.3, 400)
    res = m.ols_cluster(y, x, np.repeat(np.arange(40), 10)).set_index("term")
    assert res.loc["a", "ci_low"] < 0.5 < res.loc["a", "ci_high"]
    assert res.loc["copy", "status"] == "dropped_collinear"


# --- full stages ---------------------------------------------------------------------------

def test_stages_12_13_15_19_run_offline(artifacts: Path) -> None:
    load_stage("12_similarity_tests").run(artifacts=artifacts, out_dir=artifacts / "t12", n_perm=100, n_boot=100)
    assert (artifacts / "t12" / "fightin_words.csv").exists() and (artifacts / "t12" / "mds_strict.html").exists()
    ev = artifacts / "events.csv"
    ev.write_text("date_utc,country,event_type,label,source_url\n2026-10-10,DE,demo,Synthetisch,https://example.invalid\n", encoding="utf-8")
    r = load_stage("13_engagement_events").run(artifacts=artifacts, out_dir=artifacts / "t13", events_path=ev)
    assert r["extra"]["results"]["strict"]["event_study"] == "ok"
    load_stage("15_networks_style").run(artifacts=artifacts, out_dir=artifacts / "t15", n_boot=100)
    assert (artifacts / "t15" / "cooccurrence_DE_all_posts.html").exists()
    load_stage("19_model_robustness").run(artifacts=artifacts, out_dir=artifacts / "t19", use_second_model=False)
    assert (artifacts / "t19" / "model_rank_agreement.csv").exists()


def test_event_file_requires_sources(artifacts: Path) -> None:
    m = load_stage("13_engagement_events")
    ev = artifacts / "events.csv"
    ev.write_text("date_utc,country,event_type,label,source_url\n2026-10-10,DE,demo,X,\n", encoding="utf-8")
    with pytest.raises(ValueError, match="source_url"):
        m.event_study(pd.DataFrame(), ev)


def test_overlapping_event_windows_are_marked(tmp_path: Path) -> None:
    m = load_stage("13_engagement_events")
    ev = tmp_path / "events.csv"
    dates = [("2026-10-06", "FR"), ("2026-10-08", "FR"), ("2026-10-12", "FR"), ("2026-10-17", "FR"), ("2026-10-07", "DE")]
    pd.DataFrame([{"date_utc": d, "country": c, "event_type": "youth", "label": "X", "source_url": "https://example.invalid"}
                  for d, c in dates]).to_csv(ev, index=False)
    days = pd.date_range("2026-10-01", "2026-10-31").strftime("%Y-%m-%d")
    daily = pd.concat([pd.DataFrame({"date_utc": days, "country": c, "covered": True, "n_posts": 2, "n_protest": 1}) for c in ("FR", "DE")])
    res, status = m.event_study(daily, ev)
    t = res.set_index(["country", "event_date", "phase"])
    assert status == "ok" and t["n_protest"].unstack()[["before", "after"]].drop_duplicates().to_numpy().tolist() == [[2, 3]]
    assert t.loc[("FR", "2026-10-06", "before"), "overlaps_with"] == "" and t.loc[("FR", "2026-10-06", "after"), "overlaps_with"] == "2026-10-08"
    assert t.loc[("FR", "2026-10-08", "before"), "overlaps_with"] == "2026-10-06"
    assert t.loc[("FR", "2026-10-12", "before"), "overlaps_with"] == "2026-10-08"  # 10 October follows the event of 8 October.
    assert not t.loc[("FR", "2026-10-12", "after"), "overlap"] and not t.loc[("FR", "2026-10-17", "before"), "overlap"]
    assert not t.loc["DE"]["overlap"].any()  # Events in other countries do not count.


def test_protest_event_list_is_complete_and_sourced() -> None:
    from src.common import ROOT
    from src.config import WINDOW_END_UTC, WINDOW_START_UTC

    ev = pd.read_csv(ROOT / "lexicons" / "protest_events.csv", dtype=str)
    assert ev.notna().all().all() and not ev.duplicated(["date_utc", "country"]).any()
    assert ev["date_utc"].between(WINDOW_START_UTC[:10], WINDOW_END_UTC[:10]).all() and ev["source_url"].str.startswith("https://").all()
    assert set(ev["country"]) <= {"DE", "FR", "IT"} and set(ev["event_type"]) <= {"youth", "mixed"} and set(ev["source_checked"]) <= {"yes", "no"}


def test_topic_model_reports_noise_and_stability(artifacts: Path) -> None:
    m = load_stage("11_topic_models")
    r = m.run(artifacts=artifacts, out_dir=artifacts / "topics", corpora=["all_posts", "comments"], use_keybert=False)["extra"]["results"]
    assert r["comments"]["status"] == "pending_no_comments"
    res = r["all_posts"]
    assert res["status"] == "ok" and res["n_topics"] >= 1 and res["stability_mean_ari"] is not None
    summary = pd.read_csv(artifacts / "topics" / "topic_summary_all_posts.csv")
    assert summary["n_docs"].sum() == 160  # Noise documents stay in the table.


def test_comment_analysis_end_to_end(artifacts: Path) -> None:
    posts = pd.read_csv(artifacts / "sentiment" / "sentiment_by_post.csv", dtype={"true_post_id": str})
    rng = np.random.default_rng(5)
    rows = [{"true_comment_id": f"{i}_{j}", "true_post_id": p.true_post_id, "actor_id": p.actor_id, "country": p.country,
             "author_hash": f"anon_{rng.integers(0, 40)}", "date_utc": p.date_utc, "text": f"Synthetischer Kommentar Nummer {j}"}
            for i, p in enumerate(posts.itertuples()) for j in range(8)]
    rows.append({"true_comment_id": "x", "true_post_id": "1", "actor_id": None, "text": "ohne passenden Beitrag"})
    path = artifacts / "comments.csv"
    pd.DataFrame(rows).to_csv(path, index=False)
    n = 160 * 6
    np.save(artifacts / "e.npy", rng.normal(size=(n, 24)))
    np.save(artifacts / "p.npy", fake_probs(n))
    m = load_stage("17_comments_analysis")
    out = artifacts / "comments_analysis"
    r = m.run(artifacts=artifacts, comments_path=path, out_dir=out, max_per_post=6, toxicity=False, n_boot=100, n_perm=50,
              precomputed={"embeddings": artifacts / "e.npy", "sentiment": artifacts / "p.npy"})["extra"]
    assert r["n_scored"] == n and r["n_unmatched"] == 1
    assert r["before_after"]["thread"]["n_after"] == 240 and r["before_after"]["direct"]["status"] == "no_protest_comments"
    nss = pd.read_csv(out / "comment_sentiment_nss.csv")
    assert set(nss["bootstrap_unit"]) == {"true_post_id"}
    scored = pd.read_csv(out / "comments_scored.csv")
    assert scored["sampling_weight"].iloc[0] == pytest.approx(8 / 6)
    assert m.gini(np.array([1, 1, 1])) == pytest.approx(0) and m.gini(np.array([0, 0, 0, 9])) == pytest.approx(0.75)


def test_multimodal_comparison_and_rescue_of_captionless_posts(artifacts: Path) -> None:
    mm = artifacts / "multimodal"
    mm.mkdir()
    posts = pd.read_csv(artifacts / "sentiment" / "sentiment_by_post.csv", dtype={"true_post_id": str}).head(40)
    posts.to_csv(artifacts / "ingest" / "posts_clean.csv", index=False)
    pd.DataFrame([{"true_post_id": f"77700000000{i:05d}", "actor_id": "fr_lepen", "country": "FR", "date_utc": "2026-10-05", "text_char_len": 0}
                  for i in range(2)]).to_csv(artifacts / "ingest" / "excluded_short_posts_audit.csv", index=False)
    ids = [*posts["true_post_id"].head(12), "7770000000000000"]
    pd.DataFrame({"true_post_id": ids, "filename": "x.mp4",
                  "video_transcript": "Schülerstreik in der ganzen Stadt heute", "duration_sec": 30.0}).to_csv(mm / "transcripts.csv", index=False)
    pd.DataFrame({"true_post_id": posts["true_post_id"].head(5), "filename": "x.jpg", "top_visual_motif": "crowd",
                  "image_text_alignment": 0.3}).to_csv(mm / "visual_tags.csv", index=False)
    merged = pd.read_csv(load_stage("09_multimodal_extract").merge_modalities(artifacts / "ingest" / "posts_clean.csv", mm), dtype={"true_post_id": str})
    assert merged["rescued_by_media"].sum() == 1 and len(merged) == 41

    (artifacts / "deductive" / "run_manifest.json").write_text(
        json.dumps({"extra": {"baseline_thresholds": {"global": dict.fromkeys(DIMS, 0.1)}}}), encoding="utf-8")
    rng = np.random.default_rng(2)
    out = artifacts / "mm_out"
    r = load_stage("18_multimodal_analysis").run(artifacts=artifacts, out_dir=out, n_boot=50, precomputed={
        "embed": lambda t: rng.normal(size=(len(t), 8)), "sentiment": lambda t: fake_probs(len(t)), "centroids": np.eye(3, 8)})["extra"]
    assert r["status"] == "ok" and r["n_posts_rescued_by_media"] == 1
    # 3 of the first 12 posts mention the protest in the caption; audio adds the other 9 plus the rescued one.
    assert r["n_protest_only_audio_or_ocr"] == 12 + 1 - int(posts["text"].head(12).str.contains("Schülerstreik|lycéenne").sum())
    pair = pd.read_csv(out / "paired_modality_tests.csv").iloc[0]
    assert pair["n_pairs"] == 12 and pair["status"] == "ok"


def test_asr_segment_filter_removes_hallucinations() -> None:
    m = load_stage("09_multimodal_extract")
    seg = lambda t, lp, ns: SimpleNamespace(text=t, avg_logprob=lp, no_speech_prob=ns, start=0.0, end=6.0)  # noqa: E731
    r = m.summarize_segments([seg("wir gehen auf die strasse", -0.2, 0.1), seg("Untertitel von X", -0.3, 0.9), seg("asdf", -1.8, 0.1)])
    assert r["video_transcript"] == "wir gehen auf die strasse"
    assert r["n_segments_dropped"] == 2 and r["words_per_minute"] == 50


# --- human coding --------------------------------------------------------------------------

def test_krippendorff_alpha_textbook_example_and_wer() -> None:
    m = load_stage("16_evaluate_coding")
    n = None
    # Krippendorff (2011), "Computing Krippendorff's Alpha-Reliability", example C: nominal alpha = 0.743.
    data = np.array([
        [1, 2, 3, 3, 2, 1, 4, 1, 2, n, n, n],
        [1, 2, 3, 3, 2, 2, 4, 1, 2, 5, n, 3],
        [n, 3, 3, 3, 2, 3, 4, 2, 2, 5, 1, n],
        [1, 2, 3, 3, 2, 4, 4, 1, 2, 5, 1, n],
    ], dtype=object)
    assert m.krippendorff_alpha_nominal(data) == pytest.approx(0.743, abs=0.001)
    assert m.krippendorff_alpha_nominal(np.array([["a", "a"], ["a", "a"]], dtype=object)) is None
    assert m.word_error_rate("wir gehen heute raus", "wir gehen raus") == pytest.approx(0.25)


def test_coding_workflow_blinding_overwrite_guard_and_metrics(artifacts: Path) -> None:
    m = load_stage("16_evaluate_coding")
    yp = artifacts / "youth_protests"
    yp.mkdir()
    f = load_stage("10_filter_youth_protests")
    from src.common import load_analysis_frame

    f.build_validation_sheet(load_analysis_frame(artifacts)[0], yp / "filter_audit_sample_blind.csv", n_strict=10, n_near_miss=5, n_no_match=20)
    coding = artifacts / "coding"
    # Per language: 10 of 20 strict hits and 20 of 60 non-matches.
    assert m.prepare(artifacts, coding, seed=1)["filter"]["n_units"] == 60
    a = pd.read_csv(coding / "filter_coder_A.csv", dtype=str)
    assert not {"actor_id", "country", "true_post_id", "match_rule"} & set(a.columns)
    out = artifacts / "ev"
    assert m.evaluate(artifacts, coding, out, n_boot=20)["extra"]["results"]["filter"]["status"] == "pending_not_coded"

    key = pd.read_csv(coding / "filter_key.csv", dtype=str)
    truth = key["is_youth_protest_strict"].str.lower().map({"true": "ja", "false": "nein"})
    # One of 20 coded German non-matches is in fact a protest post: recall must be weighted to the corpus.
    truth[key.index[key["stratum"] == "de|no_match"][0]] = "ja"
    for c in "AB":
        # Semicolon-separated, as Excel with German settings saves it.
        a.assign(human_is_youth_protest=truth).to_csv(coding / f"filter_coder_{c}.csv", index=False, sep=";", encoding="utf-8-sig")
    r = m.evaluate(artifacts, coding, out, n_boot=20)["extra"]["results"]["filter"]
    assert r["reliability"]["krippendorff_alpha"] == 1.0
    w = r["corpus_weighted"]
    assert w["precision"] == 1.0 and w["share_of_corpus_covered"] == 1.0
    assert w["recall"] == pytest.approx(40 / (40 + 60 / 20), abs=1e-3)
    assert w["by_language"]["lang_de"]["recall"] == pytest.approx(20 / (20 + 60 / 20), abs=1e-3)
    assert w["by_language"]["lang_fr"]["recall"] == 1.0


def test_rare_dimensions_are_topped_up_and_weighted_back(tmp_path: Path) -> None:
    s04, m = load_stage("04_deductive_classify"), load_stage("16_evaluate_coding")
    rng = np.random.default_rng(4)
    values = m.TASKS["dimension"]["values"]
    df = pd.DataFrame({"true_post_id": [str(i) for i in range(3000)], "actor_id": rng.choice(["a", "b", "c"], 3000), "lang_meta": "de",
                       "text": "x", "dimension": rng.choice(values, 3000, p=[0.1, 0.07, 0.02, 0.81])})
    # The true label follows the prediction in 70 % of the posts and is random otherwise.
    df["truth"] = np.where(rng.random(3000) < 0.7, df["dimension"], rng.choice(values, 3000))
    full = m.validity(df.rename(columns={"truth": "gold", "dimension": "pred"}), values).query("subset == 'ALL'").set_index("label")
    est, raw = [], []
    for seed in range(60):
        info = s04.create_human_validation_sample(df, tmp_path, min_per_dimension=15, seed=seed)
        key = pd.read_csv(tmp_path / "human_validation_key.csv", dtype=str)
        assert key["stratum"].value_counts().min() == 15 and key["true_post_id"].is_unique
        assert info["n_sampled"] == len(key) == info["n_random"] + info["n_topped_up"]
        d = key.assign(gold=df["truth"].to_numpy()[key["true_post_id"].astype(int)], pred=key["dimension"])
        est.append(m.validity(d, values, n_boot=2).query("subset == 'ALL'").set_index("label")["recall"])
        raw.append(m.validity(d, values).query("subset == 'ALL'").set_index("label")["recall"])
    # Counting the enriched sample overstates the recall of the rare class; the weights remove that.
    true = full.loc["constitutionalism", "recall"]
    assert np.mean([e["constitutionalism"] for e in est]) == pytest.approx(true, abs=0.05)
    assert np.mean([e["constitutionalism"] for e in raw]) > true + 0.2


def test_validity_equals_sklearn_and_ignores_uncertain_as_category() -> None:
    from sklearn.metrics import precision_recall_fscore_support

    m = load_stage("16_evaluate_coding")
    rng = np.random.default_rng(0)
    values = ["support", "oppose", "neutral"]
    d = pd.DataFrame({"gold": rng.choice(values, 200), "pred": rng.choice([*values, "uncertain"], 200), "lang_meta": rng.choice(["de", "fr"], 200)})
    t = m.validity(d, values)
    for subset, part in (("ALL", d), ("lang_fr", d[d["lang_meta"] == "fr"])):
        got = t[t["subset"] == subset].iloc[:3]
        p, r, f, n = precision_recall_fscore_support(part["gold"], part["pred"], labels=values, average=None)
        assert got["precision"].tolist() == pytest.approx(p) and got["recall"].tolist() == pytest.approx(r)
        assert got["f1"].tolist() == pytest.approx(f) and got["n_gold"].tolist() == n.tolist()
    never = m.validity(pd.DataFrame({"gold": ["support", "oppose"], "pred": ["support", "support"]}), values).set_index("label")
    assert np.isnan(never.loc["oppose", "precision"]) and never.loc["MACRO", "f1"] == pytest.approx((2 / 3 + 0) / 2)


def test_stance_sheet_holds_all_protest_posts_and_gives_a_table_per_actor(artifacts: Path) -> None:
    from src.common import load_analysis_frame

    m = load_stage("16_evaluate_coding")
    df = load_analysis_frame(artifacts)[0].query("is_youth_protest_broad").reset_index(drop=True)
    cols = ["true_post_id", "actor_id", "country", "is_youth_protest_strict"]
    (artifacts / "framing").mkdir()
    df[cols].assign(stance_label="neutral", target_label="nobody").to_csv(artifacts / "framing" / "stance_frames_by_post.csv", index=False)
    coding, out = artifacts / "coding", artifacts / "ev"
    assert m.prepare(artifacts, coding, seed=1)["stance"]["n_units"] == len(df) == 40
    sheet = pd.read_csv(coding / "stance_coder_A.csv", dtype=str)
    assert not {"actor_id", "country", "true_post_id", "is_youth_protest_strict"} & set(sheet.columns)
    key = pd.read_csv(coding / "stance_key.csv", dtype=str)
    codes = key["actor_id"].map({"fr_macron": "oppose"}).fillna("support")
    sheet.assign(human_stance=codes).to_csv(coding / "stance_coder_A.csv", index=False)
    first = key.index[key["actor_id"] == "fr_macron"][0]
    codes[first] = "neutral"  # One disagreement must show up as open, not vanish.
    sheet.assign(human_stance=codes).to_csv(coding / "stance_coder_B.csv", index=False)
    assert m.evaluate(artifacts, coding, out, n_boot=20)["extra"]["results"]["target"]["status"] == "pending_not_coded"
    t = pd.read_csv(out / "stance_human_by_actor_strict.csv").set_index("actor_id")
    assert t["n_coded"].sum() + t["n_open"].sum() == 40 and t.loc["fr_macron", "n_open"] == 1
    assert t.loc["fr_macron", "share_oppose"] == 1.0 and t.loc["de_weidel", "support"] == 10


def test_overwrite_guard(tmp_path: Path) -> None:
    p = tmp_path / "s.csv"
    pd.DataFrame({"human_label": ["", ""]}).to_csv(p, index=False)
    assert_not_coded(p, ("human_label",))
    pd.DataFrame({"human_label": ["pluralism", ""]}).to_csv(p, index=False)
    with pytest.raises(FileExistsError):
        assert_not_coded(p, ("human_label",))


def test_nli_scoring_is_order_safe_and_exclusive_sums_to_one() -> None:
    m = load_stage("14_framing_affect")
    nli = m.NLI.__new__(m.NLI)
    nli.model = None
    nli.tok = WordTokenizer()
    nli.ent, nli.con, nli.bs, nli.ml = 0, 2, 4, 384
    original = m._logits
    try:
        m._logits = lambda tok, mod, a, b, bs, ml: np.array([[float(x == y), 0.0, 0.0] for x, y in zip(a, b)], dtype=np.float32) * 9
        p = nli.score(["h1", "h2"], ["h1", "h2", "h3"], exclusive=True)
        q = nli.score(["h1", "h2"], ["h1", "h2", "h3"], exclusive=False)
    finally:
        m._logits = original
    assert p.sum(axis=1) == pytest.approx([1, 1], abs=1e-5)
    assert p.argmax(axis=1).tolist() == [0, 1]
    assert q[0, 0] > 0.99 and q[0, 1] == pytest.approx(0.5)


class WordTokenizer:
    """Whitespace tokenizer exposing the offset interface of fast tokenizers."""

    def __call__(self, text: str, **_: object) -> dict:
        return {"offset_mapping": [m.span() for m in re.finditer(r"\S+", text)]}


def test_long_texts_are_chunked_not_truncated() -> None:
    m = load_stage("14_framing_affect")
    chunks, owner, weight = m.chunk_texts(WordTokenizer(), ["a b c d e", "", "x"], 2)
    assert chunks == ["a b", "c d", "e", "", "x"] and owner.tolist() == [0, 0, 0, 1, 2]
    vals = np.array([[0.0], [0.0], [1.0], [0.3], [0.4]], dtype=np.float32)
    assert m.pool_chunks(vals, owner, weight, 3, "max")[:, 0] == pytest.approx([1.0, 0.3, 0.4])
    assert m.pool_chunks(vals, owner, weight, 3, "mean")[:, 0] == pytest.approx([0.2, 0.3, 0.4])


def test_run_plan_covers_every_analysis_stage() -> None:
    m = load_stage("20_run_all_analyses")
    plan = m.build_plan(Path("artifacts"), Path(".data"), Path("data/media"), 42)
    order = [n for n, _, _ in plan]
    assert {"07", "08", "09", "10", "11", "12", "13", "14", "15", "17", "18", "19", "00b"} <= set(order)
    assert order.index("17") < order.index("11") and order.index("09") < order.index("18")
    for _, _, cmd in plan:
        assert (Path(m.__file__).parent.parent / cmd[0]).exists()


def test_embeddings_cover_complete_long_texts() -> None:
    from src.common import _length_info, encode_chunks

    class FakeModel:
        max_seq_length = 4  # Two content tokens plus two special tokens.
        tokenizer = WordTokenizer()

        def encode(self, texts: list[str], **_: object) -> np.ndarray:
            assert all(len(t.split()) <= 2 for t in texts)
            return np.array([[1.0, 0.0] if "protest" not in t else [0.0, 1.0] for t in texts])

    emb, tokens, size = encode_chunks(FakeModel(), ["a b", "a b c protest"])
    info = _length_info(tokens, size)
    assert emb[0] == pytest.approx([1, 0])
    assert emb[1] == pytest.approx([2**-0.5, 2**-0.5])  # The late mention is no longer lost.
    assert info["n_texts_longer_than_limit"] == 1 and info["token_share_read_if_truncated"] == pytest.approx(4 / 6, abs=1e-3)


def test_batches_are_complete_and_bounded_by_length() -> None:
    m = load_stage("14_framing_affect")
    lengths = [1200, 50, 1200, 60, 9000, 1200, 40, 1200, 1200, 1200, 1200]
    batches = m.make_batches(lengths, batch_size=16, max_chars=6000)
    assert sorted(np.concatenate(batches).tolist()) == list(range(len(lengths)))
    assert all(len(b) == 1 or len(b) * max(lengths[i] for i in b) <= 6000 for b in batches)
    assert m.make_batches([], 4) == []


def test_logits_return_in_input_order() -> None:
    import torch

    m = load_stage("14_framing_affect")
    texts = ["x" * n for n in (5000, 10, 3000, 1, 2000)]
    tok = lambda a, **_: {"n": torch.tensor([[float(len(t))] for t in a])}  # noqa: E731
    model = lambda n: SimpleNamespace(logits=n)  # noqa: E731
    assert m._logits(tok, model, texts, None, 2, 8)[:, 0].tolist() == [5000, 10, 3000, 1, 2000]

def test_broken_media_do_not_stop_ocr(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    easyocr = pytest.importorskip("easyocr")
    from PIL import Image

    class FakeReader:
        def __init__(self, *args: object, **kwargs: object) -> None:
            pass

        def readtext(self, frame: np.ndarray, detail: int = 1) -> list[tuple[None, str, float]]:
            assert frame.ndim == 3
            return [(None, "Beispiel", 0.9), (None, "unsicher", 0.1)]

    monkeypatch.setattr(easyocr, "Reader", FakeReader)
    media = tmp_path / "media"
    media.mkdir()
    Image.new("RGB", (40, 40)).save(media / "900000001_1.jpg")
    (media / "900000002_1.jpg").write_bytes(b"broken")
    (media / "900000003_1.mp4").write_bytes(b"broken")
    res = load_stage("09_multimodal_extract").run_ocr_extraction(media, tmp_path)
    assert (res["n_processed"], res["n_skipped"]) == (1, 2)
    assert pd.read_csv(tmp_path / "ocr_text.csv")["ocr_text"].tolist() == ["Beispiel"]


def test_audio_decoding_and_missing_audio_track(tmp_path: Path) -> None:
    av = pytest.importorskip("av")
    import wave

    m = load_stage("09_multimodal_extract")
    tone = (0.5 * 32767 * np.sin(2 * np.pi * 440 * np.arange(22050) / 22050)).astype("<i2")
    with wave.open(str(tmp_path / "900000001.wav"), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(22050)
        w.writeframes(tone.tobytes())
    audio = m._decode_audio(tmp_path / "900000001.wav")
    assert audio.dtype == np.float32 and abs(len(audio) - 16000) < 50
    assert abs(float(np.sqrt((audio**2).mean())) - 0.5 / np.sqrt(2)) < 0.02

    with av.open(str(tmp_path / "900000002.mp4"), "w") as out:
        stream = out.add_stream("mpeg4", rate=10)
        stream.codec_context.width = stream.codec_context.height = 64
        stream.codec_context.pix_fmt = "yuv420p"
        for _ in range(5):
            out.mux(stream.encode(av.VideoFrame.from_ndarray(np.zeros((64, 64, 3), np.uint8), format="rgb24")))
        out.mux(stream.encode())
    assert m._decode_audio(tmp_path / "900000002.mp4") is None

    (tmp_path / "900000003.mp4").write_bytes(b"broken")
    with pytest.raises(m._file_errors()):
        m._decode_audio(tmp_path / "900000003.mp4")


def test_criticism_target_is_not_forced() -> None:
    m = load_stage("14_framing_affect")
    stance = m.stance_labels(np.array([[0.9, 0.1], [0.2, 0.8], [0.4, 0.3], [0.9, 0.85], [0.95, 0.75]]), 0.7)
    assert stance.tolist() == ["support", "oppose", "neutral", "uncertain", "support"]
    gov, prot, flat = [0.8, 0.2, 0, 0, 0], [0.1, 0.9, 0, 0, 0], [0.3, 0.3, 0.2, 0.1, 0.1]
    p = np.array([gov, prot, prot, flat, gov])
    label = m.target_labels(p, np.array([0.9, 0.9, 0.9, 0.9, 0.1]))
    assert label.tolist() == ["government", "protesters", "protesters", "uncertain", "nobody"]
    s, t = m.resolve_contradictions(np.array(["oppose", "oppose", "support", "neutral", "oppose"]), label)
    assert s.tolist() == ["uncertain", "oppose", "support", "neutral", "oppose"]
    assert t.tolist() == ["government", "protesters", "uncertain", "uncertain", "nobody"]


def test_target_is_coded_on_the_stance_sheet(tmp_path: Path) -> None:
    m = load_stage("16_evaluate_coding")
    ids = [f"ST_{i:04d}" for i in range(6)]
    gold = ["government", "government", "protesters", "police", "other_party", "nobody"]
    sheet = pd.DataFrame({"stance_id": ids, "lang_meta": "de", "text": "x", "human_stance": "neutral", "human_target": gold})
    for c in "AB":
        sheet.to_csv(tmp_path / f"stance_coder_{c}.csv", index=False)
    pred = ["government", "protesters", *gold[2:]]
    pd.DataFrame({"stance_id": ids, "actor_id": "de_a", "lang_meta": "de", "stance_label": "neutral", "target_label": pred}).to_csv(tmp_path / "stance_key.csv", index=False)
    r = m.evaluate_task("target", tmp_path, tmp_path / "ev", n_boot=20, seed=1)
    assert r["reliability"]["krippendorff_alpha"] == 1.0
    val = pd.read_csv(tmp_path / "ev" / "target_validity.csv").query("subset == 'ALL'").set_index("label")
    assert val.loc["protesters", "precision"] == 0.5 and val.loc["government", "recall"] == 0.5
    sheet.drop(columns="human_target").to_csv(tmp_path / "stance_coder_A.csv", index=False)
    assert m.evaluate_task("target", tmp_path, tmp_path / "ev", n_boot=20, seed=1)["status"] == "pending_prepare"
