from __future__ import annotations

import importlib.util
from pathlib import Path

import pandas as pd

REPO_ROOT = Path(__file__).resolve().parent.parent


def _load_mod():
    import sys

    spec = importlib.util.spec_from_file_location(
        "youth_filter", REPO_ROOT / "src" / "10_filter_youth_protests.py"
    )
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules["youth_filter"] = mod
    spec.loader.exec_module(mod)
    return mod


def test_real_lexicons_load_and_compile_cleanly() -> None:
    mod = _load_mod()
    lex_paths = {
        "de": REPO_ROOT / "lexicons" / "youth_protests_de.csv",
        "fr": REPO_ROOT / "lexicons" / "youth_protests_fr.csv",
        "it": REPO_ROOT / "lexicons" / "youth_protests_it.csv",
    }
    terms = mod.load_lexicons(lex_paths)
    langs = {t.lang for t in terms}
    assert langs == {"de", "fr", "it"}
    for lang in ("de", "fr", "it"):
        cats = {t.category for t in terms if t.lang == lang}
        assert cats == {"core_youth_protest", "protest_action", "youth_actor", "exclusion_homonym"}


def test_tiered_matching_rules_and_homonyms(tmp_path: Path) -> None:
    mod = _load_mod()
    lex_paths = {
        "de": REPO_ROOT / "lexicons" / "youth_protests_de.csv",
        "fr": REPO_ROOT / "lexicons" / "youth_protests_fr.csv",
        "it": REPO_ROOT / "lexicons" / "youth_protests_it.csv",
    }
    rows = [
        # 1. DE core high-precision
        ("1", "de_a", "DE", "de", "Der Schülerstreik zieht durch die Innenstadt."),
        # 2. FR co-occurrence (youth + protest)
        ("2", "fr_a", "FR", "es", "Les lycéens participent à un blocage massif aujourd'hui."),  # noisy Meta lang='es'!
        # 3. IT core high-precision
        ("3", "it_a", "IT", "it", "Migliaia di giovani in piazza per il futuro."),
        # 4. General protest WITHOUT youth actor -> NOT strict, kept in broad audit
        ("4", "fr_a", "FR", "fr", "Grande grève des transports et manifestation syndicale."),
        # 5. Youth WITHOUT protest -> NO match
        ("5", "de_a", "DE", "de", "Wir investieren mehr Geld in Schulen und Jugendförderung."),
        # 6. Homonym false positive -> excluded_homonym
        ("6", "fr_a", "FR", "fr", "Belle manifestation culturelle au musée ce week-end."),
        # 7. IT homonym false positive (occupazione giovanile = youth employment!)
        ("7", "it_a", "IT", "it", "Nuovo decreto per aumentare l'occupazione giovanile."),
    ]
    posts_df = pd.DataFrame(rows, columns=["true_post_id", "actor_id", "country", "lang_meta", "text"])
    posts_path = tmp_path / "posts.csv"
    posts_df.to_csv(posts_path, index=False, encoding="utf-8")

    out_dir = tmp_path / "youth_out"
    manifest = mod.run_filter(
        posts_path=posts_path,
        lexicon_paths=lex_paths,
        out_dir=out_dir,
        seed=42,
    )

    strict_df = pd.read_csv(out_dir / "youth_protests_strict.csv", dtype={"true_post_id": str})
    assert set(strict_df["true_post_id"]) == {"1", "2", "3"}
    # Noisy lang='es' post MUST still be caught by FR lexicon
    row2 = strict_df[strict_df["true_post_id"] == "2"].iloc[0]
    assert "fr" in row2["matched_langs"]

    broad_df = pd.read_csv(out_dir / "youth_protests_broad_audit.csv", dtype={"true_post_id": str})
    rules = dict(zip(broad_df["true_post_id"], broad_df["match_rule"]))
    assert rules["4"] == "protest_only_no_youth"
    assert rules["6"] == "excluded_homonym"
    assert rules["7"] == "excluded_homonym"

    # All 3 lexicon files hashed in manifest
    assert len(manifest["input_sha256"]) == 4  # posts + 3 lexicons
    assert (out_dir / "term_hit_frequencies.csv").exists()
    assert (out_dir / "filter_audit_sample_blind.csv").exists()
    assert (out_dir / "filter_audit_key.csv").exists()
