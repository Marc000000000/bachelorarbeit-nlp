"""Run every analysis in the right order and write one status overview.

  python src/20_run_all_analyses.py                 everything
  python src/20_run_all_analyses.py --skip-core     only the extended stages
  python src/20_run_all_analyses.py --only 12 13    selected stages
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path

_ROOT = Path(__file__).resolve().parent.parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))


def build_plan(art: Path, input_dir: Path, media: Path, seed: int) -> list[tuple[str, str, list[str]]]:
    """(stage number, label, command arguments). Order matters: 17 needs 04/05, 11 needs 17."""
    a, s = ["--artifacts-dir", str(art)], ["--seed", str(seed)]
    posts = str(art / "ingest" / "posts_clean.csv")
    classified, emb = str(art / "deductive" / "posts_classified.csv"), str(art / "embeddings" / "embeddings.npy")
    cmp_args = ["--posts", classified, "--embeddings", emb, *s]
    return [
        ("00", "Exporte pruefen", ["src/00_acquire_and_validate.py", "--input-dir", str(input_dir), "--out-dir", str(art / "intake"), *s]),
        ("07", "Kernpipeline 01-06", ["src/07_run_pipeline.py", "--input-dir", str(input_dir), *a, *s]),
        ("10", "Jugendprotest-Filter", ["src/10_filter_youth_protests.py", "--posts", posts, "--enrich",
                                       str(art / "sentiment" / "sentiment_by_post.csv"), "--out-dir", str(art / "youth_protests"), *s]),
        ("08", "Vorher/Nachher (streng)", ["src/08_compare_genz_before_after.py", *cmp_args, "--filter", "strict", "--out-dir", str(art / "genz_comparison")]),
        ("08", "Vorher/Nachher (breit)", ["src/08_compare_genz_before_after.py", *cmp_args, "--filter", "broad", "--out-dir", str(art / "genz_comparison_broad")]),
        ("12", "Aehnlichkeitstests", ["src/12_similarity_tests.py", *a, *s]),
        ("13", "Engagement und Ereignisse", ["src/13_engagement_events.py", *a, *s]),
        # One process per model: memory is returned to the system after each part.
        *[("14", f"Framing/Affekt: {part}", ["src/14_framing_affect.py", "--parts", part, *a, *s])
          for part in ("stance", "general", "emotion", "toxicity")],
        ("15", "Netzwerke und Stil", ["src/15_networks_style.py", *a, *s]),
        ("19", "Modellrobustheit", ["src/19_model_robustness.py", *a, *s]),
        ("00b", "Kommentare anonymisieren", ["src/00b_ingest_comments_and_pii.py", "--input-dir", str(input_dir / "comments"),
                                             "--posts-clean", posts, "--out-dir", str(art / "comments"), *s]),
        ("17", "Kommentaranalyse", ["src/17_comments_analysis.py", *a, *s]),
        ("11", "Topic Models", ["src/11_topic_models.py", *a, *s]),
        ("09", "Medien auslesen", ["src/09_multimodal_extract.py", "--posts", posts, "--media-dir", str(media), "--out-dir",
                                   str(art / "multimodal"), "--run-lang", "--run-asr", "--run-ocr", "--run-vision", "--merge", *s]),
        ("18", "Modalitaetsvergleich", ["src/18_multimodal_analysis.py", *a, *s]),
    ]


def free_commit_gb() -> float | None:
    """Memory that can still be allocated (RAM plus page file); None outside Windows."""
    if os.name != "nt":
        return None
    import ctypes

    class Status(ctypes.Structure):
        _fields_ = [("length", ctypes.c_ulong), ("load", ctypes.c_ulong)] + [
            (n, ctypes.c_ulonglong) for n in ("total_phys", "avail_phys", "total_page", "avail_page", "total_virt", "avail_virt", "ext")]

    st = Status()
    st.length = ctypes.sizeof(Status)
    if not ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(st)):
        return None
    return st.avail_page / 1024**3


def wait_for_memory(min_gb: float, max_wait_sec: int = 300) -> bool:
    """Wait for other programs to release memory instead of crashing halfway through a stage."""
    end = time.time() + max_wait_sec
    while (free := free_commit_gb()) is not None and free < min_gb:
        if time.time() >= end:
            return False
        print(f"Nur {free:.1f} GB frei, benoetigt {min_gb:.1f} GB. Warte ...", flush=True)
        time.sleep(20)
    return True


def fingerprint(folders: list[Path]) -> dict[str, tuple[int, int, str]]:
    """Size, time and (for tables) checksum of the original files; contents are never shown."""
    from reproducibility import sha256_file

    out = {}
    for folder in folders:
        for p in sorted(folder.rglob("*")) if folder.exists() else []:
            if p.is_file():
                st = p.stat()
                table = p.suffix.lower() in {".csv", ".parquet"}
                out[p.as_posix()] = (st.st_size, st.st_mtime_ns, sha256_file(p) if table else "")
    return out


# Stages that load a transformer model.
HEAVY = {"07", "11", "14", "17", "18", "19", "09"}


def write_overview(art: Path, runs: list[dict]) -> Path:
    lines = ["# Status aller Analysen", "",
             "> Automatisch erzeugt. Modellbasierte Labels gelten bis zum Human Coding (Stufe 16) als nicht validiert.", "",
             "| Stufe | Analyse | Ergebnis | Dauer |", "|---|---|---|---|"]
    lines += [f"| {r['stage']} | {r['label']} | {r['status']} | {r['seconds']} s |" for r in runs]
    lines += ["", "## Manifeste", ""]
    for m in sorted(art.rglob("*manifest*.json")):
        d = json.loads(m.read_text(encoding="utf-8"))
        status = d.get("extra", {}).get("status")
        lines.append(f"- `{m.as_posix()}`: Stufe `{d.get('stage')}`, erstellt {d.get('created_at_utc', '')[:19]} UTC"
                     + (f", Status `{status}`" if status else ""))
    out = art / "report" / "analysis_status.md"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return out


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--input-dir", type=Path, default=Path(".data"))
    p.add_argument("--artifacts-dir", type=Path, default=Path("artifacts"))
    p.add_argument("--media-dir", type=Path, default=Path("data/media"))
    p.add_argument("--skip-core", action="store_true", help="Reuse existing results of 00 and 01-06")
    p.add_argument("--only", nargs="+", default=None, metavar="STAGE", help="e.g. --only 12 13")
    p.add_argument("--seed", type=int, default=42)
    a = p.parse_args()

    originals = [a.input_dir, a.media_dir]
    for folder in originals:
        if a.artifacts_dir.resolve().is_relative_to(folder.resolve()):
            p.error(f"Ergebnisse duerfen nicht im Ordner der Originaldaten liegen: {folder}")
    before = fingerprint(originals)
    plan = build_plan(a.artifacts_dir, a.input_dir, a.media_dir, a.seed)
    if a.only:
        unknown = set(a.only) - {n for n, _, _ in plan}
        if unknown:
            p.error(f"Unknown stages: {sorted(unknown)}")
        plan = [x for x in plan if x[0] in a.only]
    elif a.skip_core:
        plan = [x for x in plan if x[0] not in ("00", "07")]
    env = {**os.environ, "PYTHONPATH": str(_ROOT), "PYTHONUTF8": "1"}
    # Every BLAS thread reserves its own buffers; four are enough and spare several hundred MB.
    env.setdefault("OPENBLAS_NUM_THREADS", "4")
    runs = []
    for num, label, cmd in plan:
        print(f"\n=== {num} {label} ===", flush=True)
        t = time.time()
        need = 4.0 if num in HEAVY else 1.0
        if not wait_for_memory(need):
            print(f"Zu wenig freier Speicher (< {need} GB). Bitte Programme schliessen und mit --only {num} wiederholen.")
            runs.append({"stage": num, "label": label, "status": "FEHLER (zu wenig Speicher)", "seconds": round(time.time() - t)})
            if num == "07":
                break
            continue
        code = subprocess.run([sys.executable, *cmd], cwd=_ROOT, env=env).returncode
        runs.append({"stage": num, "label": label, "status": "ok" if code == 0 else f"FEHLER (Code {code})", "seconds": round(time.time() - t)})
        if code != 0 and num == "07":
            print("Kernpipeline fehlgeschlagen, alle weiteren Stufen haengen davon ab. Abbruch.")
            break
    print(f"\nUebersicht: {write_overview(a.artifacts_dir, runs)}")
    unchanged = fingerprint(originals) == before
    print(f"Originaldaten unveraendert: {'ja' if unchanged else 'NEIN - bitte pruefen!'} ({len(before)} Dateien)")
    failed = [r["label"] for r in runs if r["status"] != "ok"]
    if failed:
        print("Fehlgeschlagen:", ", ".join(failed))
    return 1 if failed or not unchanged else 0


if __name__ == "__main__":
    raise SystemExit(main())
