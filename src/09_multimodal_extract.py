from __future__ import annotations

import argparse
import hashlib
import json
import math
import re
import sys
from importlib.util import find_spec
from pathlib import Path
from typing import Any

import pandas as pd

_ROOT = Path(__file__).resolve().parent.parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from reproducibility import seed_torch, set_global_seed, sha256_file, write_run_manifest  # noqa: E402
from src.config import CLIP_REPO, DEFAULT_MIN_TEXT_CHARS, DEFAULT_SEED, MODEL_REVISIONS, WHISPER_REPO  # noqa: E402

# Zero-shot visual protest motif prompts (strictly NO face recognition / person ID!)
VISUAL_MOTIF_PROMPTS: tuple[str, ...] = (
    "a large street protest crowd with people marching",
    "protest banners, signs, or placards in public space",
    "police officers or barriers at a demonstration",
    "young people and students participating in a rally",
    "a politician speaking at a podium or press conference",
    "national or European flags at a political event",
    "a graphic quote card or text poster for social media",
    "a studio interview or talk show scene",
)

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}
VIDEO_EXTS = {".mp4", ".mov", ".mkv", ".webm", ".avi"}
AUDIO_EXTS = {".mp3", ".wav", ".m4a", ".ogg", ".flac", ".aac"}

# Multilingual CLIP: captions in DE/FR/IT can be compared with images directly.
CLIP_MODEL = ("xlm-roberta-base-ViT-B-32", "laion5b_s13b_b90k")


class FileCache:
    """Results per media file (key = checksum), appended line by line.

    A repeated or interrupted run only processes new files. Renaming a file costs nothing.
    """

    def __init__(self, out_dir: Path, name: str, tag: Any) -> None:
        digest = hashlib.sha256(json.dumps(tag, sort_keys=True).encode("utf-8")).hexdigest()[:12]
        self.path = out_dir / "cache" / f"{name}_{digest}.jsonl"
        self.rows: dict[str, dict[str, Any]] = {}
        if self.path.exists():
            for line in self.path.read_text(encoding="utf-8").splitlines():
                try:
                    rec = json.loads(line)
                except json.JSONDecodeError:  # Last line of an interrupted run.
                    continue
                self.rows[rec["key"]] = rec["row"]

    def add(self, key: str, row: dict[str, Any]) -> dict[str, Any]:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self.path.open("a", encoding="utf-8") as fh:
            fh.write("\n" + json.dumps({"key": key, "row": row}, ensure_ascii=False))
        self.rows[key] = row
        return row


def check_optional_packages() -> dict[str, bool]:
    return {m: find_spec(m) is not None for m in ("lingua", "faster_whisper", "easyocr", "cv2", "open_clip", "PIL", "av")}


def _norm_ws(text: str) -> str:
    return re.sub(r"\s+", " ", str(text or "")).strip()


def deduplicate_text_segments(segments: list[str], *, min_overlap_len: int = 20) -> str:
    """Merge caption/ASR/OCR text while avoiding verbatim duplicate subtitle segments."""
    kept: list[str] = []
    seen_norm: list[str] = []

    for seg in segments:
        cleaned = _norm_ws(seg)
        if not cleaned:
            continue
        low = cleaned.lower()
        # Skip if already contained verbatim (typical for burned-in subtitles in OCR + ASR)
        if len(low) >= min_overlap_len and any(low in prev for prev in seen_norm):
            continue
        kept.append(cleaned)
        seen_norm.append(low)
    return " | ".join(kept)


def _infer_post_id_from_filename(path: Path) -> str | None:
    match = re.search(r"([0-9]{8,})", path.stem)
    return match.group(1) if match else None


def run_language_detection(
    posts_df: pd.DataFrame,
    out_dir: Path,
    *,
    min_confidence: float = 0.5,
) -> dict[str, Any]:
    if find_spec("lingua") is None:
        return {
            "status": "pending_optional_package",
            "required_package": "lingua-language-detector",
        }

    from lingua import Language, LanguageDetectorBuilder

    langs = [Language.GERMAN, Language.FRENCH, Language.ITALIAN, Language.ENGLISH]
    detector = LanguageDetectorBuilder.from_languages(*langs).build()
    iso_map = {
        Language.GERMAN: "de",
        Language.FRENCH: "fr",
        Language.ITALIAN: "it",
        Language.ENGLISH: "en",
    }

    rows: list[dict[str, Any]] = []
    for _, row in posts_df.iterrows():
        text = str(row.get("text", "") or "")
        meta_lang = str(row.get("lang_meta", "unknown")).lower()
        confs = detector.compute_language_confidence_values(text) if len(text) >= 10 else []
        if confs:
            top1 = confs[0]
            top2 = confs[1] if len(confs) > 1 else None
            det_lang = iso_map.get(top1.language, "other")
            det_conf = round(float(top1.value), 4)
            code_switch = bool(top2 is not None and top2.value >= 0.25 and top1.value < 0.80)
        else:
            det_lang = "unknown"
            det_conf = 0.0
            code_switch = False
        if det_conf < min_confidence:
            det_lang = "low_conf"
        rows.append(
            {
                "true_post_id": str(row["true_post_id"]),
                "lang_meta": meta_lang,
                "lang_detected": det_lang,
                "lang_confidence": det_conf,
                "lang_match_meta": bool(det_lang == meta_lang),
                "is_code_switching": code_switch,
            }
        )

    out_path = out_dir / "language_verified.csv"
    res_df = pd.DataFrame(rows)
    res_df.to_csv(out_path, index=False, encoding="utf-8")
    return {
        "status": "ok",
        "n_rows": len(res_df),
        "detected_counts": res_df["lang_detected"].value_counts().to_dict(),
        "meta_match_rate": round(float(res_df["lang_match_meta"].mean()), 4) if len(res_df) else 0.0,
        "code_switching_count": int(res_df["is_code_switching"].sum()),
        "output": out_path.as_posix(),
    }


def _media_duration(path: Path) -> float | None:
    """Container duration in seconds, read without decoding the file."""
    import av

    with av.open(str(path)) as container:
        return float(container.duration / 1_000_000) if container.duration else None


def _decode_audio(path: Path, rate: int = 16000) -> Any:
    """Mono float32 waveform, or None if the file has no audio track.

    Replaces faster_whisper.decode_audio, which passes an option that PyAV 19 no longer accepts.
    """
    import av
    import numpy as np

    chunks: list[Any] = []
    with av.open(str(path)) as container:
        if not container.streams.audio:
            return None
        resampler = av.AudioResampler(format="s16", layout="mono", rate=rate)
        for packet in container.demux(audio=0):
            try:
                frames = packet.decode()
            except av.error.InvalidDataError:  # Skip single damaged packets.
                continue
            for frame in frames:
                frame.pts = None
                chunks.extend(f.to_ndarray().reshape(-1) for f in resampler.resample(frame))
        if chunks:
            chunks.extend(f.to_ndarray().reshape(-1) for f in resampler.resample(None))
    if not chunks:
        return None
    return np.concatenate(chunks).astype(np.float32) / 32768.0


def _file_errors() -> tuple[type[Exception], ...]:
    """Errors caused by a damaged file. Anything else is a bug and must stop the run."""
    errors: list[type[Exception]] = [OSError, ValueError]
    if find_spec("av") is not None:
        import av

        errors.append(av.error.FFmpegError)
    if find_spec("cv2") is not None:
        import cv2

        errors.append(cv2.error)
    return tuple(errors)


def _read_error(path: Path, exc: Exception) -> dict[str, Any]:
    return {
        "true_post_id": _infer_post_id_from_filename(path) or path.stem,
        "filename": path.name,
        "duration_sec": None,
        "reason": f"unreadable_{type(exc).__name__}",
    }


def summarize_segments(
    segments: list[Any], *, min_logprob: float = -1.0, max_no_speech: float = 0.6
) -> dict[str, Any]:
    """Join reliable ASR segments; Whisper tends to invent text for music and silence."""
    kept = [s for s in segments if not (s.no_speech_prob > max_no_speech or s.avg_logprob < min_logprob)]
    speech = sum(max(0.0, float(s.end) - float(s.start)) for s in kept)
    text = _norm_ws(" ".join(s.text for s in kept))
    n_words = len(text.split())
    return {
        "video_transcript": text,
        "n_words": n_words,
        "speech_sec": round(speech, 2),
        "words_per_minute": round(60 * n_words / speech, 1) if speech > 0 else None,
        "mean_avg_logprob": round(sum(s.avg_logprob for s in kept) / len(kept), 4) if kept else None,
        "n_segments": len(segments),
        "n_segments_dropped": len(segments) - len(kept),
    }


def _media_files(media_dir: Path, exts: set[str]) -> list[Path]:
    return sorted(p for p in media_dir.rglob("*") if p.is_file() and p.suffix.lower() in exts)


def _save_results(out_dir: Path, name: str, kind: str, rows: list[dict[str, Any]], skipped: list[dict[str, Any]], main_col: str) -> Path:
    """Result table plus the list of skipped files; empty tables keep their header."""
    path = out_dir / name
    pd.DataFrame(rows, columns=None if rows else ["true_post_id", "filename", main_col]).to_csv(path, index=False, encoding="utf-8")
    pd.DataFrame(skipped, columns=["true_post_id", "filename", "duration_sec", "reason"]).to_csv(
        out_dir / f"skipped_media_{kind}.csv", index=False, encoding="utf-8"
    )
    return path


def run_asr_transcription(
    media_dir: Path,
    out_dir: Path,
    *,
    model_size: str = "small",
    max_duration_sec: float = 300.0,
) -> dict[str, Any]:
    if find_spec("faster_whisper") is None:
        return {
            "status": "pending_optional_package",
            "required_package": "faster-whisper",
        }
    if not media_dir.exists():
        return {"status": "no_media_dir", "media_dir": media_dir.as_posix()}

    files = _media_files(media_dir, VIDEO_EXTS | AUDIO_EXTS)
    if not files:
        return {"status": "no_local_audio_or_video", "media_dir": media_dir.as_posix()}

    revision = MODEL_REVISIONS[WHISPER_REPO] if WHISPER_REPO.endswith(f"-{model_size}") else None
    cache = FileCache(out_dir, "asr", [model_size, revision, "vad", "int8"])
    model: Any = None
    rows: list[dict[str, Any]] = []
    skipped: list[dict[str, Any]] = []
    for mf in files:
        post_id = _infer_post_id_from_filename(mf) or mf.stem
        try:
            duration = _media_duration(mf)
            # Check the cap before transcribing, otherwise livestreams would be processed for nothing.
            if duration is not None and duration > max_duration_sec:
                skipped.append({"true_post_id": post_id, "filename": mf.name, "duration_sec": round(duration, 2),
                                "reason": f"exceeds_{int(max_duration_sec)}s_cap"})
                continue
            key = sha256_file(mf)
            if key in cache.rows:
                rows.append({"true_post_id": post_id, "filename": mf.name, **cache.rows[key]})
                continue
            audio = _decode_audio(mf)
        except _file_errors() as exc:
            skipped.append(_read_error(mf, exc))
            continue
        if audio is None:
            skipped.append({"true_post_id": post_id, "filename": mf.name, "duration_sec": duration,
                            "reason": "no_audio_track"})
            continue
        if model is None:
            from faster_whisper import WhisperModel

            model = WhisperModel(model_size, device="cpu", compute_type="int8", revision=revision)
        segments, info = model.transcribe(audio, vad_filter=True)
        stats = summarize_segments(list(segments))
        total = len(audio) / 16000
        rms = float((audio**2).mean() ** 0.5) if len(audio) else 0.0
        row = cache.add(
            key,
            {
                "media_kind": "audio" if mf.suffix.lower() in AUDIO_EXTS else "video",
                "duration_sec": round(total, 2),
                "detected_asr_lang": str(getattr(info, "language", "unknown")),
                "asr_lang_probability": round(float(getattr(info, "language_probability", 0.0) or 0.0), 4),
                "speech_share": round(min(1.0, stats["speech_sec"] / total), 4) if total else None,
                "loudness_dbfs": round(20 * math.log10(rms), 2) if rms > 0 else None,
                **stats,
            },
        )
        rows.append({"true_post_id": post_id, "filename": mf.name, **row})

    out_path = _save_results(out_dir, "transcripts.csv", "asr", rows, skipped, "video_transcript")
    return {
        "status": "ok",
        "model": f"faster-whisper/{model_size}",
        "revision": revision,
        "n_transcribed": len(rows),
        "n_skipped": len(skipped),
        "output": out_path.as_posix(),
        "skipped": (out_dir / "skipped_media_asr.csv").as_posix(),
    }


def _ocr_frames(path: Path, every_sec: float, has_cv2: bool, max_frames: int = 60) -> Any:
    """Yield the image, or evenly spaced video frames, as BGR arrays.

    Up to max_frames x every_sec seconds one frame per interval is read; longer videos are
    covered completely with wider steps. Frames that look the same are read only once.
    """
    import numpy as np
    from PIL import Image

    if path.suffix.lower() in IMAGE_EXTS:
        with Image.open(path) as im:
            yield np.asarray(im.convert("RGB"))[:, :, ::-1].copy()
        return
    if not has_cv2:
        raise RuntimeError("cv2 missing")
    import cv2

    last = None
    for frame in _video_frames(path, every_sec, max_frames):
        small = cv2.cvtColor(cv2.resize(frame, (96, 54), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2GRAY).astype(np.int16)
        if last is not None and np.abs(small - last).max() < 6:
            continue
        last = small
        yield frame


def _video_frames(path: Path, every_sec: float, max_frames: int) -> Any:
    """Evenly spaced BGR frames over the whole video, one at a time."""
    import cv2

    cap = cv2.VideoCapture(str(path))
    try:
        if not cap.isOpened():
            raise ValueError("unreadable video")
        fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
        total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        step = max(1, int(fps * every_sec), math.ceil(total / max_frames) if total > 0 else 1)
        jump = step > 10 * fps and total > 0  # Seeking beats decoding only for wide steps.
        idx = sent = 0
        while sent < max_frames:
            if jump:
                if idx >= total or not cap.set(cv2.CAP_PROP_POS_FRAMES, idx):
                    break
                ok, frame = cap.read()
                if not ok:
                    break
                yield frame
                sent += 1
                idx += step
                continue
            if not cap.grab():
                break
            if idx % step == 0:
                ok, frame = cap.retrieve()
                if ok:
                    yield frame
                    sent += 1
            idx += 1
    finally:
        cap.release()


def run_ocr_extraction(
    media_dir: Path,
    out_dir: Path,
    *,
    min_conf: float = 0.4,
    keyframe_every_sec: float = 2.0,
    max_frames: int = 60,
) -> dict[str, Any]:
    if find_spec("easyocr") is None:
        return {"status": "pending_optional_package", "required_package": "easyocr"}
    if not media_dir.exists():
        return {"status": "no_media_dir", "media_dir": media_dir.as_posix()}

    from importlib.metadata import version

    media_files = _media_files(media_dir, IMAGE_EXTS | VIDEO_EXTS)
    if not media_files:
        return {"status": "no_local_media", "media_dir": media_dir.as_posix()}

    has_cv2 = find_spec("cv2") is not None
    cache = FileCache(out_dir, "ocr", [version("easyocr"), min_conf, keyframe_every_sec, max_frames])
    reader: Any = None
    rows: list[dict[str, Any]] = []
    skipped: list[dict[str, Any]] = []

    for mf in media_files:
        post_id = _infer_post_id_from_filename(mf) or mf.stem
        texts: list[str] = []
        n_frames = 0
        try:
            key = sha256_file(mf)
            if key in cache.rows:
                rows.append({"true_post_id": post_id, "filename": mf.name, **cache.rows[key]})
                continue
            for frame in _ocr_frames(mf, keyframe_every_sec, has_cv2, max_frames):
                n_frames += 1
                if reader is None:
                    import easyocr

                    seed_torch()
                    # verbose=False: the progress bar crashes on Windows consoles without UTF-8.
                    reader = easyocr.Reader(["de", "fr", "it", "en"], gpu=False, verbose=False)
                res = reader.readtext(frame, detail=1)
                texts.extend(str(txt) for _bbox, txt, conf in res if float(conf) >= min_conf)
        except _file_errors() as exc:  # A broken file must not stop the run.
            skipped.append(_read_error(mf, exc))
            continue
        merged_ocr = deduplicate_text_segments(texts, min_overlap_len=10)
        row = cache.add(
            key,
            {
                "media_kind": "image" if mf.suffix.lower() in IMAGE_EXTS else "video_keyframes",
                "n_frames_read": n_frames,
                "ocr_text": merged_ocr,
            },
        )
        rows.append({"true_post_id": post_id, "filename": mf.name, **row})

    out_path = _save_results(out_dir, "ocr_text.csv", "ocr", rows, skipped, "ocr_text")
    return {
        "status": "ok",
        "n_processed": len(rows),
        "n_skipped": len(skipped),
        "output": out_path.as_posix(),
    }


def _sample_frames(path: Path, every_sec: float = 2.0, max_frames: int = 20) -> list[Any]:
    """Evenly spaced RGB frames of a video as PIL images."""
    import cv2
    from PIL import Image

    return [Image.fromarray(cv2.cvtColor(f, cv2.COLOR_BGR2RGB)) for f in _video_frames(path, every_sec, max_frames)]


def run_vision_tagging(
    media_dir: Path,
    out_dir: Path,
    *,
    captions: dict[str, str] | None = None,
    batch_size: int = 16,
) -> dict[str, Any]:
    """Zero-shot motif tags and image-text alignment (NO face recognition or person ID)."""
    if find_spec("open_clip") is None or find_spec("PIL") is None:
        return {
            "status": "pending_optional_package",
            "required_packages": ["open-clip-torch", "pillow"],
        }
    if not media_dir.exists():
        return {"status": "no_media_dir", "media_dir": media_dir.as_posix()}

    has_cv2 = find_spec("cv2") is not None
    files = _media_files(media_dir, IMAGE_EXTS | (VIDEO_EXTS if has_cv2 else set()))
    if not files:
        return {"status": "no_local_images_or_videos", "media_dir": media_dir.as_posix()}

    import torch
    from PIL import Image

    cache = FileCache(out_dir, "vision", [*CLIP_MODEL, MODEL_REVISIONS[CLIP_REPO], VISUAL_MOTIF_PROMPTS])
    clip: dict[str, Any] = {}

    def load_clip() -> None:
        import open_clip
        from huggingface_hub import hf_hub_download

        seed_torch()
        weights = hf_hub_download(CLIP_REPO, "open_clip_pytorch_model.bin", revision=MODEL_REVISIONS[CLIP_REPO])
        clip["model"], _, clip["preprocess"] = open_clip.create_model_and_transforms(CLIP_MODEL[0], pretrained=weights)
        clip["tokenizer"] = open_clip.get_tokenizer(CLIP_MODEL[0])
        clip["model"].eval()
        clip["motifs"] = encode_text(list(VISUAL_MOTIF_PROMPTS))

    def encode_text(texts: list[str]) -> Any:
        feat = clip["model"].encode_text(clip["tokenizer"](texts))
        return feat / feat.norm(dim=-1, keepdim=True)

    rows: list[dict[str, Any]] = []
    skipped: list[dict[str, Any]] = []
    with torch.inference_mode():
        for mf in files:
            post_id = _infer_post_id_from_filename(mf) or mf.stem
            is_image = mf.suffix.lower() in IMAGE_EXTS
            try:
                caption = _norm_ws((captions or {}).get(post_id, ""))
                key = sha256_file(mf) + hashlib.sha256(caption.encode("utf-8")).hexdigest()[:16]
                if key in cache.rows:
                    rows.append({"true_post_id": post_id, "filename": mf.name, **cache.rows[key]})
                    continue
                if is_image:
                    with Image.open(mf) as im:
                        images = [im.convert("RGB")]
                else:
                    images = _sample_frames(mf)
                if not images:
                    raise ValueError("no frames")
                if not clip:
                    load_clip()
                feats = torch.cat([
                    clip["model"].encode_image(torch.stack([clip["preprocess"](im) for im in images[i : i + batch_size]]))
                    for i in range(0, len(images), batch_size)
                ])
            except _file_errors() as exc:
                skipped.append(_read_error(mf, exc))
                continue
            feats = feats / feats.norm(dim=-1, keepdim=True)
            # Average the frame probabilities so that a short scene cannot dominate a video.
            probs = (100.0 * feats @ clip["motifs"].T).softmax(dim=-1).mean(dim=0).tolist()
            best = int(max(range(len(probs)), key=probs.__getitem__))
            align = None
            if len(caption) >= 15:
                align = round(float((feats @ encode_text([caption]).T).mean()), 4)
            row = cache.add(
                key,
                {
                    "media_kind": "image" if is_image else "video_keyframes",
                    "n_frames": len(images),
                    "top_visual_motif": VISUAL_MOTIF_PROMPTS[best],
                    "top_motif_score": round(float(probs[best]), 4),
                    "image_text_alignment": align,
                    **{f"motif_{i}": round(float(v), 4) for i, v in enumerate(probs)},
                },
            )
            rows.append({"true_post_id": post_id, "filename": mf.name, **row})

    out_path = _save_results(out_dir, "visual_tags.csv", "vision", rows, skipped, "top_visual_motif")
    return {
        "status": "ok",
        "model": "/".join(CLIP_MODEL),
        "revision": MODEL_REVISIONS[CLIP_REPO],
        "motifs": dict(enumerate(VISUAL_MOTIF_PROMPTS)),
        "n_tagged": len(rows),
        "n_skipped": len(skipped),
        "videos_included": has_cv2,
        "output": out_path.as_posix(),
    }


def merge_modalities(posts_path: Path, out_dir: Path) -> Path:
    """Merge available modality CSVs onto posts_clean while keeping columns separated."""
    base_df = pd.read_csv(posts_path, dtype={"true_post_id": str})
    base_df["caption"] = base_df["text"].fillna("").astype(str)
    base_df["rescued_by_media"] = False
    # Stage 01 drops posts without caption. The guidelines keep them if audio or OCR has text,
    # so they are added here and removed again below if no modality yields enough text.
    short_path = posts_path.with_name("excluded_short_posts_audit.csv")
    if short_path.exists():
        short = pd.read_csv(short_path, dtype={"true_post_id": str})
        short = short[~short["true_post_id"].isin(set(base_df["true_post_id"]))].copy()
        if len(short):
            short["caption"] = ""
            short["rescued_by_media"] = True
            base_df = pd.concat([base_df, short], ignore_index=True)

    lang_path = out_dir / "language_verified.csv"
    if lang_path.exists():
        ldf = pd.read_csv(lang_path, dtype={"true_post_id": str})
        base_df = base_df.merge(
            ldf[["true_post_id", "lang_detected", "lang_confidence", "is_code_switching"]],
            on="true_post_id",
            how="left",
        )

    for name, col in (("transcripts.csv", "video_transcript"), ("ocr_text.csv", "ocr_text")):
        if (out_dir / name).exists():
            texts = pd.read_csv(out_dir / name, dtype={"true_post_id": str}).groupby("true_post_id", as_index=False)[col].apply(
                lambda s: deduplicate_text_segments(s.fillna("").tolist())
            )
            base_df = base_df.merge(texts, on="true_post_id", how="left")
            base_df[col] = base_df[col].fillna("")
        else:
            base_df[col] = ""

    vis_path = out_dir / "visual_tags.csv"
    if vis_path.exists():
        vdf = pd.read_csv(vis_path, dtype={"true_post_id": str})
        if "image_text_alignment" in vdf.columns:
            al = vdf.groupby("true_post_id", as_index=False)["image_text_alignment"].mean()
            base_df = base_df.merge(al, on="true_post_id", how="left")
        v_agg = vdf.groupby("true_post_id", as_index=False)["top_visual_motif"].apply(
            lambda s: "; ".join(sorted(set(s.dropna().astype(str))))
        )
        base_df = base_df.merge(v_agg, on="true_post_id", how="left")
    else:
        base_df["top_visual_motif"] = ""

    base_df["text_combined_dedup"] = [
        deduplicate_text_segments([c, tr, oc])
        for c, tr, oc in zip(base_df["caption"], base_df["video_transcript"], base_df["ocr_text"])
    ]

    enough = base_df["text_combined_dedup"].str.len() >= DEFAULT_MIN_TEXT_CHARS
    base_df = base_df[~base_df["rescued_by_media"] | enough].reset_index(drop=True)

    merged_path = out_dir / "posts_multimodal_merged.csv"
    base_df.to_csv(merged_path, index=False, encoding="utf-8")
    return merged_path


def run_multimodal_pipeline(
    *,
    posts_path: Path,
    media_dir: Path,
    out_dir: Path,
    run_lang: bool = False,
    run_asr: bool = False,
    run_ocr: bool = False,
    run_vision: bool = False,
    do_merge: bool = False,
    check_env_only: bool = False,
    seed: int = DEFAULT_SEED,
) -> dict[str, Any]:
    set_global_seed(seed)
    out_dir.mkdir(parents=True, exist_ok=True)
    pkg_status = check_optional_packages()
    stage_results: dict[str, Any] = {"packages": pkg_status}

    if check_env_only:
        print(f"[multimodal] optional_packages={json.dumps(pkg_status)}")
        return write_run_manifest(
            out_dir / "run_manifest.json",
            stage="multimodal_check_env",
            seed=seed,
            input_files=[posts_path] if posts_path.exists() else [],
            extra=stage_results,
        )

    posts_df = pd.read_csv(posts_path, dtype={"true_post_id": str})
    if run_lang:
        stage_results["language_detection"] = run_language_detection(posts_df, out_dir)
    if run_asr:
        stage_results["asr_transcription"] = run_asr_transcription(media_dir, out_dir)
    if run_ocr:
        stage_results["ocr_extraction"] = run_ocr_extraction(media_dir, out_dir)
    if run_vision:
        captions = dict(zip(posts_df["true_post_id"], posts_df["text"].fillna("").astype(str)))
        stage_results["vision_tagging"] = run_vision_tagging(media_dir, out_dir, captions=captions)
    if do_merge:
        merged_path = merge_modalities(posts_path, out_dir)
        stage_results["merged_output"] = merged_path.as_posix()

    manifest = write_run_manifest(
        out_dir / "run_manifest.json",
        stage="multimodal_extract",
        seed=seed,
        input_files=[posts_path],
        extra=stage_results,
    )
    print(f"[multimodal] completed stages={list(stage_results.keys())}")
    return manifest


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Optional multimodal pipeline: language detection, ASR, OCR, and zero-shot visual motif tagging."
    )
    parser.add_argument("--posts", type=Path, default=Path("artifacts/ingest/posts_clean.csv"))
    parser.add_argument("--media-dir", type=Path, default=Path("data/media"))
    parser.add_argument("--out-dir", type=Path, default=Path("artifacts/multimodal"))
    parser.add_argument("--check-env", action="store_true")
    parser.add_argument("--run-lang", action="store_true")
    parser.add_argument("--run-asr", action="store_true")
    parser.add_argument("--run-ocr", action="store_true")
    parser.add_argument("--run-vision", action="store_true")
    parser.add_argument("--merge", action="store_true")
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    run_multimodal_pipeline(
        posts_path=args.posts,
        media_dir=args.media_dir,
        out_dir=args.out_dir,
        run_lang=args.run_lang,
        run_asr=args.run_asr,
        run_ocr=args.run_ocr,
        run_vision=args.run_vision,
        do_merge=args.merge,
        check_env_only=args.check_env,
        seed=args.seed,
    )


if __name__ == "__main__":
    main()
