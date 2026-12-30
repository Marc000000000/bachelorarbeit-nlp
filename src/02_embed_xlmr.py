from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

_ROOT = Path(__file__).resolve().parent.parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from reproducibility import seed_torch, set_global_seed, sha256_file, write_run_manifest  # noqa: E402
from src.common import embed_cached  # noqa: E402
from src.config import MODEL_REVISIONS  # noqa: E402


def embed_texts(
    texts: list[str],
    model_name: str,
    batch_size: int,
    device: str,
    normalize: bool = True,
    long_text: str = "chunk",
    info: dict | None = None,
    cache_dir: Path | None = None,
) -> np.ndarray:
    """long_text='chunk' reads complete texts, 'truncate' only the first max_seq_length tokens."""
    if long_text == "chunk":
        embeddings, details = embed_cached(texts, model_name, cache_dir=cache_dir, batch_size=batch_size, device=device)
        if info is not None:
            info.update(details)
        return embeddings
    if long_text != "truncate":
        raise ValueError(f"Unknown long_text mode: {long_text}")
    from sentence_transformers import SentenceTransformer

    seed_torch()
    model = SentenceTransformer(model_name, revision=MODEL_REVISIONS.get(model_name), device=device)
    embeddings = model.encode(
        texts,
        batch_size=batch_size,
        show_progress_bar=True,
        convert_to_numpy=True,
        normalize_embeddings=normalize,
    )
    return embeddings.astype(np.float32, copy=False)


def main() -> None:
    parser = argparse.ArgumentParser(description="Compute and cache multilingual embeddings.")
    parser.add_argument("--input", type=Path, required=True, help="CSV/Parquet with text column")
    parser.add_argument("--text-col", type=str, default="text", help="Column containing post text")
    parser.add_argument(
        "--model",
        type=str,
        default="sentence-transformers/paraphrase-multilingual-mpnet-base-v2",
        help="HuggingFace/SentenceTransformer model ID (or XLM-R-based variant)",
    )
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--out-dir", type=Path, default=Path("artifacts/embeddings"))
    parser.add_argument("--long-text", choices=["chunk", "truncate"], default="chunk",
                        help="chunk = average over all parts of long posts; truncate = old behaviour")
    parser.add_argument("--force", action="store_true", help="Recompute even if hash matches")
    args = parser.parse_args()

    set_global_seed(args.seed)
    if args.input.suffix.lower() == ".parquet":
        df = pd.read_parquet(args.input)
    else:
        df = pd.read_csv(args.input)

    if args.text_col not in df.columns:
        raise ValueError(f"Column '{args.text_col}' not found in {args.input}")

    texts = df[args.text_col].fillna("").astype(str).tolist()
    input_hash = sha256_file(args.input)

    args.out_dir.mkdir(parents=True, exist_ok=True)
    emb_path = args.out_dir / "embeddings.npy"
    meta_path = args.out_dir / "embedding_meta.json"
    manifest_path = args.out_dir / "run_manifest.json"

    cache_hit = False
    details: dict = {}
    if not args.force and emb_path.exists() and meta_path.exists():
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        # Caches from before this option have no long_text entry and are recomputed.
        if (
            meta.get("input_sha256") == input_hash
            and meta.get("model") == args.model
            and meta.get("long_text") == args.long_text
            and meta.get("revision") == MODEL_REVISIONS.get(args.model)
        ):
            embeddings = np.load(emb_path)
            cache_hit = True
            device = meta["device"]

    if not cache_hit:
        import torch

        device = "cuda" if torch.cuda.is_available() else "cpu"
        embeddings = embed_texts(
            texts=texts,
            model_name=args.model,
            batch_size=args.batch_size,
            device=device,
            normalize=True,
            long_text=args.long_text,
            info=details,
            # --force also ignores the text cache.
            cache_dir=None if args.force else args.out_dir.parent / "cache",
        )
        np.save(emb_path, embeddings)
        meta = {
            "input_file": args.input.as_posix(),
            "input_sha256": input_hash,
            "model": args.model,
            "revision": MODEL_REVISIONS.get(args.model),
            "device": device,
            "n_rows": len(texts),
            "shape": list(embeddings.shape),
            "normalized_l2": True,
            "long_text": args.long_text,
            "long_text_info": details,
        }
        meta_path.write_text(json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8")

    write_run_manifest(
        manifest_path,
        stage="embed",
        seed=args.seed,
        input_files=[args.input],
        extra={
            "cache_hit": cache_hit,
            "device": device,
            "model": args.model,
            "revision": MODEL_REVISIONS.get(args.model),
            "shape": list(embeddings.shape),
            "long_text": args.long_text,
            "long_text_info": meta.get("long_text_info"),
        },
    )
    print(f"Done (cache_hit={cache_hit}, device={device}, shape={embeddings.shape})")


if __name__ == "__main__":
    main()
