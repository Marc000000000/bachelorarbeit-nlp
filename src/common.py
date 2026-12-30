"""Shared helpers for the extended analysis stages (11-20)."""
from __future__ import annotations

import codecs
import csv
import hashlib
import importlib.util
import json
import os
import re
import sys
import unicodedata
from pathlib import Path
from types import ModuleType
from typing import Any, Callable

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from reproducibility import seed_torch  # noqa: E402
from src.config import ACTORS, MODEL_REVISIONS, PROTEST_REGEX_PATTERNS, STOPWORDS_MULTI, ActorMeta  # noqa: E402

_TOKEN_RE = re.compile(r"[^\W\d_]{3,}")
_LATIN_TOKEN_RE = re.compile(r"[a-zA-ZÀ-ÿ]{3,}")
_URL_RE = re.compile(r"https?://\S+|www\.\S+", flags=re.IGNORECASE)
# Anonymisation placeholders written by stage 00b must not become vocabulary.
_PLACEHOLDER_RE = re.compile(r"\[(?:EMAIL|URL|PHONE)\]|@USER")
_MENTION_RE = re.compile(r"@[\w.\-]+")

_COMPILED_PROTEST = {name: re.compile(p, flags=re.IGNORECASE) for name, p in PROTEST_REGEX_PATTERNS.items()}

MIN_N_INTERPRETABLE = 5


def load_stage(stem: str) -> ModuleType:
    """Import a stage whose file name starts with a digit, e.g. '05_sentiment_bootstrap'."""
    name = f"stage_{stem}"
    if name in sys.modules:
        return sys.modules[name]
    spec = importlib.util.spec_from_file_location(name, ROOT / "src" / f"{stem}.py")
    if spec is None or spec.loader is None:
        raise ImportError(f"Stage not found: {stem}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    try:
        spec.loader.exec_module(module)
    except BaseException:
        sys.modules.pop(name, None)
        raise
    return module


_APOSTROPHES = str.maketrans({"\u2019": "'", "\u2018": "'", "\u02bc": "'", "\u00b4": "'", "`": "'"})


def match_form(text: Any) -> str:
    """Spelling variant used only for word-list matching; stored texts stay as they are.

    Unifies composed/decomposed accents, decorative Unicode letters and typographic apostrophes.
    """
    return unicodedata.normalize("NFKC", str(text or "").translate(_APOSTROPHES)).translate(_APOSTROPHES)


def match_protest_keywords(text: str) -> tuple[bool, list[str]]:
    s = match_form(text)
    hits = [name for name, pattern in _COMPILED_PROTEST.items() if pattern.search(s)]
    return bool(hits), hits


def match_actor(owner_name: Any, owner_username: Any) -> ActorMeta | None:
    """Find the actor by full name, so relatives and namesakes are not mixed in."""
    for value in (owner_name, owner_username):
        if value is None or value != value:
            continue
        plain = unicodedata.normalize("NFKD", str(value)).lower()
        key = "".join(c for c in plain if "a" <= c <= "z")
        for actor in ACTORS:
            if any(tok in key for tok in actor.match_tokens):
                return actor
    return None


class RowCache:
    """One result row per distinct text on disk, so that no text is ever scored twice.

    Only hashes and numbers are stored, never the text. Results are written after every block:
    an interrupted run continues where it stopped, and new exports only cost the new texts.
    """

    def __init__(self, directory: Path | None, name: str, tag: Any) -> None:
        digest = hashlib.sha256(json.dumps(tag, sort_keys=True, ensure_ascii=False).encode("utf-8")).hexdigest()[:12]
        self.path = None if directory is None else Path(directory) / f"{name}_{digest}.npz"
        self.columns: list[str] = []
        self._pos: dict[str, int] = {}
        self._rows: np.ndarray | None = None
        if self.path is not None and self.path.exists():
            with np.load(self.path, allow_pickle=False) as z:
                self._pos = {k: i for i, k in enumerate(z["keys"].tolist())}
                self._rows, self.columns = z["rows"], z["columns"].tolist()

    @staticmethod
    def key(text: str) -> str:
        return hashlib.sha256(text.encode("utf-8", "surrogatepass")).hexdigest()[:32]

    def get(self, texts: list[str], compute: Callable[[list[str]], Any], *, block: int = 2000) -> np.ndarray:
        """`compute` returns an array, or (array, column names); it only sees unknown texts."""
        keys = [self.key(t) for t in texts]
        missing: dict[str, str] = {k: t for k, t in zip(keys, texts) if k not in self._pos}
        todo = list(missing.items())
        for s in range(0, len(todo), block):
            part = todo[s : s + block]
            res = compute([t for _, t in part])
            if isinstance(res, tuple):
                res, self.columns = res[0], [str(c) for c in res[1]]
            res = np.asarray(res, dtype=np.float32)
            start = 0 if self._rows is None else len(self._rows)
            self._rows = res if self._rows is None else np.concatenate([self._rows, res])
            self._pos.update({k: start + i for i, (k, _) in enumerate(part)})
            self._save()
        if self._rows is None:
            return np.zeros((0, 0), dtype=np.float32)
        return self._rows[[self._pos[k] for k in keys]]

    def _save(self) -> None:
        if self.path is None:
            return
        self.path.parent.mkdir(parents=True, exist_ok=True)
        tmp = self.path.with_suffix(".tmp.npz")
        np.savez(tmp, keys=np.array(list(self._pos), dtype="U32"), rows=self._rows, columns=np.array(self.columns, dtype=str))
        os.replace(tmp, self.path)  # Never leaves a half-written cache behind.


def bootstrap_ratio(sums: np.ndarray, counts: np.ndarray, *, n_boot: int, seed: int, max_cells: int = 4_000_000) -> np.ndarray:
    """Cluster bootstrap of sum/count from per-cluster totals, in blocks of bounded memory."""
    g = len(counts)
    rng = np.random.default_rng(seed)
    step = max(1, max_cells // max(g, 1))
    out = np.empty(n_boot)
    for s in range(0, n_boot, step):
        idx = rng.integers(0, g, size=(min(step, n_boot - s), g))
        out[s : s + len(idx)] = sums[idx].sum(axis=1) / np.maximum(counts[idx].sum(axis=1), 1e-12)
    return out


class PrecomputedReduction:
    """Hands an existing UMAP projection to BERTopic instead of computing it again."""

    def __init__(self, reduced: np.ndarray) -> None:
        self.reduced = reduced

    def fit(self, _x: Any, y: Any = None) -> "PrecomputedReduction":
        return self

    def transform(self, _x: Any) -> np.ndarray:
        return self.reduced

    def fit_transform(self, _x: Any, y: Any = None) -> np.ndarray:
        return self.reduced


def umap_2d(emb: np.ndarray, *, n_neighbors: int, seed: int, cache_dir: Path | None) -> np.ndarray:
    """2D map for figures; stages 06 and 08 draw the same map several times."""
    digest = hashlib.sha256(np.ascontiguousarray(emb).tobytes() + f"|{emb.shape}|{n_neighbors}|{seed}".encode()).hexdigest()[:24]
    path = None if cache_dir is None else Path(cache_dir) / f"umap2d_{digest}.npy"
    if path is not None and path.exists():
        return np.load(path)
    from umap import UMAP

    xy = UMAP(n_neighbors=n_neighbors, n_components=2, min_dist=0.1, metric="cosine", random_state=seed).fit_transform(emb)
    if path is not None:
        path.parent.mkdir(parents=True, exist_ok=True)
        np.save(path, xy)
    return xy


def l2_normalize(arr: np.ndarray) -> np.ndarray:
    x = np.asarray(arr, dtype=np.float32)
    norms = np.linalg.norm(x, axis=-1, keepdims=True)
    return x / np.where(norms > 0, norms, 1.0)


def tokenize_clean(text: str) -> list[str]:
    """Simpler tokenizer of stages 04 and 08 (Latin letters only, mentions are kept)."""
    stripped = _URL_RE.sub(" ", str(text).lower())
    return [tok for tok in _LATIN_TOKEN_RE.findall(stripped) if tok not in STOPWORDS_MULTI]


def tokenize(text: str) -> list[str]:
    s = _PLACEHOLDER_RE.sub(" ", str(text))
    s = _MENTION_RE.sub(" ", _URL_RE.sub(" ", s)).lower()
    return [t for t in _TOKEN_RE.findall(s) if t not in STOPWORDS_MULTI]


def detect_encoding_and_delim(path: Path) -> tuple[str, str]:
    with path.open("rb") as fh:
        raw = fh.read(8192)
    if raw.startswith(b"\xef\xbb\xbf"):
        enc = "utf-8-sig"
        sample = raw.decode(enc, errors="replace")
    else:
        try:
            sample = codecs.getincrementaldecoder("utf-8-sig")().decode(raw)  # A character cut off at the end is fine.
            enc = "utf-8"
        except UnicodeDecodeError:
            sample = raw.decode("latin-1", errors="replace")
            enc = "latin-1"
    try:
        dialect = csv.Sniffer().sniff(sample, delimiters=",;\t")
        delim = dialect.delimiter
    except csv.Error:
        delim = ","
    return enc, delim


def read_table(path: Path) -> pd.DataFrame:
    """Read a pipeline CSV while keeping every ID column as an exact string."""
    header = pd.read_csv(path, nrows=0).columns
    ids = {c: str for c in ("true_post_id", "true_comment_id", "doc_id") if c in header}
    df = pd.read_csv(path, dtype=ids, low_memory=False)
    if "text" in df.columns:
        df["text"] = df["text"].fillna("").astype(str)
    return df


def load_analysis_frame(artifacts: Path) -> tuple[pd.DataFrame, np.ndarray]:
    """Posts with dimension, sentiment and both protest filters, row-aligned to embeddings."""
    sentiment = artifacts / "sentiment" / "sentiment_by_post.csv"
    classified = artifacts / "deductive" / "posts_classified.csv"
    path = sentiment if sentiment.exists() else classified
    if not path.exists():
        raise FileNotFoundError(f"{classified} fehlt. Bitte zuerst src/07_run_pipeline.py ausfuehren.")
    df = read_table(path)
    emb = l2_normalize(np.load(artifacts / "embeddings" / "embeddings.npy"))
    if len(df) != len(emb):
        raise ValueError(f"Row mismatch: {len(df)} posts vs {len(emb)} embeddings.")
    return add_protest_flags(df), emb


def add_protest_flags(df: pd.DataFrame) -> pd.DataFrame:
    """Add the lexicon filter from stage 10 (strict = youth protest, broad = any protest)."""
    flt = load_stage("10_filter_youth_protests")
    terms = flt.load_lexicons({k: ROOT / v for k, v in flt.DEFAULT_LEXICON_FILES.items()})
    known: dict[str, dict[str, Any]] = {}  # Copied comments are evaluated once.
    res = [known[t] if t in known else known.setdefault(t, flt.evaluate_text(t, terms)) for t in df["text"]]
    out = df.copy()
    out["is_youth_protest_strict"] = [bool(r["is_youth_protest_strict"]) for r in res]
    out["is_youth_protest_broad"] = [bool(r["is_youth_protest_broad"]) for r in res]
    out["match_rule"] = [r["match_rule"] for r in res]
    return out


def adjust_pvalues(p: Any, method: str = "bh") -> np.ndarray:
    """Benjamini-Hochberg ('bh') or Holm ('holm') adjusted p-values; NaN is ignored."""
    p = np.asarray(p, dtype=float)
    out = np.full(p.shape, np.nan)
    ok = np.isfinite(p)
    vals = p[ok]
    m = len(vals)
    if m == 0:
        return out
    order = np.argsort(vals)
    ranked = vals[order]
    if method == "bh":
        adj = np.minimum.accumulate((ranked * m / np.arange(1, m + 1))[::-1])[::-1]
    elif method == "holm":
        adj = np.maximum.accumulate(ranked * (m - np.arange(m)))
    else:
        raise ValueError(f"Unknown method: {method}")
    back = np.empty(m)
    back[order] = np.clip(adj, 0.0, 1.0)
    out[ok] = back
    return out


def save_table(df: pd.DataFrame, path: Path, *, latex: bool = False) -> str:
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(path, index=False, encoding="utf-8")
    if latex and len(df):
        tex = df.to_latex(index=False, escape=True, float_format="%.3f", na_rep="--")
        path.with_suffix(".tex").write_text(tex, encoding="utf-8")
    return path.as_posix()


def save_fig(fig: Any, path: Path) -> str:
    path.parent.mkdir(parents=True, exist_ok=True)
    # One shared plotly.min.js per folder keeps every chart small and usable offline.
    fig.write_html(str(path), include_plotlyjs="directory", full_html=True)
    return path.as_posix()


def assert_not_coded(path: Path, label_cols: tuple[str, ...]) -> None:
    """Refuse to overwrite a sheet in which somebody has already entered codes."""
    if not path.exists():
        return
    old = pd.read_csv(path, dtype=str)
    for col in label_cols:
        if col in old.columns and old[col].fillna("").str.strip().ne("").any():
            raise FileExistsError(
                f"{path} enthaelt bereits manuelle Codierungen ({col}). "
                "Datei zuerst sichern oder umbenennen, dann erneut starten."
            )


def chunk_texts(tok: Any, texts: list[str], size: int) -> tuple[list[str], np.ndarray, np.ndarray]:
    """Split long texts at token boundaries. Returns chunks, owner index and token counts.

    Protest posts are much longer than average, so plain truncation would hide their content.
    """
    chunks: list[str] = []
    owner: list[int] = []
    weight: list[int] = []
    for i, t in enumerate(texts):
        off = tok(t, add_special_tokens=False, return_offsets_mapping=True, truncation=False, verbose=False)["offset_mapping"]
        for s in range(0, max(1, len(off)), size):
            part = off[s : s + size]
            chunks.append(t[part[0][0] : part[-1][1]] if part else t)
            owner.append(i)
            weight.append(max(1, len(part)))
    return chunks, np.array(owner), np.array(weight, dtype=np.float32)


def pool_chunks(values: np.ndarray, owner: np.ndarray, weight: np.ndarray, n: int, how: str) -> np.ndarray:
    """'mean' = token-weighted average, 'max' = present anywhere in the text."""
    if how == "max":
        out = np.zeros((n, values.shape[1]), dtype=np.float32)
        np.maximum.at(out, owner, values)
        return out
    out = np.zeros((n, values.shape[1]), dtype=np.float32)
    np.add.at(out, owner, values * weight[:, None])
    return out / np.bincount(owner, weights=weight, minlength=n)[:, None].astype(np.float32)


def encode_chunks(model: Any, texts: list[str], *, batch_size: int = 32, prefix: str = "") -> tuple[np.ndarray, np.ndarray, int]:
    """Unit vectors for complete texts, tokens per text and the chunk size."""
    reserve = 2 + (len(model.tokenizer(prefix, add_special_tokens=False)["input_ids"]) if prefix else 0)
    size = int(model.max_seq_length) - reserve
    chunks, owner, weight = chunk_texts(model.tokenizer, texts, size)
    emb = model.encode([prefix + c for c in chunks], batch_size=batch_size, normalize_embeddings=True,
                       convert_to_numpy=True, show_progress_bar=False)
    pooled = l2_normalize(pool_chunks(np.asarray(emb, dtype=np.float32), owner, weight, len(texts), "mean"))
    return pooled, np.bincount(owner, weights=weight, minlength=len(texts)), size


def _length_info(tokens: np.ndarray, size: int) -> dict[str, Any]:
    return {
        "chunk_tokens": int(size),
        "n_texts": len(tokens),
        "n_texts_longer_than_limit": int((tokens > size).sum()),
        "token_share_read_if_truncated": round(float(np.minimum(tokens, size).sum() / max(tokens.sum(), 1)), 4),
    }


def embed_cached(texts: list[str], model_name: str, *, cache_dir: Path | None, revision: str | None = None,
                 batch_size: int = 32, prefix: str = "", device: str = "cpu") -> tuple[np.ndarray, dict[str, Any]]:
    """Embed complete texts with a disk cache; the model is only loaded if a text is new.

    The main model reads only 128 tokens. Longer texts are split, every part is embedded and the
    parts are averaged by token count.
    """
    revision = revision or MODEL_REVISIONS.get(model_name)
    loaded: list[Any] = []

    def compute(new: list[str]) -> np.ndarray:
        if not loaded:
            from sentence_transformers import SentenceTransformer

            seed_torch()
            loaded.append(SentenceTransformer(model_name, revision=revision, device=device))
        emb, tokens, size = encode_chunks(loaded[0], new, batch_size=batch_size, prefix=prefix)
        return np.column_stack([emb, tokens, np.full(len(new), size)])

    rows = RowCache(cache_dir, "embeddings", [model_name, revision, prefix, "chunk"]).get(texts, compute)
    if not len(rows):
        return rows, _length_info(np.zeros(0), 0)
    return rows[:, :-2].copy(), _length_info(rows[:, -2], int(rows[0, -1]))
