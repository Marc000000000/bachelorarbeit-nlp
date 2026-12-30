"""Co-occurrence and hashtag networks plus stylometric indicators per actor."""
from __future__ import annotations

import argparse
import itertools
import math
import re
import sys
from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

_ROOT = Path(__file__).resolve().parent.parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from reproducibility import set_global_seed, write_run_manifest  # noqa: E402
from src.common import load_analysis_frame, load_stage, save_fig, save_table, tokenize  # noqa: E402
from src.config import DEFAULT_SEED  # noqa: E402

_HASHTAG = re.compile(r"(?<!\w)#(\w+)")
_MENTION = re.compile(r"(?<!\w)@\w")
_WORD = re.compile(r"[^\W\d_]+")
_SENT = re.compile(r"[.!?…]+")
_EMOJI = re.compile("[\U0001F300-\U0001FAFF\u2600-\u27BF]")


def cooccurrence_network(
    docs: list[list[str]], *, min_docs: int = 3, max_terms: int = 60, min_npmi: float = 0.1, seed: int = DEFAULT_SEED
) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, Any]]:
    """Document-level NPMI network with Louvain communities."""
    import networkx as nx

    n = len(docs)
    sets = [set(d) for d in docs]
    freq = Counter(t for s in sets for t in s)
    terms = [t for t, c in sorted(freq.items(), key=lambda kv: (-kv[1], kv[0])) if c >= min_docs][:max_terms]
    keep = set(terms)
    pair = Counter(p for s in sets for p in itertools.combinations(sorted(s & keep), 2))
    edges = []
    for (a, b), c in sorted(pair.items()):
        if c < min_docs or c == n:
            continue
        npmi = math.log(c * n / (freq[a] * freq[b])) / -math.log(c / n)
        if npmi >= min_npmi:
            edges.append({"source": a, "target": b, "n_docs": c, "npmi": round(npmi, 4)})
    ecols = ["source", "target", "n_docs", "npmi"]
    if not edges:
        return pd.DataFrame(columns=ecols), pd.DataFrame(), {"status": "no_edges", "n_docs": n}
    g = nx.Graph()
    for e in edges:
        g.add_edge(e["source"], e["target"], weight=e["npmi"])
    comms = nx.community.louvain_communities(g, weight="weight", seed=seed)
    comm = {t: i for i, c in enumerate(sorted(comms, key=lambda c: (-len(c), min(c)))) for t in c}
    btw = nx.betweenness_centrality(g)
    nodes = pd.DataFrame([{"term": t, "n_docs": freq[t], "degree": g.degree(t), "strength": round(g.degree(t, weight="weight"), 4),
                           "betweenness": round(btw[t], 4), "community": comm[t]} for t in g.nodes])
    nodes = nodes.sort_values(["community", "strength"], ascending=[True, False]).reset_index(drop=True)
    return pd.DataFrame(edges), nodes, {
        "status": "ok", "n_docs": n, "n_nodes": g.number_of_nodes(), "n_edges": g.number_of_edges(),
        "n_communities": len(comms), "modularity": round(nx.community.modularity(g, comms, weight="weight"), 4),
    }


def plot_network(edges: pd.DataFrame, nodes: pd.DataFrame, title: str, path: Path, seed: int) -> str:
    import networkx as nx
    import plotly.graph_objects as go

    g = nx.Graph()
    g.add_nodes_from(nodes["term"])
    g.add_weighted_edges_from(edges[["source", "target", "npmi"]].itertuples(index=False, name=None))
    pos = nx.spring_layout(g, seed=seed, k=1.6 / math.sqrt(len(g)), iterations=150)
    ex, ey = [], []
    for a, b in g.edges:
        ex += [pos[a][0], pos[b][0], None]
        ey += [pos[a][1], pos[b][1], None]
    fig = go.Figure(go.Scatter(x=ex, y=ey, mode="lines", line=dict(width=0.6, color="#b8b8b8"), hoverinfo="skip", showlegend=False))
    for c, grp in nodes.groupby("community"):
        fig.add_trace(go.Scatter(
            x=[pos[t][0] for t in grp["term"]], y=[pos[t][1] for t in grp["term"]], mode="markers+text", text=grp["term"],
            textposition="top center", name=f"Community {c}", customdata=grp[["n_docs", "degree"]],
            hovertemplate="%{text}<br>Dokumente: %{customdata[0]}<br>Grad: %{customdata[1]}<extra></extra>",
            marker=dict(size=8 + 4 * np.sqrt(grp["n_docs"].to_numpy(float)))))
    fig.update_layout(title=title, xaxis_visible=False, yaxis_visible=False, plot_bgcolor="white")
    return save_fig(fig, path)


def mattr(words: list[str], window: int = 50) -> float | None:
    """Moving-average type-token ratio: lexical diversity that does not depend on text length."""
    if len(words) < window:
        return None
    return float(np.mean([len(set(words[i : i + window])) / window for i in range(len(words) - window + 1)]))


def style_row(text: str) -> dict[str, float]:
    words = _WORD.findall(text)
    n = len(words)
    sents = max(1, len([s for s in _SENT.split(text) if _WORD.search(s)]))
    return {
        "n_words": n,
        "words_per_sentence": n / sents,
        "lix": n / sents + 100 * sum(len(w) > 6 for w in words) / n if n else np.nan,
        "exclamations_per_100w": 100 * text.count("!") / n if n else np.nan,
        "questions_per_100w": 100 * text.count("?") / n if n else np.nan,
        "caps_share": sum(w.isupper() and len(w) > 2 for w in words) / n if n else np.nan,
        "emojis": len(_EMOJI.findall(text)),
        "hashtags": len(_HASHTAG.findall(text)),
        "mentions": len(_MENTION.findall(text)),
    }


def run(*, artifacts: Path, out_dir: Path, n_boot: int = 2000, seed: int = DEFAULT_SEED) -> dict[str, Any]:
    set_global_seed(seed)
    df, _ = load_analysis_frame(artifacts)
    info: dict[str, Any] = {}

    # One network per country: mixing languages would only reproduce the language split.
    for ctry, grp in df.groupby("country", sort=True):
        for tag, sub in (("all_posts", grp), ("protest_broad", grp[grp["is_youth_protest_broad"]]),
                         ("protest_strict", grp[grp["is_youth_protest_strict"]])):
            name = f"{ctry}_{tag}"
            if len(sub) < 15:
                info[name] = {"status": "skipped_too_few_documents", "n_docs": len(sub)}
                continue
            edges, nodes, meta = cooccurrence_network([tokenize(t) for t in sub["text"]],
                                                      min_docs=max(3, math.ceil(0.02 * len(sub))), seed=seed)
            info[name] = meta
            if meta["status"] == "ok":
                save_table(edges, out_dir / f"cooccurrence_edges_{name}.csv")
                save_table(nodes, out_dir / f"cooccurrence_nodes_{name}.csv")
                plot_network(edges, nodes, f"Kookkurrenznetz {ctry} ({tag}, n={len(sub)}, NPMI)",
                             out_dir / f"cooccurrence_{name}.html", seed)

    tags = df[["actor_id", "country", "is_youth_protest_strict"]].assign(
        hashtag=[sorted({h.lower() for h in _HASHTAG.findall(t)}) for t in df["text"]]).explode("hashtag").dropna(subset=["hashtag"])
    if len(tags):
        tab = tags.groupby(["actor_id", "country", "hashtag"]).agg(n_posts=("hashtag", "size"),
                                                                   n_protest_posts=("is_youth_protest_strict", "sum")).reset_index()
        tab = tab.sort_values(["actor_id", "n_posts", "hashtag"], ascending=[True, False, True])
        save_table(tab, out_dir / "hashtags_by_actor.csv")
        shared = tab.groupby("hashtag").agg(n_actors=("actor_id", "nunique"), n_posts=("n_posts", "sum")).reset_index()
        save_table(shared[shared["n_actors"] > 1].sort_values(["n_actors", "n_posts"], ascending=False), out_dir / "hashtags_shared.csv")
    info["hashtags"] = {"n_distinct": int(tags["hashtag"].nunique()) if len(tags) else 0}

    ci = load_stage("14_framing_affect").cluster_mean_ci
    style = pd.concat([df[["actor_id", "country", "date_utc"]], pd.DataFrame([style_row(t) for t in df["text"]], index=df.index)], axis=1)
    rows = []
    for a, grp in style.groupby("actor_id", sort=True):
        for m in [c for c in style.columns if c not in ("actor_id", "country", "date_utc")]:
            ok = grp[grp[m].notna()]
            if ok.empty:
                continue
            lo, hi, _ = ci(ok[m].to_numpy(float), ok["date_utc"].astype(str).to_numpy(), n_boot=n_boot, seed=seed)
            rows.append({"actor_id": a, "metric": m, "n_posts": len(ok), "mean": round(float(ok[m].mean()), 4),
                         "ci_low": round(lo, 4), "ci_high": round(hi, 4)})
        words = [w.lower() for t in df.loc[grp.index, "text"] for w in _WORD.findall(t)]
        val = mattr(words)
        rows.append({"actor_id": a, "metric": "mattr_50", "n_posts": len(grp), "mean": None if val is None else round(val, 4)})
    save_table(pd.DataFrame(rows), out_dir / "style_by_actor.csv", latex=True)
    print(f"[networks] {({k: v.get('status', v) for k, v in info.items()})}")
    return write_run_manifest(out_dir / "run_manifest.json", stage="networks_style", seed=seed,
                              input_files=[artifacts / "deductive" / "posts_classified.csv"],
                              extra={"results": info, "note": "LIX und MATTR nur innerhalb einer Sprache vergleichen. "
                                                              "Mentions werden nur gezaehlt, nie als Name gespeichert."})


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--artifacts-dir", type=Path, default=Path("artifacts"))
    p.add_argument("--out-dir", type=Path, default=None)
    p.add_argument("--seed", type=int, default=DEFAULT_SEED)
    a = p.parse_args()
    run(artifacts=a.artifacts_dir, out_dir=a.out_dir or a.artifacts_dir / "networks", seed=a.seed)


if __name__ == "__main__":
    main()
