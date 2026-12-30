"""RQ3: audience reactions, engagement regression and event/peak analysis (descriptive only)."""
from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy import stats

_ROOT = Path(__file__).resolve().parent.parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from reproducibility import set_global_seed, write_run_manifest  # noqa: E402
from src.common import adjust_pvalues, load_analysis_frame, save_fig, save_table  # noqa: E402
from src.config import DEFAULT_SEED, WINDOW_END_UTC, WINDOW_START_UTC  # noqa: E402

COUNTS = ("reaction_count", "comment_count", "share_count")
RATIOS = ("angry_ratio", "love_ratio", "haha_ratio", "sad_ratio")
EVENT_COLUMNS = ["date_utc", "country", "event_type", "label", "source_url"]


def ols_cluster(y: np.ndarray, x: pd.DataFrame, clusters: np.ndarray) -> pd.DataFrame:
    """OLS with CR1 cluster-robust standard errors and t(G-1) inference.

    Columns that are linearly dependent on earlier ones are dropped, never silently: they stay
    in the output with status 'dropped_collinear'.
    """
    keep: list[str] = []
    rank = 0
    for c in x.columns:
        r = np.linalg.matrix_rank(x[[*keep, c]].to_numpy(float))
        if r > rank:
            keep.append(c)
            rank = r
    xm = x[keep].to_numpy(float)
    n, k = xm.shape
    codes, uniq = pd.factorize(clusters)
    g = len(uniq)
    if n <= k or g < 2:
        return pd.DataFrame()
    bread = np.linalg.inv(xm.T @ xm)
    beta = bread @ xm.T @ y
    resid = y - xm @ beta
    scores = np.zeros((g, k))
    np.add.at(scores, codes, xm * resid[:, None])
    v = bread @ (scores.T @ scores) @ bread * (g / (g - 1)) * ((n - 1) / (n - k))
    se = np.sqrt(np.clip(np.diag(v), 0, None))
    with np.errstate(divide="ignore", invalid="ignore"):
        t = beta / se
    crit = stats.t.ppf(0.975, g - 1)
    out = pd.DataFrame({"term": keep, "coef": beta, "se_cluster": se, "t": t, "p": 2 * stats.t.sf(np.abs(t), g - 1),
                        "ci_low": beta - crit * se, "ci_high": beta + crit * se, "status": "ok"})
    dropped = [c for c in x.columns if c not in keep]
    if dropped:
        out = pd.concat([out, pd.DataFrame({"term": dropped, "status": "dropped_collinear"})], ignore_index=True)
    sst = float(((y - y.mean()) ** 2).sum())
    return out.assign(n_obs=n, n_clusters=g, r2=round(1 - float(resid @ resid) / sst, 4) if sst > 0 else None)


def design_matrix(df: pd.DataFrame, protest_col: str) -> pd.DataFrame:
    x = pd.DataFrame({"intercept": 1.0, "protest_post": df[protest_col].astype(float)}, index=df.index)
    if "sentiment_score_cont" in df.columns:
        x["sentiment_pos_minus_neg"] = df["sentiment_score_cont"].astype(float)
    for d in ("pluralism", "parliamentarism", "constitutionalism"):
        x[f"dim_{d}"] = (df["dimension"] == d).astype(float)
    x["log_words"] = np.log1p(df["word_count"].astype(float))
    x["has_video"] = (df["n_videos"] > 0).astype(float)
    x["has_image"] = (df["n_images"] > 0).astype(float)
    actors = sorted(df["actor_id"].unique())
    for a in actors[1:]:
        x[f"fe_actor_{a}"] = (df["actor_id"] == a).astype(float)
    month = df["date_utc"].astype(str).str[:7]
    for m in sorted(month.unique())[1:]:
        x[f"fe_month_{m}"] = (month == m).astype(float)
    return x


def engagement_models(df: pd.DataFrame, protest_col: str) -> pd.DataFrame:
    parts = []
    specs = [(c, np.log1p(df[c].astype(float)), df[c].notna(), "log1p") for c in COUNTS]
    has_views = df["views"] > 0
    specs += [(f"{c}_per_view", np.log1p(df[c].astype(float)) - np.log(df["views"].where(has_views)), has_views & df[c].notna(), "log_rate")
              for c in COUNTS]
    specs += [(c, df[c].astype(float), df[c].notna(), "share") for c in RATIOS]
    for name, y, ok, scale in specs:
        sub = df[ok]
        if len(sub) < 30:
            continue
        res = ols_cluster(y[ok].to_numpy(float), design_matrix(sub, protest_col), sub["date_utc"].astype(str).to_numpy())
        if len(res):
            parts.append(res.assign(outcome=name, scale=scale))
    if not parts:
        return pd.DataFrame()
    out = pd.concat(parts, ignore_index=True)
    out["percent_change"] = np.where(out["scale"] != "share", (np.exp(out["coef"].astype(float)) - 1) * 100, np.nan)
    # FDR correction over substantive terms only; fixed effects are nuisance parameters.
    sub_terms = ~out["term"].str.startswith("fe_") & out["term"].ne("intercept")
    out["p_bh"] = np.nan
    out.loc[sub_terms, "p_bh"] = adjust_pvalues(out.loc[sub_terms, "p"].to_numpy(float))
    front = ["outcome", "scale", "term", "coef", "ci_low", "ci_high", "percent_change", "p", "p_bh"]
    return out[[*front, *[c for c in out.columns if c not in front]]].round(5)


def cliffs_delta(a: np.ndarray, b: np.ndarray) -> float:
    u = stats.mannwhitneyu(a, b, alternative="two-sided").statistic
    return float(2 * u / (len(a) * len(b)) - 1)


def protest_vs_rest(df: pd.DataFrame, protest_col: str) -> pd.DataFrame:
    """Within-actor comparison, so actors with large audiences do not drive the result."""
    rows = []
    for actor, grp in df.groupby("actor_id", sort=True):
        for m in (*COUNTS, *RATIOS):
            v = grp[m].astype(float)
            a, b = v[grp[protest_col] & v.notna()].to_numpy(), v[~grp[protest_col] & v.notna()].to_numpy()
            rec = {"actor_id": actor, "metric": m, "n_protest": len(a), "n_rest": len(b)}
            if len(a) >= 5 and len(b) >= 5:
                rec.update(median_protest=float(np.median(a)), median_rest=float(np.median(b)),
                           cliffs_delta=round(cliffs_delta(a, b), 4),
                           p=float(stats.mannwhitneyu(a, b, alternative="two-sided").pvalue), status="ok")
            else:
                rec.update(p=np.nan, status="too_few_posts")
            rows.append(rec)
    out = pd.DataFrame(rows)
    out["p_bh"] = adjust_pvalues(out["p"].to_numpy(float))
    return out.round(5)


def actor_differences(df: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for m in [*RATIOS, *(["sentiment_score_cont"] if "sentiment_score_cont" in df.columns else [])]:
        groups = [g[m].dropna().to_numpy(float) for _, g in df.groupby("actor_id")]
        groups = [g for g in groups if len(g) >= 5]
        if len(groups) < 2 or np.ptp(np.concatenate(groups)) == 0:
            continue
        h = stats.kruskal(*groups)
        n, k = sum(map(len, groups)), len(groups)
        rows.append({"metric": m, "k_actors": k, "n_posts": n, "kruskal_h": round(float(h.statistic), 3), "p": float(h.pvalue),
                     "epsilon_squared": round(max(0.0, (float(h.statistic) - k + 1) / (n - k)), 4)})
    out = pd.DataFrame(rows)
    if len(out):
        out["p_bh"] = adjust_pvalues(out["p"].to_numpy(float))
    return out


def daily_series(df: pd.DataFrame, protest_col: str, start: str, end: str) -> pd.DataFrame:
    """Full calendar per country. Days before a country's first post are marked uncovered."""
    days = pd.date_range(start, end, freq="D").strftime("%Y-%m-%d")
    parts = []
    for ctry, grp in df.groupby("country", sort=True):
        s = pd.DataFrame(index=pd.Index(days, name="date_utc"))
        s["n_posts"] = grp.groupby("date_utc").size().reindex(days, fill_value=0).to_numpy()
        s["n_protest"] = grp[grp[protest_col]].groupby("date_utc").size().reindex(days, fill_value=0).to_numpy()
        s["covered"] = (s.index >= grp["date_utc"].min()) & (s.index <= grp["date_utc"].max())
        ref = s.loc[s["covered"], "n_protest"].astype(float)
        med = float(ref.median())
        mad = float((ref - med).abs().median()) * 1.4826
        # Robust peak rule; the floor of 2 avoids calling single posts a peak in sparse series.
        thr = max(2.0, med + 3 * mad)
        s["peak_threshold"] = round(thr, 3)
        s["is_peak"] = s["covered"] & (s["n_protest"] >= thr)
        parts.append(s.reset_index().assign(country=ctry))
    return pd.concat(parts, ignore_index=True)


def event_study(daily: pd.DataFrame, events_path: Path, window: int = 2) -> tuple[pd.DataFrame, str]:
    """Protest posts around documented events. Needs a sourced event list from the user.

    `overlap` marks windows that contain the day of another event in the same country or one of the
    `window` days after it. An overlapping "before" window is no quiet baseline.
    """
    if not events_path.exists():
        return pd.DataFrame(), "pending_no_event_file"
    ev = pd.read_csv(events_path, dtype=str).dropna(how="all")
    missing = set(EVENT_COLUMNS) - set(ev.columns)
    if missing:
        raise ValueError(f"{events_path}: missing columns {sorted(missing)}")
    if ev.empty:
        return pd.DataFrame(), "pending_event_file_empty"
    if ev["source_url"].fillna("").str.strip().eq("").any():
        raise ValueError(f"{events_path}: every event needs a source_url.")
    rows = []
    days = pd.to_datetime(ev["date_utc"])
    for i, e in enumerate(ev.itertuples(index=False)):
        day = days.iloc[i]
        gap = (days - day).dt.days[(ev["country"] == e.country) & (np.arange(len(ev)) != i)]
        d = daily[(daily["country"] == e.country) & daily["covered"]]
        rel = (pd.to_datetime(d["date_utc"]) - day).dt.days
        for phase, first, last in (("before", -window, -1), ("after", 0, window)):
            sel = d[rel.between(first, last)]
            others = sorted(ev.loc[gap[gap.between(first - window, last)].index, "date_utc"])
            rows.append({"event_date": e.date_utc, "country": e.country, "event_type": e.event_type, "label": e.label,
                         "phase": phase, "n_days": len(sel), "n_posts": int(sel["n_posts"].sum()),
                         "n_protest": int(sel["n_protest"].sum()), "overlap": bool(others), "overlaps_with": ";".join(others),
                         "source_checked": getattr(e, "source_checked", "")})
    return pd.DataFrame(rows), "ok"


def run(*, artifacts: Path, out_dir: Path, events_path: Path, seed: int = DEFAULT_SEED) -> dict[str, Any]:
    set_global_seed(seed)
    df, _ = load_analysis_frame(artifacts)
    info: dict[str, Any] = {}
    for tag in ("strict", "broad"):
        col = f"is_youth_protest_{tag}"
        save_table(engagement_models(df, col), out_dir / f"engagement_regression_{tag}.csv", latex=tag == "strict")
        save_table(protest_vs_rest(df, col), out_dir / f"protest_vs_rest_{tag}.csv")
        daily = daily_series(df, col, WINDOW_START_UTC[:10], WINDOW_END_UTC[:10])
        save_table(daily, out_dir / f"daily_series_{tag}.csv")
        ev, status = event_study(daily, events_path)
        if len(ev):
            save_table(ev, out_dir / f"event_windows_{tag}.csv")
        info[tag] = {"n_protest": int(df[col].sum()), "event_study": status,
                     "peaks": daily.loc[daily["is_peak"], ["country", "date_utc", "n_protest"]].to_dict("records")}
        import plotly.express as px

        fig = px.bar(daily, x="date_utc", y="n_protest", facet_row="country", color="is_peak",
                     title=f"Protestbezogene Posts pro Tag ({tag}) mit Aktivitätsspitzen",
                     labels={"n_protest": "Posts", "date_utc": "Tag (UTC)", "is_peak": "Spitze"})
        save_fig(fig, out_dir / f"daily_protest_{tag}.html")
    save_table(actor_differences(df), out_dir / "actor_differences_kruskal.csv", latex=True)
    coverage = df.groupby("actor_id")["date_utc"].agg(["min", "max", "size"]).reset_index()
    save_table(coverage, out_dir / "temporal_coverage.csv")
    print(f"[engagement] n={len(df)}, Spitzen streng={len(info['strict']['peaks'])}, Ereignisse={info['strict']['event_study']}")
    return write_run_manifest(out_dir / "run_manifest.json", stage="engagement_events", seed=seed,
                              input_files=[p for p in [artifacts / "sentiment" / "sentiment_by_post.csv", events_path] if p.exists()],
                              extra={"results": info, "note": "Assoziationen, keine Kausalaussagen."})


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--artifacts-dir", type=Path, default=Path("artifacts"))
    p.add_argument("--out-dir", type=Path, default=None)
    p.add_argument("--events", type=Path, default=Path("lexicons/protest_events.csv"),
                   help=f"CSV with columns {', '.join(EVENT_COLUMNS)}")
    p.add_argument("--seed", type=int, default=DEFAULT_SEED)
    a = p.parse_args()
    run(artifacts=a.artifacts_dir, out_dir=a.out_dir or a.artifacts_dir / "engagement", events_path=a.events, seed=a.seed)


if __name__ == "__main__":
    main()
