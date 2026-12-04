"""Phase 4: where do the gains come from?

    .venv/Scripts/python scripts/run_breakdowns.py

Needs data/processed/forecasts_phase3.parquet (from run_ml.py). Breaks the
QLIKE comparison down by market regime, liquidity, price and limit-locked
windows. Group labels use only information known at the forecast origin,
except the limit-lock split, which describes the target window and is
reported as a description, not as something a forecaster could select on.
Writes results/phase4/breakdowns.md, results/phase4/*.csv and a chart.
"""

from __future__ import annotations

import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src import evaluate, features, target  # noqa: E402

PANEL = ROOT / "data" / "processed" / "panel.parquet"
FORECASTS = ROOT / "data" / "processed" / "forecasts_phase3.parquet"
OUT = ROOT / "results" / "phase4"
REF, REF2 = evaluate.REFERENCE, evaluate.SECOND_REF
BEST = "GBM (gamma)"
SHOW = ["EWMA", REF2, "HAR + bad news (gamma fit)", "Gamma GLM", "GBM (log)", BEST]
BLUE, ORANGE, INK, INK2, GRID = "#257de0", "#f47230", "#191919", "#666666", "#e5e5e5"


def window_flags(panel: pd.DataFrame) -> pd.DataFrame:
    """Up and down limit locks inside t+1..t+5, per origin."""
    n = int(panel["sess"].max()) + 1
    idx = pd.RangeIndex(n, name="sess")
    out = []
    for col in ("locked_up", "locked_down"):
        w = panel.pivot(index="sess", columns="ticker", values=col).reindex(idx).astype(float).fillna(0)
        f = target.forward_mean(w) > 0
        out.append(f.stack(future_stack=True).rename(f"win_{col}"))
    return pd.concat(out, axis=1)


def add_groups(res: pd.DataFrame, panel: pd.DataFrame, sessions: pd.DatetimeIndex) -> pd.DataFrame:
    folds = {f.number: f for f in evaluate.make_folds(sessions, evaluate.FIRST_TEST)}
    cols = ["ticker", "date", "sess", "traded_close", "turnover", "mkt_w"]
    res = res.merge(panel[cols], on=["ticker", "date"], how="left")
    res = res.join(window_flags(panel), on=["sess", "ticker"])
    res["regime"] = ""
    res["liquidity"] = ""
    day_mkt = panel.drop_duplicates("sess").set_index("sess")["mkt_w"]
    for k, fold in folds.items():
        m = res["fold"] == k
        # Regime: market variance at t against terciles of the training window's days.
        cut = day_mkt[day_mkt.index <= fold.train_last].quantile([1 / 3, 2 / 3]).to_numpy()
        res.loc[m, "regime"] = np.select(
            [res.loc[m, "mkt_w"] <= cut[0], res.loc[m, "mkt_w"] <= cut[1]],
            ["1 calm", "2 normal"], "3 turbulent")
        # Liquidity: each name's median training-window turnover, terciles across the fold's names.
        tr = panel[(panel["sess"] <= fold.train_last) & panel["ticker"].isin(res.loc[m, "ticker"].unique())]
        med = tr.groupby("ticker")["turnover"].median()
        q = med.quantile([1 / 3, 2 / 3]).to_numpy()
        lab = pd.Series(np.select([med <= q[0], med <= q[1]], ["1 low", "2 mid"], "3 high"), index=med.index)
        res.loc[m, "liquidity"] = res.loc[m, "ticker"].map(lab)
    res["price"] = pd.cut(res["traded_close"], [0, 500, 2000, np.inf],
                          labels=["1 under Rp500", "2 Rp500-2,000", "3 over Rp2,000"]).astype(str)
    res["limit_window"] = np.select(
        [res["win_locked_down"], res["win_locked_up"]], ["3 limit-down day", "2 limit-up day only"],
        "1 no locked day")
    return res


def group_table(res: pd.DataFrame, by: str, models: list[str]) -> pd.DataFrame:
    rows = []
    total_gain = (evaluate.qlike(res["target"], res[REF]) - evaluate.qlike(res["target"], res[BEST])).sum()
    for g, d in res.groupby(by):
        q = {m: evaluate.qlike(d["target"], d[m]) for m in models + [REF]}
        row = {"group": g, "rows": len(d), "days": d["date"].nunique(),
               "HAR QLIKE": q[REF].mean()}
        for m in models:
            row[m] = q[m].mean() / q[REF].mean() - 1
        diff = pd.Series(q[BEST] - q[REF], index=d.index).groupby(d["date"]).mean()
        dm = evaluate.diebold_mariano(diff)
        row["DM stat"], row["DM p"] = dm["dm_stat"], dm["p_value"]
        diff2 = pd.Series(q[BEST] - evaluate.qlike(d["target"], d[REF2]), index=d.index).groupby(d["date"]).mean()
        dm2 = evaluate.diebold_mariano(diff2)
        row["DM stat vs 2nd"], row["DM p vs 2nd"] = dm2["dm_stat"], dm2["p_value"]
        row["share of gain"] = (q[REF] - q[BEST]).sum() / total_gain
        rows.append(row)
    return pd.DataFrame(rows).set_index("group")


def fmt_p(v):
    return "<0.001" if v < 0.001 else f"{v:.3f}"


def write_table(w, title: str, note: str, t: pd.DataFrame, models: list[str]) -> None:
    w(f"## {title}\n")
    w(note + "\n")
    w("| Group | Rows | Days | HAR QLIKE | " + " | ".join(models)
      + f" | DM {BEST} vs HAR (p) | DM vs {REF2} (p) | Share of the gain |")
    w("| --- | ---: | ---: | ---: |" + " ---: |" * len(models) + " ---: | ---: | ---: |")
    for g, r in t.iterrows():
        w(f"| {g[2:]} | {int(r['rows']):,} | {int(r['days'])} | {r['HAR QLIKE']:.3f} | "
          + " | ".join(f"{r[m]:+.1%}" for m in models)
          + f" | {r['DM stat']:.2f} ({fmt_p(r['DM p'])}) | {r['DM stat vs 2nd']:.2f} ({fmt_p(r['DM p vs 2nd'])})"
          f" | {r['share of gain']:.0%} |")
    w("")


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    panel = pd.read_parquet(PANEL)
    panel = features.add_features(panel)
    sessions = pd.DatetimeIndex(panel.drop_duplicates("sess").sort_values("sess")["date"])
    res = add_groups(pd.read_parquet(FORECASTS), panel, sessions)

    lines: list[str] = []
    w = lines.append
    w("# Phase 4 breakdowns\n")
    w(f"Same {len(res):,} test rows as phases 2 and 3. Each cell is QLIKE against {REF} within "
      f"the group (negative = better). DM tests compare {BEST} with {REF} and with {REF2} on the "
      "daily mean loss difference within the group, Newey-West errors. \"Share of the gain\" is the "
      f"group's part of the total QLIKE reduction of {BEST} over {REF}; shares can exceed 100% "
      "when another group loses.\n")

    specs = [
        ("regime", "By market regime", "Market variance at the origin (5-day mean across stocks), "
         "cut at the terciles of the fold's training-window days. Known at the forecast origin."),
        ("liquidity", "By liquidity", "Each name's median daily turnover in the fold's training "
         "window, cut at the terciles across that fold's names. Known at the forecast origin."),
        ("price", "By price", "Close at the origin. Known at the forecast origin."),
        ("limit_window", "By limit-locked days in the target window", "Describes the outcome, so "
         "no forecaster can select on it: it shows where the gain is earned, not a rule to use. "
         "A window with both an up and a down lock counts as limit-down."),
    ]
    tables = {}
    for col, title, note in specs:
        t = group_table(res, col, SHOW)
        t.to_csv(OUT / f"by_{col}.csv")
        tables[col] = t
        write_table(w, title, note, t, SHOW)

    # Without any limit-locked window: the full significance picture.
    clean = res[res["limit_window"] == "1 no locked day"]
    models = [REF2, "HAR + bad news (gamma fit)", "Gamma GLM", "GBM (log)", BEST]
    daily = {m: evaluate.qlike(clean["target"], clean[m]) for m in models + [REF]}
    daily = pd.DataFrame(daily, index=clean.index).groupby(clean["date"]).mean()
    rows = []
    for m in models:
        d1 = evaluate.diebold_mariano(daily[m] - daily[REF])
        rows.append((m, daily[m].mean() / daily[REF].mean() - 1, d1["dm_stat"], d1["p_value"]))
    p = evaluate.holm(pd.Series({r[0]: r[3] for r in rows}))
    w("## Windows without a limit-locked day: significance\n")
    w(f"{len(clean):,} rows. Daily-mean QLIKE against {REF}, DM with Newey-West errors, Holm across "
      "these five tests.\n")
    w("| Model | Daily-mean QLIKE vs HAR | DM stat | DM p (Holm) |")
    w("| --- | ---: | ---: | ---: |")
    for m, rel, st, _ in rows:
        w(f"| {m} | {rel:+.1%} | {st:.2f} | {fmt_p(p[m])} |")
    w("")

    # Forecast level inside locked windows: who is too low?
    w("## Forecast level by limit window\n")
    w("Mean forecast over mean target. Below 1 means the model forecast too little variance.\n")
    w("| Group | " + " | ".join([REF] + SHOW) + " |")
    w("| --- |" + " ---: |" * (len(SHOW) + 1))
    for g, d in res.groupby("limit_window"):
        w(f"| {g[2:]} | " + " | ".join(f"{d[m].mean() / d['target'].mean():.2f}" for m in [REF] + SHOW) + " |")
    w("")
    (OUT / "breakdowns.md").write_text("\n".join(lines) + "\n", encoding="utf-8")

    # Chart: gain of the best model and of pooled HAR + bad news, by group.
    groups = []
    for col, title, _ in specs[:3]:
        for g, r in tables[col].iterrows():
            groups.append((f"{title[3:].split(' ')[0].capitalize()}: {g[2:]}", r[REF2], r[BEST]))
    fig, ax = plt.subplots(figsize=(8, 4.6), dpi=150)
    y = np.arange(len(groups))[::-1]
    b1 = ax.barh(y + 0.2, [g[1] * 100 for g in groups], height=0.38, color=ORANGE)
    b2 = ax.barh(y - 0.2, [g[2] * 100 for g in groups], height=0.38, color=BLUE)
    ax.set_yticks(y, [g[0] for g in groups])
    ax.axvline(0, color=INK2, linewidth=1)
    ax.legend([b2, b1], [f"{BEST}", REF2], frameon=False, fontsize=8, labelcolor=INK2, loc="lower left")
    ax.set_title(f"QLIKE against {REF}, by group (%, negative is better)", loc="left", color=INK,
                 fontsize=11, pad=10)
    for s in ("top", "right", "left"):
        ax.spines[s].set_visible(False)
    ax.spines["bottom"].set_color(GRID)
    ax.tick_params(colors=INK2, labelsize=8, length=0)
    ax.grid(axis="x", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    fig.tight_layout()
    fig.savefig(OUT / "gain_by_group.png")
    plt.close(fig)
    print(f"Wrote {OUT / 'breakdowns.md'}")


if __name__ == "__main__":
    main()
