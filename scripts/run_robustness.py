"""Phase 5: does the result survive a different target, horizon or universe?

    .venv/Scripts/python scripts/run_robustness.py

Reads data/processed/panel.parquet (from build_panel.py). Reruns the main
comparison under six settings, each on its own walk-forward folds:

  main          Garman-Klass + overnight proxy, 5 days, the phase 2 filters
  Yang-Zhang    the 5-day target measured by Yang-Zhang instead
  squared returns   the 5-day target measured by squared close-to-close returns
  strict filters    stale share at most 10%, median turnover at least Rp5 billion,
                    tick at most 0.5% of the price
  1 day, 22 days    the main proxy over other horizons

Features stay the same everywhere, so a model has to forecast a measure it was
not built around. Then permutation importance on the main setting: how much
QLIKE worsens when one feature is shuffled across the test rows.

Writes results/phase5/robustness.md, results/phase5/*.csv and a chart.
"""

from __future__ import annotations

import sys
import time
from dataclasses import dataclass
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src import data, evaluate, features, target  # noqa: E402
from src.models import har, ml  # noqa: E402

PANEL = ROOT / "data" / "processed" / "panel.parquet"
OUT = ROOT / "results" / "phase5"
REF = evaluate.REFERENCE
TARGET_COLS = ["target_raw", "target_cc", "target_yz", "win_locked", "target", "floor_binds"]
ML_SPECS = [s for s in ml.SPECS if s.name in ("HAR + bad news (gamma fit)", "Gamma GLM", "GBM (gamma)")]
MODELS = [REF, evaluate.SECOND_REF] + [s.name for s in ML_SPECS]
BLUE, ORANGE, INK, INK2, GRID = "#257de0", "#f47230", "#191919", "#666666", "#e5e5e5"


@dataclass
class Variant:
    name: str
    horizon: int = 5
    measure: str = "target"           # column whose floored value is the target
    max_stale: float = 0.2
    min_turnover: float = 1e9
    tick_max: float = evaluate.TICK_MAX


VARIANTS = [
    Variant("Main"),
    Variant("Target: Yang-Zhang", measure="target_yz"),
    Variant("Target: squared returns", measure="target_cc"),
    Variant("Strict filters", max_stale=0.1, min_turnover=5e9, tick_max=0.005),
    Variant("Horizon: 1 day", horizon=1),
    Variant("Horizon: 22 days", horizon=22),
]


def panel_for(base: pd.DataFrame, sessions: pd.DatetimeIndex, h: int) -> pd.DataFrame:
    p = target.add_targets(base, h)
    return features.add_ml_features(features.add_features(p), sessions, h)


def run_variant(v: Variant, p: pd.DataFrame, sessions: pd.DatetimeIndex, importance: dict | None = None):
    p = p.copy()
    if v.measure != "target":
        p["target"] = np.maximum(p[v.measure], p["var_floor"]).where(p[v.measure].notna())
    need = ["target", "var_floor"] + ml.SOURCE_COLS
    usable = p[need].notna().all(axis=1) & (p["tick_rel"] <= v.tick_max)
    tests = []
    for fold in evaluate.make_folds(sessions, evaluate.FIRST_TEST, horizon=v.horizon):
        names = data.eligible(p, sessions[0], sessions[fold.train_last],
                              max_stale_share=v.max_stale, min_median_turnover=v.min_turnover)
        rows = p["ticker"].isin(names) & usable
        train = p[rows & fold.train_mask(p["sess"])]
        test = p[rows & fold.test_mask(p["sess"])].copy()
        test[REF], _ = har.per_stock(train, test)
        test[evaluate.SECOND_REF] = har.pooled(train, test, bad_news=True)
        for spec in ML_SPECS:
            test[spec.name], info = ml.fit_and_forecast(spec, train, test, gap=v.horizon + 1)
            if importance is not None:
                add_importance(importance, spec, info["params"], train, test)
        for m in MODELS:
            test[m] = np.maximum(test[m], test["var_floor"])
        test["fold"] = fold.number
        tests.append(test[["ticker", "date", "fold", "target", "win_locked"] + MODELS])
    return pd.concat(tests, ignore_index=True).dropna(subset=MODELS)


def summarize(v: Variant, res: pd.DataFrame) -> list[dict]:
    loss = pd.DataFrame({m: evaluate.qlike(res["target"], res[m]) for m in MODELS}, index=res.index)
    daily = loss.groupby(res["date"]).mean()
    by_fold = loss.groupby(res["fold"]).mean()
    no_lock = loss[~res["win_locked"].astype(bool)].mean()
    others = [m for m in MODELS if m != REF]
    dm = {m: evaluate.diebold_mariano(daily[m] - daily[REF], horizon=v.horizon) for m in others}
    p_holm = evaluate.holm(pd.Series({m: d["p_value"] for m, d in dm.items()}))
    return [{"variant": v.name, "model": m, "rows": len(res), "names": res["ticker"].nunique(),
             "folds": len(by_fold), "har_qlike": loss[REF].mean(),
             "vs_har": loss[m].mean() / loss[REF].mean() - 1,
             "dm_stat": dm[m]["dm_stat"], "p_holm": p_holm[m],
             "folds_ahead": int((by_fold[m] < by_fold[REF]).sum()),
             "no_lock_vs_har": no_lock[m] / no_lock[REF] - 1} for m in others]


def add_importance(acc: dict, spec: ml.Spec, params: dict, train, test, seed: int = 0) -> None:
    """Add one fold's total test QLIKE, plain and with each feature shuffled, to ``acc``.

    The model is refit with the chosen settings; the fit is deterministic, so it is the
    model that made the forecasts.
    """
    rng = np.random.default_rng(seed)
    x_tr, x_te = ml.design(train, spec.linear, spec.cols), ml.design(test, spec.linear, spec.cols)
    model = spec.make(**params).fit(x_tr, train["target"].to_numpy())
    floor, y = test["var_floor"].to_numpy(), test["target"].to_numpy()
    score = lambda x: evaluate.qlike(y, np.maximum(model.predict(x), floor)).sum()  # noqa: E731
    acc[(spec.name, None)] = acc.get((spec.name, None), 0.0) + score(x_te)
    for g in sorted({"dow" if c.startswith("dow") else c for c in x_te.columns}):
        cols = [c for c in x_te.columns if c == g or (g == "dow" and c.startswith("dow"))]
        x = x_te.copy()
        x[cols] = x_te[cols].to_numpy()[rng.permutation(len(x_te))]
        acc[(spec.name, g)] = acc.get((spec.name, g), 0.0) + score(x)


def importance_table(acc: dict) -> pd.DataFrame:
    out = pd.Series({(m, g): v / acc[(m, None)] - 1 for (m, g), v in acc.items() if g}).unstack(0)
    out = out[[s.name for s in ML_SPECS if s.name in out.columns]]
    return out.sort_values(out.columns[-1], ascending=False)


def pct(v):
    return f"{v:+.1%}"


def fmt_p(v):
    return "<0.001" if v < 0.001 else f"{v:.3f}"


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    panel = pd.read_parquet(PANEL)
    sessions = pd.DatetimeIndex(panel.drop_duplicates("sess").sort_values("sess")["date"])
    base = panel.drop(columns=[c for c in TARGET_COLS if c in panel.columns])
    h, p = None, None
    rows, acc = [], {}
    for v in VARIANTS:
        if v.horizon != h:             # one panel in memory at a time; variants are grouped by horizon
            h, p = v.horizon, None
            p = panel_for(base, sessions, h)
        res = run_variant(v, p, sessions, acc if v.name == "Main" else None)
        rows += summarize(v, res)
        print(f"{v.name}: {len(res):,} rows, {time.time() - t0:.0f}s", flush=True)

    tab = pd.DataFrame(rows)
    imp = importance_table(acc)
    tab.to_csv(OUT / "robustness.csv", index=False)
    imp.to_csv(OUT / "permutation_importance.csv")
    write_report(tab, imp)
    chart(imp)
    print(f"Done in {time.time() - t0:.0f}s; wrote {OUT / 'robustness.md'}")


def write_report(tab: pd.DataFrame, imp: pd.DataFrame) -> None:
    others = [m for m in MODELS if m != REF]
    lines = ["# Phase 5 robustness\n",
             f"Each setting reruns the walk-forward comparison on its own folds (6-month test blocks "
             f"from {evaluate.FIRST_TEST}, gap of horizon + 1 sessions, tuning on the last 20% of each "
             f"training window). Cells are QLIKE against {REF} (negative is better), with the "
             "Diebold-Mariano p-value after Holm across the four models in brackets. Newey-West lags "
             "are at least the horizon. The features are the same in every setting. The main row "
             "repeats phase 3 on its own row set; its p-values are smaller than there because "
             "Holm corrects over four tests here and ten in phase 3.\n"]
    w = lines.append
    w("| Setting | Rows | Names | HAR QLIKE | " + " | ".join(others) + " |")
    w("| --- | ---: | ---: | ---: |" + " --- |" * len(others))
    for name, g in tab.groupby("variant", sort=False):
        g = g.set_index("model")
        r = g.iloc[0]
        w(f"| {name} | {r['rows']:,} | {r['names']} | {r['har_qlike']:.3f} | "
          + " | ".join(f"{pct(g.loc[m, 'vs_har'])} ({fmt_p(g.loc[m, 'p_holm'])})" for m in others) + " |")
    w("")
    w("## Folds ahead of HAR\n")
    w("| Setting | " + " | ".join(others) + " |")
    w("| --- |" + " ---: |" * len(others))
    for name, g in tab.groupby("variant", sort=False):
        g = g.set_index("model")
        w(f"| {name} | " + " | ".join(f"{g.loc[m, 'folds_ahead']} / {g.loc[m, 'folds']}" for m in others) + " |")
    w("")
    w("## Windows without a limit-locked day\n")
    w("QLIKE against HAR on the rows whose target window has no limit-locked day.\n")
    w("| Setting | " + " | ".join(others) + " |")
    w("| --- |" + " ---: |" * len(others))
    for name, g in tab.groupby("variant", sort=False):
        g = g.set_index("model")
        w(f"| {name} | " + " | ".join(pct(g.loc[m, "no_lock_vs_har"]) for m in others) + " |")
    w("")
    w("## Permutation importance, main setting\n")
    w("Increase in total test QLIKE when one feature is shuffled across the test rows of each fold, "
      "with the fitted model held fixed. Day-of-week dummies are shuffled together. Larger means the "
      "model leans on the feature more.\n")
    w("| Feature | " + " | ".join(imp.columns) + " |")
    w("| --- |" + " ---: |" * len(imp.columns))
    for f, r in imp.iterrows():
        w(f"| {f} | " + " | ".join("" if pd.isna(x) else pct(x) for x in r) + " |")
    w("")
    w("![Permutation importance](permutation_importance.png)")
    (OUT / "robustness.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def chart(imp: pd.DataFrame) -> None:
    cols = [c for c in ("GBM (gamma)", "Gamma GLM") if c in imp.columns]
    d = imp[cols].fillna(0.0).sort_values(cols[0])
    fig, ax = plt.subplots(figsize=(8, 4.8), dpi=150)
    y = np.arange(len(d))
    bars = []
    for i, (c, color) in enumerate(zip(cols, (BLUE, ORANGE))):
        bars.append(ax.barh(y + (0.2 if i == 0 else -0.2), d[c] * 100, height=0.38, color=color))
    ax.set_yticks(y, d.index)
    ax.axvline(0, color=INK2, linewidth=1)
    ax.legend(bars, cols, frameon=False, fontsize=8, labelcolor=INK2, loc="lower right")
    ax.set_title("QLIKE increase when the feature is shuffled (%)", loc="left", color=INK,
                 fontsize=11, pad=10)
    for s in ("top", "right", "left"):
        ax.spines[s].set_visible(False)
    ax.spines["bottom"].set_color(GRID)
    ax.tick_params(colors=INK2, labelsize=8, length=0)
    ax.grid(axis="x", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    fig.tight_layout()
    fig.savefig(OUT / "permutation_importance.png")
    plt.close(fig)


if __name__ == "__main__":
    main()
