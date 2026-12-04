"""Phase 2: baselines on the walk-forward folds.

    .venv/Scripts/python scripts/run_baselines.py [--workers N] [--max-stocks N]

Reads data/processed/panel.parquet (from build_panel.py). Writes
results/phase2/baselines.md, results/phase2/*.csv, results/phase2/config.json
and data/processed/forecasts_phase2.parquet.

Every model is scored on the same rows: test origins of names eligible in the
fold's training window, with a target, the HAR features, and a tick no more
than 1% of the price. All forecasts are floored at the one-tick variance of
the origin day, the same floor as the target.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src import data, evaluate, features, reporting  # noqa: E402
from src.models import baselines, garch, har  # noqa: E402

PANEL = ROOT / "data" / "processed" / "panel.parquet"
FORECASTS = ROOT / "data" / "processed" / "forecasts_phase2.parquet"
OUT = ROOT / "results" / "phase2"
FIRST_TEST = "2023-01-01"
TICK_MAX = 0.01
REFERENCE = "HAR (per stock)"
SECOND_REF = "HAR + bad news (pooled)"
MODELS = ["Naive (last week)", "EWMA", REFERENCE, "HAR (pooled)", SECOND_REF,
          "GARCH(1,1)", "GJR-GARCH"]


def garch_job(args):
    ticker, dates, rets, n_train, n_keep, gjr = args
    d, v, status = garch.fit_forecast(dates[:n_keep], rets[:n_keep], n_train, gjr)
    return ticker, gjr, d, v, status


def run_garch(panel, fold, names, sessions, workers):
    """GARCH and GJR forecasts for the fold's test origins, one fit per stock."""
    test_last_date = sessions[fold.test_last]
    jobs = []
    sub = panel[panel["ticker"].isin(names) & panel["r_cc"].notna()
                & (panel["date"] <= test_last_date)]
    for tk, g in sub.groupby("ticker"):
        n_train = int((g["sess"] <= fold.train_last).sum())
        if (g["sess"] >= fold.test_first).sum() == 0:
            continue
        for gjr in (False, True):
            jobs.append((tk, g["date"].to_numpy(), g["r_cc"].to_numpy(), n_train, len(g), gjr))
    rows, status = [], {}
    with ProcessPoolExecutor(max_workers=workers) as ex:
        for tk, gjr, d, v, st in ex.map(garch_job, jobs, chunksize=4):
            name = "GJR-GARCH" if gjr else "GARCH(1,1)"
            status[(tk, name)] = st
            rows.append(pd.DataFrame({"ticker": tk, "date": d, "model": name, "f": v}))
    f = pd.concat(rows).pivot_table(index=["ticker", "date"], columns="model", values="f")
    return f, pd.Series(status).value_counts().to_dict()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--max-stocks", type=int, default=0, help="debug: cap names per fold")
    args = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    t0 = time.time()

    panel = pd.read_parquet(PANEL)
    panel = baselines.add_ewma(features.add_features(panel))
    sessions = pd.DatetimeIndex(panel.drop_duplicates("sess").sort_values("sess")["date"])
    folds = evaluate.make_folds(sessions, FIRST_TEST)
    need = ["target", "var_floor"] + features.HAR_COLS + features.NEG_COLS
    usable_origin = panel[need].notna().all(axis=1) & (panel["tick_rel"] <= TICK_MAX)

    tests, fold_info = [], []
    for fold in folds:
        names = data.eligible(panel, sessions[0], sessions[fold.train_last])
        if args.max_stocks:
            names = names[:args.max_stocks]
        in_names = panel["ticker"].isin(names) & usable_origin
        train = panel[in_names & fold.train_mask(panel["sess"])]
        test = panel[in_names & fold.test_mask(panel["sess"])].copy()

        test["Naive (last week)"] = baselines.naive(test)
        test["EWMA"], lam = baselines.ewma(train, test)
        test[REFERENCE], fell_back = har.per_stock(train, test)
        test["HAR (pooled)"] = har.pooled(train, test)
        test[SECOND_REF] = har.pooled(train, test, bad_news=True)

        g, g_status = run_garch(panel, fold, names, sessions, args.workers)
        test = test.join(g, on=["ticker", "date"])
        # Level correction: GARCH forecasts close-to-close variance.
        usable_train = panel[panel["ticker"].isin(names) & fold.train_mask(panel["sess"])
                             & panel["var_gk"].notna()]
        scale = garch.level_scale(usable_train)
        for m in ("GARCH(1,1)", "GJR-GARCH"):
            test[m] = garch.apply_scale(test, test[m], scale)

        for m in MODELS:
            test[m] = np.maximum(test[m], test["var_floor"])
        test["fold"] = fold.number
        tests.append(test)
        fold_info.append({
            "fold": fold.number, "train_end": f"{sessions[fold.train_last]:%Y-%m-%d}",
            "test": f"{sessions[fold.test_first]:%Y-%m-%d} to {sessions[fold.test_last]:%Y-%m-%d}",
            "names": len(names), "train_rows": len(train), "test_rows": len(test),
            "ewma_lambda": lam, "har_fallback_stocks": fell_back,
            "garch_status": g_status,
            "garch_scale": {str(k): round(float(v), 3) for k, v in scale.items()},
        })
        print(f"fold {fold.number}: {len(names)} names, {len(test):,} test rows, "
              f"{time.time() - t0:.0f}s", flush=True)

    res = pd.concat(tests, ignore_index=True)
    complete = res[MODELS].notna().all(axis=1)
    dropped = int((~complete).sum())
    missing_by_model = res.loc[~complete, MODELS].isna().sum().to_dict()
    res = res[complete]
    keep = ["ticker", "date", "fold", "target", "win_locked", "var_floor"] + MODELS
    res[keep].to_parquet(FORECASTS, index=False)

    report(res, fold_info, dropped, missing_by_model)
    (OUT / "config.json").write_text(json.dumps({
        "first_test": FIRST_TEST, "tick_max": TICK_MAX, "reference": REFERENCE,
        "second_reference": SECOND_REF, "eligibility": "data.eligible defaults",
        "folds": fold_info, "dropped_incomplete_rows": dropped,
        "missing_by_model": missing_by_model, "runtime_s": round(time.time() - t0),
    }, indent=2, default=str), encoding="utf-8")
    print(f"Done in {time.time() - t0:.0f}s; wrote {OUT / 'baselines.md'}")


def report(res, fold_info, dropped, missing_by_model) -> None:
    lines, tab, rel_fold = reporting.comparison(res, MODELS, REFERENCE, SECOND_REF, fold_info,
                                                dropped, missing_by_model, "Phase 2 baselines")
    tab.to_csv(OUT / "baselines_table.csv")
    rel_fold.to_csv(OUT / "qlike_vs_har_by_fold.csv")
    w = lines.append
    w("## Fold settings\n")
    w("| Fold | Train end | EWMA decay | HAR stocks on pooled fallback | GARCH fits (t / normal / failed) |")
    w("| --- | --- | ---: | ---: | --- |")
    for f in fold_info:
        s = f["garch_status"]
        w(f"| {f['fold']} | {f['train_end']} | {f['ewma_lambda']:.2f} | {f['har_fallback_stocks']} | "
          f"{s.get('t', 0)} / {s.get('normal', 0)} / {s.get('failed', 0)} |")
    (OUT / "baselines.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
