"""Phase 3: pooled ML models on the phase 2 folds and rows.

    .venv/Scripts/python scripts/run_ml.py

Needs data/processed/forecasts_phase2.parquet (from run_baselines.py): the ML
models are scored on exactly those test rows, next to the baselines. Writes
results/phase3/ml.md, results/phase3/*.csv, results/phase3/config.json and
data/processed/forecasts_phase3.parquet.
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src import data, evaluate, features, reporting  # noqa: E402
from src.models import ml  # noqa: E402

PANEL = ROOT / "data" / "processed" / "panel.parquet"
PHASE2 = ROOT / "data" / "processed" / "forecasts_phase2.parquet"
FORECASTS = ROOT / "data" / "processed" / "forecasts_phase3.parquet"
OUT = ROOT / "results" / "phase3"
FIRST_TEST, TICK_MAX = evaluate.FIRST_TEST, evaluate.TICK_MAX
REFERENCE, SECOND_REF = evaluate.REFERENCE, evaluate.SECOND_REF
BASELINES = ["EWMA", REFERENCE, "HAR (pooled)", SECOND_REF, "GARCH(1,1)"]
ML_MODELS = [s.name for s in ml.SPECS]


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    panel = pd.read_parquet(PANEL)
    sessions = pd.DatetimeIndex(panel.drop_duplicates("sess").sort_values("sess")["date"])
    panel = features.add_ml_features(features.add_features(panel), sessions)
    folds = evaluate.make_folds(sessions, FIRST_TEST)
    need = ["target", "var_floor"] + ml.SOURCE_COLS
    usable_origin = panel[need].notna().all(axis=1) & (panel["tick_rel"] <= TICK_MAX)

    base = pd.read_parquet(PHASE2)
    tests, fold_info = [], []
    for fold in folds:
        names = data.eligible(panel, sessions[0], sessions[fold.train_last])
        in_names = panel["ticker"].isin(names) & usable_origin
        train = panel[in_names & fold.train_mask(panel["sess"])]
        test = panel[in_names & fold.test_mask(panel["sess"])].copy()
        chosen = {}
        for spec in ml.SPECS:
            f, info = ml.fit_and_forecast(spec, train, test)
            test[spec.name] = np.maximum(f, test["var_floor"])
            chosen[spec.name] = info
        test["fold"] = fold.number
        tests.append(test[["ticker", "date", "fold"] + ML_MODELS])
        fold_info.append({
            "fold": fold.number, "train_end": f"{sessions[fold.train_last]:%Y-%m-%d}",
            "test": f"{sessions[fold.test_first]:%Y-%m-%d} to {sessions[fold.test_last]:%Y-%m-%d}",
            "names": len(names), "train_rows": len(train), "chosen": chosen,
        })
        print(f"fold {fold.number}: {len(train):,} train rows, {len(test):,} test rows, "
              f"{time.time() - t0:.0f}s", flush=True)

    mlf = pd.concat(tests, ignore_index=True)
    res = base.merge(mlf, on=["ticker", "date", "fold"], how="left")
    models = BASELINES + ML_MODELS
    complete = res[models].notna().all(axis=1)
    dropped = int((~complete).sum())
    missing = res.loc[~complete, models].isna().sum().to_dict()
    res = res[complete].reset_index(drop=True)
    res.to_parquet(FORECASTS, index=False)

    lines, tab, rel_fold = reporting.comparison(res, models, REFERENCE, SECOND_REF, fold_info,
                                                dropped, missing, "Phase 3 ML models")
    tab.to_csv(OUT / "ml_table.csv")
    rel_fold.to_csv(OUT / "qlike_vs_har_by_fold.csv")
    w = lines.append
    w("## Chosen settings by fold\n")
    w("Chosen on the validation block (last 20% of each training window, after a 5-session gap). "
      "Smear is the smearing factor of the log models.\n")
    w("| Fold | " + " | ".join(ML_MODELS) + " |")
    w("| --- |" + " --- |" * len(ML_MODELS))
    for f in fold_info:
        cells = []
        for m in ML_MODELS:
            c = f["chosen"][m]
            p = ", ".join(f"{k}={v}" for k, v in c["params"].items())
            cells.append(p + (f"; smear {c['smear']}" if c["smear"] != 1.0 else ""))
        w(f"| {f['fold']} | " + " | ".join(cells) + " |")
    (OUT / "ml.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    (OUT / "config.json").write_text(json.dumps({
        "first_test": FIRST_TEST, "tick_max": TICK_MAX, "reference": REFERENCE,
        "second_reference": SECOND_REF, "features": ml.NUMERIC + ["dow"],
        "validation_share": ml.VAL_SHARE, "folds": fold_info, "dropped_incomplete_rows": dropped,
        "runtime_s": round(time.time() - t0),
    }, indent=2, default=str), encoding="utf-8")
    print(f"Done in {time.time() - t0:.0f}s; wrote {OUT / 'ml.md'}")


if __name__ == "__main__":
    main()
