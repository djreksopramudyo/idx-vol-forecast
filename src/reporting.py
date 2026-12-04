"""The comparison table every phase reports, built the same way each time."""

from __future__ import annotations

import numpy as np
import pandas as pd

from . import evaluate


def _fmt_p(v) -> str:
    return "—" if pd.isna(v) else ("<0.001" if v < 0.001 else f"{v:.3f}")


def comparison(res: pd.DataFrame, models: list[str], reference: str, second_ref: str,
               fold_info: list[dict], dropped: int, missing_by_model: dict,
               title: str) -> tuple[list[str], pd.DataFrame, pd.DataFrame]:
    """Markdown lines, the main table and QLIKE-vs-reference by fold.

    ``res`` holds one row per scored stock-day with ``target``, ``date``,
    ``fold``, ``ticker``, ``win_locked`` and one forecast column per model.
    """
    row_loss = {k: pd.DataFrame({m: f(res["target"], res[m]) for m in models}, index=res.index)
                for k, f in evaluate.LOSSES.items()}
    daily = {k: v.groupby(res["date"]).mean() for k, v in row_loss.items()}

    tab = pd.DataFrame(index=models)
    tab["QLIKE"] = row_loss["qlike"].mean()
    tab["QLIKE vs HAR"] = tab["QLIKE"] / tab.loc[reference, "QLIKE"] - 1
    tab["MSE (x1e8)"] = row_loss["mse"].mean() * 1e8
    tab["MSE vs HAR"] = tab["MSE (x1e8)"] / tab.loc[reference, "MSE (x1e8)"] - 1
    tab["log MSE"] = row_loss["mse_log"].mean()
    tab["Level"] = res[models].mean() / res["target"].mean()
    dm = {m: evaluate.diebold_mariano(daily["qlike"][m] - daily["qlike"][reference])
          for m in models if m != reference}
    tab["DM stat"] = pd.Series({m: d["dm_stat"] for m, d in dm.items()})
    tab["DM p"] = pd.Series({m: d["p_value"] for m, d in dm.items()})
    tab["DM p (Holm)"] = evaluate.holm(tab["DM p"])
    dm2 = {m: evaluate.diebold_mariano(daily["qlike"][m] - daily["qlike"][second_ref])
           for m in models if m != second_ref}
    tab["DM stat vs 2nd"] = pd.Series({m: d["dm_stat"] for m, d in dm2.items()})
    tab["DM p vs 2nd"] = pd.Series({m: d["p_value"] for m, d in dm2.items()})
    tab["DM p vs 2nd (Holm)"] = evaluate.holm(tab["DM p vs 2nd"])
    tab = tab.join(evaluate.model_confidence_set(daily["qlike"]))

    by_fold = row_loss["qlike"].groupby(res["fold"]).mean()
    rel_fold = by_fold.div(by_fold[reference], axis=0) - 1
    no_lock = ~res["win_locked"].astype(bool)
    q_nl = row_loss["qlike"][no_lock].mean()

    lines: list[str] = []
    w = lines.append
    w(f"# {title}\n")
    missing = ", ".join(f"{k}: {v:,}" for k, v in missing_by_model.items() if v) or "none"
    w(f"{len(res):,} test rows (stock-days), {res['ticker'].nunique()} names, "
      f"{res['date'].nunique()} test days, {res['fold'].nunique()} folds. Every model is scored "
      f"on the same rows; {dropped:,} rows were dropped because a model had no forecast ({missing}).\n")
    n_tests = len(models) - 1
    w(f"Reference: {reference}. Diebold-Mariano runs on the daily cross-sectional mean of the "
      f"QLIKE difference, with Newey-West errors and {next(iter(dm.values()))['nw_lags']} lags; "
      f"negative statistics favour the model. Holm corrects each family of {n_tests} tests. "
      f"The second comparison is against {second_ref}. The Model Confidence Set (10%, block "
      "bootstrap of length 10, 2,000 draws) uses the same daily QLIKE. Level is the mean "
      "forecast over the mean target.\n")
    w("| Model | QLIKE | vs HAR | MSE ×1e8 | vs HAR | log MSE | Level | DM stat | DM p (Holm) | "
      "DM stat vs 2nd | DM p vs 2nd (Holm) | MCS p | In MCS |")
    w("| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :---: |")
    for m, r in tab.iterrows():
        st = "—" if pd.isna(r["DM stat"]) else f"{r['DM stat']:.2f}"
        st2 = "—" if pd.isna(r["DM stat vs 2nd"]) else f"{r['DM stat vs 2nd']:.2f}"
        w(f"| {m} | {r['QLIKE']:.4f} | {r['QLIKE vs HAR']:+.1%} | {r['MSE (x1e8)']:.3f} | "
          f"{r['MSE vs HAR']:+.1%} | {r['log MSE']:.3f} | {r['Level']:.2f} | {st} | "
          f"{_fmt_p(r['DM p (Holm)'])} | {st2} | {_fmt_p(r['DM p vs 2nd (Holm)'])} | "
          f"{_fmt_p(r['mcs_p'])} | {'yes' if r['in_mcs'] else 'no'} |")

    others = [m for m in models if m != reference]
    w("\n## QLIKE against the reference, by fold\n")
    w("| Fold | Test period | Names | Rows | " + " | ".join(others) + " |")
    w("| --- | --- | ---: | ---: |" + " ---: |" * len(others))
    info = {f["fold"]: f for f in fold_info}
    for k, r in rel_fold.iterrows():
        f = info[k]
        w(f"| {k} | {f['test']} | {f['names']} | {int((res['fold'] == k).sum()):,} | "
          + " | ".join(f"{r[m]:+.1%}" for m in others) + " |")
    wins = (rel_fold[others] < 0).sum()
    w("\nFolds where the model beats the reference: "
      + ", ".join(f"{m} {wins[m]} of {len(rel_fold)}" for m in others) + ".\n")

    w("## Without windows that contain a limit-locked day\n")
    w(f"{int(no_lock.sum()):,} rows. QLIKE against the reference: "
      + ", ".join(f"{m} {q_nl[m] / q_nl[reference] - 1:+.1%}" for m in others) + ".\n")

    w("## Diagnostic: is a difference about level or timing?\n")
    w("Each model's forecasts multiplied by the constant (0.50 to 1.50) that minimizes its QLIKE "
      "on the test rows. This uses test data, so it is a diagnostic, not a model. A gap that "
      "survives the best constant is about timing, not level.\n")
    w("| Model | Best constant | QLIKE vs HAR after it |")
    w("| --- | ---: | ---: |")
    ref_q = tab.loc[reference, "QLIKE"]
    for m in models:
        best = min((float(np.mean(evaluate.qlike(res["target"], res[m] * c))), c)
                   for c in np.arange(0.5, 1.501, 0.05))
        w(f"| {m} | {best[1]:.2f} | {best[0] / ref_q - 1:+.1%} |")
    w("")
    return lines, tab, rel_fold
