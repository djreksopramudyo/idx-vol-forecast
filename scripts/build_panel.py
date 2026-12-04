"""Phase 1: build the clean panel, the data-quality report and the sanity plots.

    python scripts/build_panel.py [--snapshot PATH]

Writes data/processed/panel.parquet, results/phase1/data_report.md,
results/phase1/*.png and results/phase1/config.json.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src import data, rules, target  # noqa: E402

DEFAULT_SNAPSHOT = ROOT / "data" / "raw" / "snapshot.db"
OUT = ROOT / "results" / "phase1"
PANEL = ROOT / "data" / "processed" / "panel.parquet"

# Reference palette, light mode (first three slots pass all-pairs checks).
BLUE, ORANGE, AQUA = "#257de0", "#f47230", "#00b894"
INK, INK2, GRID = "#191919", "#666666", "#e5e5e5"
PRICE_BUCKETS = [0, 100, 200, 500, 2000, 5000, np.inf]
BUCKET_LABELS = ["≤100", "100–200", "200–500", "500–2k", "2k–5k", ">5k"]


def style(ax, title, ylabel=None):
    ax.set_title(title, loc="left", color=INK, fontsize=11, pad=10)
    if ylabel:
        ax.set_ylabel(ylabel, color=INK2, fontsize=9)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(GRID)
    ax.tick_params(colors=INK2, labelsize=8, length=0)
    ax.grid(axis="y", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)


def pct(x, d=1):
    return f"{100 * x:.{d}f}%"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--snapshot", default=str(DEFAULT_SNAPSHOT))
    args = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    PANEL.parent.mkdir(parents=True, exist_ok=True)

    raw = data.load_snapshot(args.snapshot)
    sessions = data.exchange_sessions(raw)
    dropped_dates = sorted(set(raw["date"]) - set(sessions))
    p = data.prepare(raw, sessions)
    p = target.add_targets(target.add_daily(p))
    p["tier"] = pd.cut(p["ref"], [0, 200, 5000, np.inf], labels=["≤200", "200–5k", ">5k"])
    p["bucket"] = pd.cut(p["traded_close"], PRICE_BUCKETS, labels=BUCKET_LABELS)
    usable = target.usable(p)
    p.drop(columns=["tier", "bucket"]).to_parquet(PANEL, index=False)

    lines: list[str] = []
    w = lines.append
    w("# Phase 1 data-quality report\n")
    fp = data.snapshot_fingerprint(args.snapshot)
    w(f"Snapshot: `{Path(args.snapshot).name}` ({fp['rows']:,} rows, {fp['tickers']} tickers, "
      f"{fp['first']} to {fp['last']}, fingerprint `{fp['sha256_16']}`), fetched by "
      "`scripts/fetch_snapshot.py`. This report is written by `scripts/build_panel.py`.\n")

    # --- Snapshot -------------------------------------------------------
    w("## Snapshot\n")
    w(f"- {len(raw):,} rows, {raw['ticker'].nunique()} names, "
      f"{raw['date'].min():%Y-%m-%d} to {raw['date'].max():%Y-%m-%d}.")
    if dropped_dates:
        w(f"- {len(sessions):,} exchange sessions. {len(dropped_dates)} other dates removed "
          f"({len(raw) - len(p):,} rows): "
          + ", ".join(f"{d:%Y-%m-%d}" for d in dropped_dates[:12])
          + (" …" if len(dropped_dates) > 12 else "") + ".")
    else:
        w(f"- {len(sessions):,} exchange sessions; no rows on other dates (no holiday rows).")
    w(f"- {int((p['dividends'] > 0).sum()):,} dividend ex-dates and "
      f"{int((p['splits'] > 0).sum())} splits.\n")

    # --- Flags ----------------------------------------------------------
    w("## Flags\n")
    w("| Flag | Rows | Share | Effect |")
    w("| --- | ---: | ---: | --- |")
    flags = [
        ("bad_bar", "proxy dropped"),
        ("bad_limit", "proxy dropped"),
        ("under_rp50", "proxy dropped (under Rp50 before 28 Sep 2026: call-auction board or unrecorded split)"),
        ("prev_gap", "proxy dropped (first row or after a suspension)"),
        ("locked_up", "kept, flagged"),
        ("locked_down", "kept, flagged"),
        ("flat", "kept"),
        ("stale", "kept; drives the liquidity rule"),
    ]
    for f, eff in flags:
        w(f"| `{f}` | {int(p[f].sum()):,} | {pct(p[f].mean(), 2)} | {eff} |")
    coarse = p["tick_rel"] > 0.01
    w(f"| tick over 1% of price | {int(coarse.sum()):,} | {pct(coarse.mean(), 2)} | "
      "excluded as a forecast origin |")
    w(f"\n{int(usable.sum()):,} rows ({pct(usable.mean())}) have a usable daily proxy.\n")

    by_year = p.groupby(p["date"].dt.year)["bad_limit"].sum().astype(int)
    w("Bad prints (`bad_limit`) by year: "
      + ", ".join(f"{y}: {n:,}" for y, n in by_year.items()) + ".")
    # Moves against the previous close, not Yahoo's prices: the repository does not
    # redistribute the vendor's quotes.
    bad = p.loc[p["bad_limit"], ["ticker", "date"]].copy()
    for c in ("open", "high", "low", "close"):
        bad[f"{c}_vs_prev_close"] = (p.loc[p["bad_limit"], c] / p.loc[p["bad_limit"], "pc"] - 1).round(4)
    bad.to_csv(OUT / "bad_prints.csv", index=False)
    w("They include the ENRG drops of 2026-08-11 and 2026-09-28 and the VKTR drop of "
      "2026-09-28; every flagged row is listed in `bad_prints.csv`.\n")

    # --- Price-limit regimes -------------------------------------------
    w("## Price-limit regimes, checked against the data\n")
    w("Second-worst daily close-to-close fall among names above Rp200, on days with "
      "no dividend or split, compared with the lower limit in force.\n")
    x = p[(p["ref"] > 200) & (p["dividends"] == 0) & (p["splits"] == 0) & p["pc"].notna()]
    x = x.assign(r=x["close"] / x["pc"] - 1)
    daily = x.groupby("date")["r"].agg(lambda v: v.nsmallest(2).iloc[-1] if len(v) > 1 else np.nan)
    rule_mid = pd.Series(rules.arb(np.full(len(daily), 1000.0), daily.index), index=daily.index)
    w("If the table is right, the second-worst fall reaches the rule on many days and "
      "goes beyond it on almost none. A fall beyond the rule by more than one point "
      "would mean a wrong date or limit.\n")
    w("| Regime from | Rule at Rp1,000 | Days | At the rule (within 1 pt) | Beyond the rule by >1 pt |")
    w("| --- | ---: | ---: | ---: | ---: |")
    starts = [pd.Timestamp(s) for s, _ in rules.ARB_REGIMES] + [pd.Timestamp.max]
    for (s, rule), e in zip(rules.ARB_REGIMES, starts[1:]):
        m = (daily.index >= pd.Timestamp(s)) & (daily.index < e)
        if m.any():
            lab = "symmetric (25%)" if rule == "symmetric" else pct(rule, 0)
            v, r = daily[m], rule_mid[m]
            at = int(((v <= -r + 0.01) & (v >= -r - 0.01)).sum())
            beyond = int((v < -r - 0.01).sum())
            w(f"| {s} | {lab} | {int(m.sum())} | {at} | {beyond} |")
    beyond7 = daily[(rule_mid == 0.07) & (daily < -0.08)]
    w(f"\nIn the 7% regimes, the {len(beyond7)} days beyond the rule all stop at "
      f"{pct(-beyond7.min())} or less: some names have a 10% limit, probably on a board with "
      "its own rule. The bad-print check never uses a lower limit tighter than 10% for "
      "this reason.\n")

    monthly = daily.groupby(daily.index.to_period("M")).min()
    rule_m = rule_mid.groupby(rule_mid.index.to_period("M")).max()
    fig, ax = plt.subplots(figsize=(9, 3.6), dpi=150)
    t = monthly.index.to_timestamp()
    l1, = ax.plot(t, -monthly.to_numpy() * 100, color=BLUE, linewidth=2)
    l2, = ax.step(t, rule_m.to_numpy() * 100, where="post", color=ORANGE, linewidth=2)
    lab_at = pd.Timestamp("2025-09-01")
    ax.annotate("rule", (lab_at, 15), xytext=(0, 8), textcoords="offset points",
                color=INK2, fontsize=8, ha="center")
    ax.annotate("observed", (pd.Timestamp("2024-09-01"), 18), xytext=(0, -14),
                textcoords="offset points", color=INK2, fontsize=8, ha="center")
    ax.legend([l1, l2], ["Largest 2nd-worst fall in the month", "Lower limit in force (Rp1,000)"],
              frameon=False, fontsize=8, loc="upper left", labelcolor=INK2)
    style(ax, "Lower price limit: rule table against observed falls", "fall, % of previous close")
    fig.tight_layout()
    fig.savefig(OUT / "limit_regimes.png")
    plt.close(fig)

    # --- Proxy against close-to-close ----------------------------------
    w("## Proxy against squared close-to-close returns\n")
    w("Ratio of mean proxy to mean squared close-to-close return, usable rows. "
      "\"Liquid\" means not stale and tick no more than 1% of price.\n")
    u = p[usable]
    liquid = ~u["stale"] & (u["tick_rel"] <= 0.01)
    w("| Price bucket | Rows | GK + overnight | Parkinson + overnight | Liquid rows | GK + overnight, liquid |")
    w("| --- | ---: | ---: | ---: | ---: | ---: |")
    ratios = []
    for b in BUCKET_LABELS:
        m = u["bucket"] == b
        ml = m & liquid
        rg = u.loc[m, "var_gk"].mean() / u.loc[m, "var_cc"].mean()
        rp = u.loc[m, "var_park"].mean() / u.loc[m, "var_cc"].mean()
        rl = u.loc[ml, "var_gk"].mean() / u.loc[ml, "var_cc"].mean() if ml.any() else np.nan
        ratios.append((b, rg, rl))
        w(f"| {b} | {int(m.sum()):,} | {rg:.2f} | {rp:.2f} | {int(ml.sum()):,} | {rl:.2f} |")
    ok_t = p["target"].notna()
    corr = np.corrcoef(np.log(p.loc[ok_t, "target"]),
                       np.log(p.loc[ok_t, "target_cc"].clip(lower=1e-12)))[0, 1]
    yz_ok = ok_t & (p["target_yz"] > 0)
    corr_yz = np.corrcoef(np.log(p.loc[yz_ok, "target"]), np.log(p.loc[yz_ok, "target_yz"]))[0, 1]
    w(f"\nCorrelation of log 5-day targets: proxy against close-to-close {corr:.2f}, "
      f"against Yang-Zhang {corr_yz:.2f}.\n")

    fig, ax = plt.subplots(figsize=(7, 3.4), dpi=150)
    xs = np.arange(len(ratios))
    b1 = ax.bar(xs - 0.2, [r[1] for r in ratios], width=0.38, color=BLUE)
    b2 = ax.bar(xs + 0.2, [r[2] for r in ratios], width=0.38, color=AQUA)
    ax.axhline(1.0, color=INK2, linewidth=1, linestyle=(0, (3, 3)))
    ax.set_xticks(xs, BUCKET_LABELS)
    ax.legend([b1, b2], ["All usable rows", "Liquid rows"], frameon=False, fontsize=8,
              labelcolor=INK2, loc="upper right")
    style(ax, "Proxy over squared close-to-close return, by price (Rp)", "ratio of means")
    fig.tight_layout()
    fig.savefig(OUT / "proxy_ratio_by_price.png")
    plt.close(fig)

    # Means, not medians: squared returns are skewed and often zero, so their
    # median understates variance and would make the proxy look far too high.
    sel = usable & (p["ref"] > 200)
    avg = (p[sel].groupby("date")[["var_gk", "var_cc"]].mean()
           .rolling(21, min_periods=10).mean())
    fig, ax = plt.subplots(figsize=(9, 3.4), dpi=150)
    handles = []
    for col, color, lab in (("var_gk", BLUE, "GK + overnight"), ("var_cc", ORANGE, "Close-to-close")):
        v = np.sqrt(252 * avg[col]) * 100
        handles.append(ax.plot(v.index, v, color=color, linewidth=2)[0])
        ax.text(v.index[-1], v.iloc[-1], f"  {lab}", color=INK2, fontsize=8, va="center")
    ax.legend(handles, ["GK + overnight", "Close-to-close"], frameon=False, fontsize=8,
              loc="upper left", labelcolor=INK2)
    style(ax, "Average stock volatility, names above Rp200, 21-day average", "annualized, %")
    fig.tight_layout()
    fig.savefig(OUT / "median_vol_over_time.png")
    plt.close(fig)

    # --- Target -----------------------------------------------------------
    w("## Target\n")
    origin = ok_t & (p["tick_rel"] <= 0.01)
    w(f"- {int(ok_t.sum()):,} rows have a 5-day target ({pct(ok_t.mean())} of session rows); "
      f"{int(origin.sum()):,} also pass the tick rule at the origin.")
    w(f"- The one-tick floor binds on {pct(p.loc[ok_t, 'floor_binds'].mean(), 2)} of targets.")
    w(f"- {pct(p.loc[ok_t, 'win_locked'].mean())} of target windows contain a limit-locked day.")
    lt = np.log(p.loc[ok_t, "target"])
    w(f"- Log target: median {lt.median():.2f} (about {100 * np.sqrt(252 * np.exp(lt.median())):.0f}% "
      f"annualized), 1st–99th percentile {lt.quantile(.01):.2f} to {lt.quantile(.99):.2f}.\n")

    fig, ax = plt.subplots(figsize=(7, 3.2), dpi=150)
    ax.hist(lt, bins=120, color=BLUE, edgecolor="white", linewidth=0.3)
    style(ax, "Log 5-day forward variance (GK + overnight)", "rows")
    fig.tight_layout()
    fig.savefig(OUT / "target_hist.png")
    plt.close(fig)

    # --- Universe ---------------------------------------------------------
    w("## Universe under the default liquidity rule\n")
    w("Stale share at most 20%, median daily turnover at least Rp1 billion, at least 120 days, "
      "each measured in the training window only.\n")
    w("| Training window | Eligible names |")
    w("| --- | ---: |")
    first = p["date"].min()
    for end in ("2022-12-31", "2023-12-31", "2024-12-31", "2025-12-31"):
        n = len(data.eligible(p, first, end))
        w(f"| {first:%Y-%m-%d} to {end} | {n} |")
    w("")
    w("## Plots\n")
    for f in ("limit_regimes.png", "proxy_ratio_by_price.png", "median_vol_over_time.png", "target_hist.png"):
        w(f"![{f}]({f})")
    (OUT / "data_report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")

    cfg = {"snapshot": Path(args.snapshot).name,
           "fingerprint": fp, "sessions": len(sessions),
           "price_tol": data.PRICE_TOL, "envelope_min_down": rules.ENVELOPE_MIN_DOWN,
           "arb_regimes": [[s, r] for s, r in rules.ARB_REGIMES], "horizon": target.HORIZON,
           "panel_rows": len(p)}
    (OUT / "config.json").write_text(json.dumps(cfg, indent=2), encoding="utf-8")
    print(f"Wrote {OUT / 'data_report.md'} and {PANEL}")


if __name__ == "__main__":
    main()
