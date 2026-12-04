"""Download the price snapshot from Yahoo Finance in one run.

    python scripts/fetch_snapshot.py [--out data/raw/snapshot.db]
        [--start 2021-01-01] [--end 2026-12-03]

Fetches every ticker in config/tickers.txt with ``auto_adjust=False`` plus
dividends and splits, and writes a SQLite file with two tables:

  raw_bars  ticker, date, open, high, low, close, adj_close, volume,
            dividends, splits (prices split-adjusted, not dividend-adjusted)
  meta      when and how the snapshot was taken

The defaults reproduce the window of the snapshot behind the reported
results (2021-01-01 to 2026-12-02, end exclusive). Yahoo revises history, so
a fresh download can differ slightly from that snapshot; compare the
fingerprint this script prints with the one in README.md.
"""

from __future__ import annotations

import argparse
import sqlite3
import sys
import time
from datetime import datetime
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src import data  # noqa: E402

TICKERS = ROOT / "config" / "tickers.txt"
DEFAULT_OUT = ROOT / "data" / "raw" / "snapshot.db"


def download(yf, tickers: list[str], start: str, end: str) -> dict[str, pd.DataFrame]:
    raw = yf.download(tickers, start=start, end=end, group_by="ticker", auto_adjust=False,
                      actions=True, progress=False, threads=True)
    out = {}
    for t in tickers:
        try:
            df = raw[t] if isinstance(raw.columns, pd.MultiIndex) else raw
        except KeyError:
            continue
        df = df.dropna(subset=["Close"])
        if len(df):
            df.index = pd.DatetimeIndex(df.index).tz_localize(None)
            out[t] = df
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(DEFAULT_OUT))
    ap.add_argument("--start", default="2021-01-01")
    ap.add_argument("--end", default="2026-12-03", help="exclusive, ISO date")
    ap.add_argument("--chunk", type=int, default=100)
    ap.add_argument("--limit", type=int, default=0, help="debug: only the first N tickers")
    args = ap.parse_args()

    import yfinance as yf

    tickers = [t.strip() for t in TICKERS.read_text().splitlines() if t.strip()]
    if args.limit:
        tickers = tickers[:args.limit]
    out = Path(args.out)
    if out.exists():
        raise SystemExit(f"{out} exists; delete it first so two downloads are never mixed")
    out.parent.mkdir(parents=True, exist_ok=True)
    # Download into a side file and rename only when every ticker came back, so an
    # interrupted or partial download never sits where the pipeline looks for data.
    part = out.with_name(out.name + ".part")
    part.unlink(missing_ok=True)
    print(f"{len(tickers)} tickers; fetching {args.start} to {args.end} (end exclusive)")

    con = sqlite3.connect(part)
    con.executescript("""
        CREATE TABLE raw_bars (ticker TEXT, date TEXT, open REAL, high REAL, low REAL,
            close REAL, adj_close REAL, volume REAL, dividends REAL, splits REAL,
            PRIMARY KEY (ticker, date));
        CREATE TABLE meta (key TEXT PRIMARY KEY, value TEXT);
    """)
    started = datetime.now().isoformat(timespec="seconds")
    got, missing = 0, []
    for i in range(0, len(tickers), args.chunk):
        chunk = tickers[i:i + args.chunk]
        bars = download(yf, chunk, args.start, args.end)
        for t in chunk:
            if t not in bars:
                missing.append(t)
                continue
            rows = [(t, d.strftime("%Y-%m-%d"), float(x.Open), float(x.High), float(x.Low),
                     float(x.Close), float(x["Adj Close"]), float(x.Volume),
                     float(x.get("Dividends", 0.0) or 0.0),
                     float(x.get("Stock Splits", 0.0) or 0.0))
                    for d, x in bars[t].iterrows()]
            con.executemany("INSERT INTO raw_bars VALUES (?,?,?,?,?,?,?,?,?,?)", rows)
            got += 1
        con.commit()
        print(f"  {min(i + args.chunk, len(tickers))}/{len(tickers)}  fetched {got}", flush=True)
        time.sleep(2)

    meta = {"started": started, "finished": datetime.now().isoformat(timespec="seconds"),
            "start": args.start, "end_exclusive": args.end, "yfinance": yf.__version__,
            "n_tickers": str(len(tickers)), "n_raw": str(got), "missing": ",".join(missing)}
    con.executemany("INSERT INTO meta VALUES (?,?)", list(meta.items()))
    con.commit()
    con.close()
    print(f"done: {got} fetched, {len(missing)} missing: {missing}")
    if missing:
        print(f"Incomplete download kept as {part}; {out} was not written. Run again.")
        return 1
    part.replace(out)
    print("fingerprint:", data.snapshot_fingerprint(data.load_snapshot(out)))
    return 0


if __name__ == "__main__":
    sys.exit(main())
