"""Run the whole study, from the snapshot to the phase 4 breakdowns.

    python scripts/reproduce.py [--fetch] [--snapshot PATH] [--workers N] [--skip-tests]

Steps, each a separate script that can also be run on its own:

  0. scripts/fetch_snapshot.py   only with --fetch, or if the snapshot is missing
  1. scripts/build_panel.py      panel, data report          results/phase1/
  2. scripts/run_baselines.py    naive, EWMA, HAR, GARCH      results/phase2/
  3. scripts/run_ml.py           pooled linear and boosting   results/phase3/
  4. scripts/run_breakdowns.py   where the gain comes from    results/phase4/
  5. scripts/run_robustness.py   other targets and horizons   results/phase5/
  6. pytest                      unit tests

Takes about 20 minutes on a 6-core laptop once the snapshot exists.
"""

from __future__ import annotations

import argparse
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_SNAPSHOT = ROOT / "data" / "raw" / "snapshot.db"


def run(args: list[str]) -> None:
    t0 = time.time()
    print(f"\n=== {' '.join(Path(a).name if a.endswith('.py') else a for a in args)}", flush=True)
    subprocess.run([sys.executable, *args], cwd=ROOT, check=True)
    print(f"=== done in {time.time() - t0:.0f}s", flush=True)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--fetch", action="store_true", help="download a fresh snapshot first")
    ap.add_argument("--snapshot", default=str(DEFAULT_SNAPSHOT))
    ap.add_argument("--workers", type=int, default=6, help="processes for the GARCH fits")
    ap.add_argument("--skip-tests", action="store_true")
    args = ap.parse_args()
    t0 = time.time()

    snapshot = Path(args.snapshot)
    if args.fetch or not snapshot.exists():
        run(["scripts/fetch_snapshot.py", "--out", str(snapshot)])
    run(["scripts/build_panel.py", "--snapshot", str(snapshot)])
    run(["scripts/run_baselines.py", "--workers", str(args.workers)])
    run(["scripts/run_ml.py"])
    run(["scripts/run_breakdowns.py"])
    run(["scripts/run_robustness.py"])
    if not args.skip_tests:
        run(["-m", "pytest", "-q"])
    print(f"\nAll steps finished in {time.time() - t0:.0f}s. Results are in results/.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
