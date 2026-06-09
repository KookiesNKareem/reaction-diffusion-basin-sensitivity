#!/usr/bin/env python3
from __future__ import annotations

import argparse
from pathlib import Path
import sys

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from rdrobust.grayscott import INITIAL_CONDITIONS, SCHEMES, SimulationConfig
from rdrobust.sweep import run_configs


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run a focused Gray-Scott boundary scan.")
    parser.add_argument("--run-name", default="boundary_scan_noisy_n192")
    parser.add_argument("--feed-values", nargs="+", type=float, default=[0.020, 0.021, 0.022, 0.023, 0.024])
    parser.add_argument("--kill-values", nargs="+", type=float, default=[0.0585, 0.0595, 0.0605, 0.0615, 0.0625])
    parser.add_argument("--n", type=int, default=192)
    parser.add_argument("--domain-size", type=float, default=96.0)
    parser.add_argument("--dt", type=float, default=1.0)
    parser.add_argument("--steps", type=int, default=2500)
    parser.add_argument("--du", type=float, default=0.16)
    parser.add_argument("--dv", type=float, default=0.08)
    parser.add_argument("--schemes", nargs="+", default=list(SCHEMES), choices=list(SCHEMES))
    parser.add_argument("--seeds", nargs="+", type=int, default=list(range(20)))
    parser.add_argument("--initial-condition", choices=list(INITIAL_CONDITIONS), default="noisy_square")
    parser.add_argument("--jobs", type=int, default=1)
    parser.add_argument("--no-save-fields", action="store_true")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    out_dir = ROOT / "runs" / args.run_name
    dx = args.domain_size / args.n
    configs = [
        SimulationConfig(
            n=args.n,
            dx=dx,
            dt=args.dt,
            steps=args.steps,
            du=args.du,
            dv=args.dv,
            feed=feed,
            kill=kill,
            scheme=scheme,
            seed=seed,
            initial_condition=args.initial_condition,
        )
        for scheme in args.schemes
        for seed in args.seeds
        for feed in args.feed_values
        for kill in args.kill_values
    ]
    df = run_configs(
        out_dir=out_dir,
        configs=configs,
        save_fields=not args.no_save_fields,
        jobs=args.jobs,
    )
    df["active"] = df["pattern_class"] != "homogeneous"
    summary = (
        df.groupby(["feed", "kill", "scheme"], as_index=False)
        .agg(
            active_fraction=("active", "mean"),
            active_count=("active", "sum"),
            trials=("active", "size"),
            mean_activity=("v_std", "mean"),
            median_activity=("v_std", "median"),
        )
        .sort_values(["feed", "kill", "scheme"])
    )
    summary.to_csv(out_dir / "boundary_summary.csv", index=False)

    disagreement = (
        summary.groupby(["feed", "kill"], as_index=False)
        .agg(
            active_fraction_spread=("active_fraction", lambda x: float(np.max(x) - np.min(x))),
            mean_activity_spread=("mean_activity", lambda x: float(np.max(x) - np.min(x))),
        )
        .sort_values(["active_fraction_spread", "mean_activity_spread"], ascending=False)
    )
    disagreement.to_csv(out_dir / "boundary_disagreement.csv", index=False)

    print()
    print(f"Wrote {len(df)} simulations to {out_dir}")
    print("Largest active-fraction spreads:")
    print(disagreement.head(10).to_string(index=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
