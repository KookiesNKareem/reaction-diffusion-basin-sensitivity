#!/usr/bin/env python3
from __future__ import annotations

import argparse
from pathlib import Path
import sys

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from rdrobust.grayscott import SCHEMES, SimulationConfig
from rdrobust.sweep import run_configs


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run initial-condition filtering sensitivity tests.")
    parser.add_argument("--run-name", default="filter_sensitivity_noisy_n192_seeds20")
    parser.add_argument("--feed", type=float, default=0.022)
    parser.add_argument("--kill", type=float, default=0.060625)
    parser.add_argument("--n", type=int, default=192)
    parser.add_argument("--domain-size", type=float, default=96.0)
    parser.add_argument("--dt", type=float, default=1.0)
    parser.add_argument("--steps", type=int, default=2500)
    parser.add_argument("--du", type=float, default=0.16)
    parser.add_argument("--dv", type=float, default=0.08)
    parser.add_argument("--schemes", nargs="+", default=list(SCHEMES), choices=list(SCHEMES))
    parser.add_argument("--filter-sigmas", nargs="+", type=float, default=[0.0, 1.0, 2.0, 4.0])
    parser.add_argument("--seeds", nargs="+", type=int, default=list(range(20)))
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
            feed=args.feed,
            kill=args.kill,
            scheme=scheme,
            seed=seed,
            initial_condition="noisy_square",
            initial_filter_sigma=filter_sigma,
        )
        for filter_sigma in args.filter_sigmas
        for scheme in args.schemes
        for seed in args.seeds
    ]

    df = run_configs(
        out_dir=out_dir,
        configs=configs,
        save_fields=not args.no_save_fields,
        jobs=args.jobs,
    )
    df["active"] = df["pattern_class"] != "homogeneous"
    summary = (
        df.groupby(["initial_filter_sigma", "scheme"], as_index=False)
        .agg(
            active_count=("active", "sum"),
            trials=("active", "size"),
            active_fraction=("active", "mean"),
            mean_activity=("v_std", "mean"),
            median_activity=("v_std", "median"),
        )
        .sort_values(["initial_filter_sigma", "scheme"])
    )
    summary.to_csv(out_dir / "filter_summary.csv", index=False)

    print()
    print(summary.to_string(index=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
