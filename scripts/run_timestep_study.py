#!/usr/bin/env python3
from __future__ import annotations

import argparse
from pathlib import Path
import sys

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from rdrobust.grayscott import INITIAL_CONDITIONS, SCHEMES, SimulationConfig
from rdrobust.sweep import run_configs


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run fixed-final-time time-step sensitivity tests.")
    parser.add_argument("--run-name", default="timestep_top1_noisy_n192")
    parser.add_argument("--feed", type=float, default=0.022)
    parser.add_argument("--kill", type=float, default=0.060625)
    parser.add_argument("--n", type=int, default=192)
    parser.add_argument("--domain-size", type=float, default=96.0)
    parser.add_argument("--final-time", type=float, default=2500.0)
    parser.add_argument("--dt-values", nargs="+", type=float, default=[0.5, 1.0, 2.0])
    parser.add_argument("--du", type=float, default=0.16)
    parser.add_argument("--dv", type=float, default=0.08)
    parser.add_argument("--schemes", nargs="+", default=list(SCHEMES), choices=list(SCHEMES))
    parser.add_argument("--seeds", nargs="+", type=int, default=list(range(10)))
    parser.add_argument(
        "--initial-condition",
        default="noisy_square",
        choices=list(INITIAL_CONDITIONS),
    )
    parser.add_argument("--jobs", type=int, default=1)
    parser.add_argument("--no-save-fields", action="store_true")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    out_dir = ROOT / "runs" / args.run_name
    dx = args.domain_size / args.n

    configs: list[SimulationConfig] = []
    for dt in args.dt_values:
        steps = int(round(args.final_time / dt))
        actual_time = steps * dt
        if abs(actual_time - args.final_time) > 1.0e-9:
            raise ValueError(f"dt={dt} does not divide final_time={args.final_time}")
        for scheme in args.schemes:
            for seed in args.seeds:
                configs.append(
                    SimulationConfig(
                        n=args.n,
                        dx=dx,
                        dt=dt,
                        steps=steps,
                        du=args.du,
                        dv=args.dv,
                        feed=args.feed,
                        kill=args.kill,
                        scheme=scheme,
                        seed=seed,
                        initial_condition=args.initial_condition,
                    )
                )

    df = run_configs(
        out_dir=out_dir,
        configs=configs,
        save_fields=not args.no_save_fields,
        jobs=args.jobs,
    )
    df["active"] = df["pattern_class"] != "homogeneous"
    summary = (
        df.groupby(["dt", "scheme"], as_index=False)
        .agg(
            active_count=("active", "sum"),
            trials=("active", "size"),
            active_fraction=("active", "mean"),
            mean_activity=("v_std", "mean"),
        )
        .sort_values(["dt", "scheme"])
    )
    summary.to_csv(out_dir / "timestep_summary.csv", index=False)
    print()
    print(summary.to_string(index=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
