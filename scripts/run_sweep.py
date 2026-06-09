#!/usr/bin/env python3
from __future__ import annotations

import argparse
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from rdrobust.grayscott import INITIAL_CONDITIONS, SCHEMES
from rdrobust.plotting import disagreement_table, write_all_plots
from rdrobust.sweep import parameter_values, run_sweep


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run a Gray-Scott numerical robustness sweep.")
    parser.add_argument("--run-name", default="pilot", help="Name under runs/.")
    parser.add_argument("--grid", type=int, default=9, help="Number of feed and kill values.")
    parser.add_argument("--feed-min", type=float, default=0.022)
    parser.add_argument("--feed-max", type=float, default=0.062)
    parser.add_argument("--kill-min", type=float, default=0.045)
    parser.add_argument("--kill-max", type=float, default=0.070)
    parser.add_argument("--n", type=int, default=96)
    parser.add_argument("--dx", type=float, default=1.0)
    parser.add_argument(
        "--domain-size",
        type=float,
        default=None,
        help="Physical domain length. If provided, dx is set to domain_size / n.",
    )
    parser.add_argument("--dt", type=float, default=1.0)
    parser.add_argument("--steps", type=int, default=1500)
    parser.add_argument("--du", type=float, default=0.16)
    parser.add_argument("--dv", type=float, default=0.08)
    parser.add_argument(
        "--initial-condition",
        default="noisy_square",
        choices=list(INITIAL_CONDITIONS),
    )
    parser.add_argument("--schemes", nargs="+", default=list(SCHEMES), choices=list(SCHEMES))
    parser.add_argument("--seeds", nargs="+", type=int, default=[0])
    parser.add_argument("--jobs", type=int, default=1, help="Parallel worker processes.")
    parser.add_argument("--no-save-fields", action="store_true")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    out_dir = ROOT / "runs" / args.run_name
    feeds, kills = parameter_values(
        grid=args.grid,
        feed_min=args.feed_min,
        feed_max=args.feed_max,
        kill_min=args.kill_min,
        kill_max=args.kill_max,
    )
    dx = args.domain_size / args.n if args.domain_size is not None else args.dx

    df = run_sweep(
        out_dir=out_dir,
        feeds=feeds,
        kills=kills,
        schemes=args.schemes,
        seeds=args.seeds,
        n=args.n,
        dx=dx,
        dt=args.dt,
        steps=args.steps,
        du=args.du,
        dv=args.dv,
        initial_condition=args.initial_condition,
        save_fields=not args.no_save_fields,
        jobs=args.jobs,
    )
    plot_paths = write_all_plots(df, out_dir)
    disagree = disagreement_table(df)
    class_disagreement = int((disagree["unique_classes"] > 1).sum())

    print()
    print(f"Wrote {len(df)} simulations to {out_dir}")
    print(f"Parameter points with class disagreement: {class_disagreement}/{len(disagree)}")
    for path in plot_paths:
        print(f"Wrote {path}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
