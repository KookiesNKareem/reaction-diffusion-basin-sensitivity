#!/usr/bin/env python3
from __future__ import annotations

import argparse
from pathlib import Path
import sys

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from rdrobust.grayscott import INITIAL_CONDITIONS, SCHEMES, SimulationConfig
from rdrobust.plotting import disagreement_table
from rdrobust.sweep import run_configs


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run fixed-domain refinement tests at pilot disagreement points."
    )
    parser.add_argument("--run-name", default="refinement_top8")
    parser.add_argument("--points-source", default="runs/pilot/scheme_disagreement.csv")
    parser.add_argument("--top", type=int, default=8)
    parser.add_argument("--n-values", nargs="+", type=int, default=[96, 128, 192])
    parser.add_argument("--domain-size", type=float, default=96.0)
    parser.add_argument("--dt", type=float, default=1.0)
    parser.add_argument("--steps", type=int, default=2500)
    parser.add_argument("--du", type=float, default=0.16)
    parser.add_argument("--dv", type=float, default=0.08)
    parser.add_argument(
        "--initial-condition",
        default="noisy_square",
        choices=list(INITIAL_CONDITIONS),
    )
    parser.add_argument("--schemes", nargs="+", default=list(SCHEMES), choices=list(SCHEMES))
    parser.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2])
    parser.add_argument("--jobs", type=int, default=1)
    parser.add_argument("--no-save-fields", action="store_true")
    return parser.parse_args()


def load_points(path: Path, top: int) -> list[tuple[float, float]]:
    table = pd.read_csv(path)
    if "unique_classes" in table.columns:
        table = table[table["unique_classes"] > 1]
    if table.empty:
        raise ValueError(f"No disagreement points found in {path}")
    table = table.sort_values(["unique_classes", "activity_spread"], ascending=False)
    return [(float(row.feed), float(row.kill)) for row in table.head(top).itertuples(index=False)]


def main() -> int:
    args = parse_args()
    source = ROOT / args.points_source
    out_dir = ROOT / "runs" / args.run_name
    points = load_points(source, args.top)

    configs: list[SimulationConfig] = []
    for n in args.n_values:
        dx = args.domain_size / n
        for scheme in args.schemes:
            for seed in args.seeds:
                for feed, kill in points:
                    configs.append(
                        SimulationConfig(
                            n=n,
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
                    )

    df = run_configs(
        out_dir=out_dir,
        configs=configs,
        save_fields=not args.no_save_fields,
        jobs=args.jobs,
    )

    summary = disagreement_table(df)
    summary.to_csv(out_dir / "refinement_disagreement.csv", index=False)

    by_n = (
        summary.assign(disagrees=summary["unique_classes"] > 1)
        .groupby(["feed", "kill"], as_index=False)
        .agg(
            disagreement_fraction=("disagrees", "mean"),
            mean_activity_spread=("activity_spread", "mean"),
            max_unique_classes=("unique_classes", "max"),
        )
        .sort_values(["disagreement_fraction", "mean_activity_spread"], ascending=False)
    )
    by_n.to_csv(out_dir / "point_summary.csv", index=False)

    print()
    print(f"Wrote {len(df)} simulations to {out_dir}")
    print("Most persistent disagreement points:")
    print(by_n.head(args.top).to_string(index=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
