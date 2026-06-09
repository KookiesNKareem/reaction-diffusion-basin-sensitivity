#!/usr/bin/env python3
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
import sys

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from rdrobust.brusselator import BrusselatorConfig, simulate
from rdrobust.grayscott import SCHEMES
from rdrobust.metrics import summarize_field


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run a Brusselator diffusion-scheme onset sweep.")
    parser.add_argument("--run-name", default="brusselator_onset_pilot")
    parser.add_argument("--b-values", nargs="+", type=float, default=[1.40, 1.50, 1.56, 1.60, 1.65, 1.70, 1.80, 1.90])
    parser.add_argument("--a", type=float, default=1.0)
    parser.add_argument("--du", type=float, default=1.0)
    parser.add_argument("--dv", type=float, default=16.0)
    parser.add_argument("--n", type=int, default=128)
    parser.add_argument("--domain-size", type=float, default=64.0)
    parser.add_argument("--dt", type=float, default=0.05)
    parser.add_argument("--steps", type=int, default=5000)
    parser.add_argument("--schemes", nargs="+", default=list(SCHEMES), choices=list(SCHEMES))
    parser.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2])
    parser.add_argument("--perturbation", choices=["lowpass", "white"], default="lowpass")
    parser.add_argument("--perturbation-amplitude", type=float, default=0.05)
    parser.add_argument("--jobs", type=int, default=1)
    parser.add_argument("--no-save-fields", action="store_true")
    return parser.parse_args()


def field_key(config: BrusselatorConfig) -> str:
    raw = (
        f"{config.scheme}_n{config.n}_dx{config.dx:.6f}_dt{config.dt:.6f}_"
        f"steps{config.steps}_seed{config.seed}_a{config.a:.6f}_b{config.b:.6f}"
    )
    return raw.replace(".", "p").replace("-", "m")


def run_one(config: BrusselatorConfig) -> tuple[dict[str, float | int | str | bool], str, np.ndarray]:
    result = simulate(config)
    metrics = summarize_field(result.v, dx=config.dx, stable=result.stable)
    key = field_key(config)
    record = {
        "model": "brusselator",
        **result.metadata(),
        "domain_size": config.n * config.dx,
        **metrics,
        "field_key": key,
    }
    return record, key, result.v.astype(np.float32)


def main() -> int:
    args = parse_args()
    out_dir = ROOT / "runs" / args.run_name
    out_dir.mkdir(parents=True, exist_ok=True)
    dx = args.domain_size / args.n

    configs = [
        BrusselatorConfig(
            n=args.n,
            dx=dx,
            dt=args.dt,
            steps=args.steps,
            du=args.du,
            dv=args.dv,
            a=args.a,
            b=b,
            scheme=scheme,
            seed=seed,
            perturbation=args.perturbation,
            perturbation_amplitude=args.perturbation_amplitude,
        )
        for scheme in args.schemes
        for seed in args.seeds
        for b in args.b_values
    ]

    records = []
    fields = {}
    total = len(configs)
    if args.jobs <= 1:
        iterator = enumerate((run_one(config) for config in configs), start=1)
    else:
        with ProcessPoolExecutor(max_workers=args.jobs) as pool:
            futures = [pool.submit(run_one, config) for config in configs]
            iterator = enumerate((future.result() for future in as_completed(futures)), start=1)
            for completed, (record, key, field) in iterator:
                records.append(record)
                if not args.no_save_fields:
                    fields[key] = field
                print(
                    f"[{completed:>4}/{total}] {record['scheme']} seed={record['seed']} "
                    f"B={record['b']:.4f} class={record['pattern_class']} std={record['v_std']:.4g}",
                    flush=True,
                )
            iterator = None

    if args.jobs <= 1:
        for completed, (record, key, field) in iterator:
            records.append(record)
            if not args.no_save_fields:
                fields[key] = field
            print(
                f"[{completed:>4}/{total}] {record['scheme']} seed={record['seed']} "
                f"B={record['b']:.4f} class={record['pattern_class']} std={record['v_std']:.4g}",
                flush=True,
            )

    df = pd.DataFrame.from_records(records).sort_values(["scheme", "seed", "b"])
    df.to_csv(out_dir / "metrics.csv", index=False)
    if fields:
        np.savez_compressed(out_dir / "final_v.npz", **fields)

    df["active"] = df["pattern_class"] != "homogeneous"
    summary = (
        df.groupby(["b", "scheme"], as_index=False)
        .agg(active_fraction=("active", "mean"), mean_activity=("v_std", "mean"))
        .sort_values(["b", "scheme"])
    )
    summary.to_csv(out_dir / "summary.csv", index=False)
    print()
    print(summary.to_string(index=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
