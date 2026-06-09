from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from typing import Iterable

import numpy as np
import pandas as pd

from .grayscott import SCHEMES, Scheme, SimulationConfig, simulate
from .metrics import summarize_field


def parameter_values(
    grid: int,
    feed_min: float,
    feed_max: float,
    kill_min: float,
    kill_max: float,
) -> tuple[np.ndarray, np.ndarray]:
    if grid < 2:
        raise ValueError("grid must be at least 2")
    feeds = np.linspace(feed_min, feed_max, grid)
    kills = np.linspace(kill_min, kill_max, grid)
    return feeds, kills


def field_key(config: SimulationConfig) -> str:
    raw = (
        f"{config.scheme}_n{config.n}_dx{config.dx:.6f}_dt{config.dt:.6f}_"
        f"steps{config.steps}_seed{config.seed}_F{config.feed:.6f}_k{config.kill:.6f}_"
        f"ic{config.initial_condition}_ifs{config.initial_filter_sigma:.6f}"
    )
    return raw.replace(".", "p").replace("-", "m")


def _run_one(config: SimulationConfig) -> tuple[dict[str, float | int | str | bool], str, np.ndarray]:
    result = simulate(config)
    key = field_key(config)
    metrics = summarize_field(result.v, dx=config.dx, stable=result.stable)
    record = {
        **result.metadata(),
        **metrics,
        "domain_size": config.n * config.dx,
        "field_key": key,
    }
    return record, key, result.v.astype(np.float32)


def run_configs(
    out_dir: Path,
    configs: Iterable[SimulationConfig],
    save_fields: bool = True,
    jobs: int = 1,
) -> pd.DataFrame:
    out_dir.mkdir(parents=True, exist_ok=True)
    records: list[dict[str, float | int | str | bool]] = []
    fields: dict[str, np.ndarray] = {}

    configs = list(configs)
    if not configs:
        raise ValueError("No simulation configs were provided")

    invalid_schemes = sorted({config.scheme for config in configs} - set(SCHEMES))
    if invalid_schemes:
        raise ValueError(f"Unknown schemes: {invalid_schemes}")

    total = len(configs)

    def store(record: dict[str, float | int | str | bool], key: str, field: np.ndarray, completed: int) -> None:
        records.append(record)
        if save_fields:
            fields[key] = field
        print(
            f"[{completed:>4}/{total}] {record['scheme']} n={record['n']} seed={record['seed']} "
            f"F={record['feed']:.5f} k={record['kill']:.5f} "
            f"class={record['pattern_class']} std={record['v_std']:.4g}",
            flush=True,
        )

    if jobs <= 1:
        for completed, config in enumerate(configs, start=1):
            record, key, field = _run_one(config)
            store(record, key, field, completed)
    else:
        with ProcessPoolExecutor(max_workers=jobs) as pool:
            futures = [pool.submit(_run_one, config) for config in configs]
            for completed, future in enumerate(as_completed(futures), start=1):
                record, key, field = future.result()
                store(record, key, field, completed)

    df = pd.DataFrame.from_records(records).sort_values(
        ["n", "scheme", "seed", "feed", "kill"]
    )
    df.to_csv(out_dir / "metrics.csv", index=False)

    if save_fields and fields:
        np.savez_compressed(out_dir / "final_v.npz", **fields)

    return df


def build_configs(
    feeds: Iterable[float],
    kills: Iterable[float],
    schemes: Iterable[Scheme] = SCHEMES,
    seeds: Iterable[int] = (0,),
    n: int = 96,
    dx: float = 1.0,
    dt: float = 1.0,
    steps: int = 1500,
    du: float = 0.16,
    dv: float = 0.08,
    initial_condition: str = "noisy_square",
    initial_filter_sigma: float = 0.0,
) -> list[SimulationConfig]:
    configs: list[SimulationConfig] = []
    for scheme in schemes:
        for seed in seeds:
            for feed in feeds:
                for kill in kills:
                    configs.append(
                        SimulationConfig(
                            n=n,
                            dx=dx,
                            dt=dt,
                            steps=steps,
                            du=du,
                            dv=dv,
                            feed=float(feed),
                            kill=float(kill),
                            scheme=scheme,
                            seed=int(seed),
                            initial_filter_sigma=initial_filter_sigma,
                            initial_condition=initial_condition,  # type: ignore[arg-type]
                        )
                    )
    return configs


def run_sweep(
    out_dir: Path,
    feeds: Iterable[float],
    kills: Iterable[float],
    schemes: Iterable[Scheme] = SCHEMES,
    seeds: Iterable[int] = (0,),
    n: int = 96,
    dx: float = 1.0,
    dt: float = 1.0,
    steps: int = 1500,
    du: float = 0.16,
    dv: float = 0.08,
    initial_condition: str = "noisy_square",
    initial_filter_sigma: float = 0.0,
    save_fields: bool = True,
    jobs: int = 1,
) -> pd.DataFrame:
    configs = build_configs(
        feeds=feeds,
        kills=kills,
        schemes=schemes,
        seeds=seeds,
        n=n,
        dx=dx,
        dt=dt,
        steps=steps,
        du=du,
        dv=dv,
        initial_condition=initial_condition,
        initial_filter_sigma=initial_filter_sigma,
    )
    return run_configs(out_dir=out_dir, configs=configs, save_fields=save_fields, jobs=jobs)
