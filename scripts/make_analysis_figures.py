#!/usr/bin/env python3
from __future__ import annotations

from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import fisher_exact

ROOT = Path(__file__).resolve().parents[1]
RUNS = ROOT / "runs"
FIGURES = ROOT / "figures"

SCHEME_ORDER = ["fd5", "fd9", "spectral"]
SCHEME_LABELS = {
    "fd5": "5-point FD",
    "fd9": "9-point FD",
    "spectral": "spectral",
}
SCHEME_COLORS = {
    "fd5": "#0072B2",
    "fd9": "#009E73",
    "spectral": "#D55E00",
}
PANEL_FONT = {"fontweight": "bold", "fontsize": 7}


def set_style() -> None:
    mpl.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 7,
            "axes.labelsize": 7,
            "axes.titlesize": 7,
            "axes.linewidth": 0.75,
            "xtick.labelsize": 6,
            "ytick.labelsize": 6,
            "legend.fontsize": 6,
            "figure.titlesize": 7,
            "savefig.bbox": "tight",
            "savefig.pad_inches": 0.02,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
        }
    )


def save_figure(fig: mpl.figure.Figure, stem: str) -> list[Path]:
    FIGURES.mkdir(parents=True, exist_ok=True)
    paths = [FIGURES / f"{stem}.png", FIGURES / f"{stem}.pdf"]
    for path in paths:
        fig.savefig(path, dpi=300)
    plt.close(fig)
    return paths


def wilson_interval(successes: int, trials: int, z: float = 1.96) -> tuple[float, float]:
    if trials <= 0:
        raise ValueError("trials must be positive")
    p = successes / trials
    denom = 1.0 + z**2 / trials
    center = (p + z**2 / (2.0 * trials)) / denom
    half_width = z * np.sqrt((p * (1.0 - p) + z**2 / (4.0 * trials)) / trials) / denom
    return max(0.0, center - half_width), min(1.0, center + half_width)


def wilson_yerr(frame: pd.DataFrame) -> np.ndarray:
    intervals = [wilson_interval(int(row.active_count), int(row.trials)) for row in frame.itertuples()]
    lower = np.array([row.active_fraction - lo for row, (lo, _) in zip(frame.itertuples(), intervals)])
    upper = np.array([hi - row.active_fraction for row, (_, hi) in zip(frame.itertuples(), intervals)])
    return np.vstack([lower, upper])


def add_panel_label(ax: mpl.axes.Axes, label: str, color: str = "black", outside: bool = False) -> None:
    if outside:
        ax.text(
            -0.12,
            1.04,
            label,
            transform=ax.transAxes,
            ha="left",
            va="bottom",
            color=color,
            clip_on=False,
            **PANEL_FONT,
        )
    else:
        ax.text(
            0.03,
            0.96,
            label,
            transform=ax.transAxes,
            ha="left",
            va="top",
            color=color,
            **PANEL_FONT,
        )


def prepare_metrics(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    if "initial_condition" not in out.columns:
        out["initial_condition"] = "noisy_square"
    out["initial_condition"] = out["initial_condition"].fillna("noisy_square")
    out["active"] = out["pattern_class"] != "homogeneous"
    return out


def make_basin_probability() -> list[Path]:
    preferred = RUNS / "basin_top1_noisy_n192_seeds60"
    run_dir = preferred if preferred.exists() else RUNS / "basin_top1_noisy_n192_seeds20"
    df = prepare_metrics(pd.read_csv(run_dir / "metrics.csv"))

    summary = (
        df.groupby("scheme")
        .agg(
            active_count=("active", "sum"),
            trials=("active", "size"),
            active_fraction=("active", "mean"),
        )
        .reindex(SCHEME_ORDER)
    )
    summary.to_csv(run_dir / "basin_probability_summary.csv")

    test_rows = []
    for idx, scheme_a in enumerate(SCHEME_ORDER):
        for scheme_b in SCHEME_ORDER[idx + 1 :]:
            row_a = summary.loc[scheme_a]
            row_b = summary.loc[scheme_b]
            active_a = int(row_a.active_count)
            active_b = int(row_b.active_count)
            inactive_a = int(row_a.trials) - active_a
            inactive_b = int(row_b.trials) - active_b
            odds_ratio, p_value = fisher_exact(
                [[active_a, inactive_a], [active_b, inactive_b]],
                alternative="two-sided",
            )
            test_rows.append(
                {
                    "scheme_a": scheme_a,
                    "scheme_b": scheme_b,
                    "active_a": active_a,
                    "inactive_a": inactive_a,
                    "active_b": active_b,
                    "inactive_b": inactive_b,
                    "odds_ratio": odds_ratio,
                    "p_value": p_value,
                }
            )
    pd.DataFrame(test_rows).to_csv(run_dir / "basin_scheme_tests.csv", index=False)

    yerr = wilson_yerr(summary)

    thresholds = np.array([1.0e-8, 1.0e-5, 1.0e-3, 1.0e-2, 3.0e-2, 5.0e-2])
    threshold_rows = []
    for threshold in thresholds:
        for scheme in SCHEME_ORDER:
            values = df[df["scheme"] == scheme]["v_std"].to_numpy()
            threshold_rows.append(
                {
                    "threshold": threshold,
                    "scheme": scheme,
                    "active_fraction": float(np.mean(values > threshold)),
                    "active_count": int(np.sum(values > threshold)),
                    "trials": int(values.size),
                }
            )
    threshold_summary = pd.DataFrame(threshold_rows)
    threshold_summary.to_csv(run_dir / "threshold_robustness.csv", index=False)

    fig, axes = plt.subplots(1, 3, figsize=(7.15, 2.55), constrained_layout=True)
    x = np.arange(len(SCHEME_ORDER))
    colors = [SCHEME_COLORS[s] for s in SCHEME_ORDER]

    axes[0].bar(
        x,
        summary["active_fraction"],
        yerr=yerr,
        color=colors,
        edgecolor="black",
        linewidth=0.5,
        capsize=3,
        error_kw={"elinewidth": 0.8, "capthick": 0.8},
    )
    axes[0].set_xticks(x, [SCHEME_LABELS[s] for s in SCHEME_ORDER], rotation=18, ha="right")
    axes[0].set_ylim(0.0, 1.05)
    axes[0].set_ylabel("active-state probability")
    axes[0].set_title(r"$F=0.022,\ k=0.060625,\ n=192$")
    axes[0].spines[["top", "right"]].set_visible(False)
    axes[0].grid(axis="y", alpha=0.20, linewidth=0.5)
    for idx, row in enumerate(summary.itertuples()):
        axes[0].text(
            idx,
            1.02,
            f"{int(row.active_count)}/{int(row.trials)}",
            ha="center",
            va="bottom",
            fontsize=7,
        )
    add_panel_label(axes[0], "a", outside=True)

    for idx, scheme in enumerate(SCHEME_ORDER):
        part = df[df["scheme"] == scheme].sort_values("seed")
        values = np.log10(part["v_std"].to_numpy() + 1.0e-12)
        offsets = np.linspace(-0.08, 0.08, len(values))
        axes[1].scatter(
            np.full(len(values), idx) + offsets,
            values,
            s=14,
            color=SCHEME_COLORS[scheme],
            edgecolor="black",
            linewidth=0.25,
            alpha=0.85,
        )
        axes[1].plot(
            [idx - 0.14, idx + 0.14],
            [np.mean(values), np.mean(values)],
            color="black",
            linewidth=1.0,
        )
    axes[1].set_xticks(x, [SCHEME_LABELS[s] for s in SCHEME_ORDER], rotation=18, ha="right")
    axes[1].set_ylabel(r"$\log_{10}[\mathrm{std}(v)+10^{-12}]$")
    axes[1].set_title("seed-level final activity")
    axes[1].spines[["top", "right"]].set_visible(False)
    axes[1].grid(axis="y", alpha=0.20, linewidth=0.5)
    add_panel_label(axes[1], "b", outside=True)

    for scheme in SCHEME_ORDER:
        part = threshold_summary[threshold_summary["scheme"] == scheme]
        axes[2].plot(
            part["threshold"],
            part["active_fraction"],
            marker="o",
            markersize=3.0,
            linewidth=1.1,
            color=SCHEME_COLORS[scheme],
            label=SCHEME_LABELS[scheme],
        )
    axes[2].set_xscale("log")
    axes[2].set_ylim(-0.03, 1.03)
    axes[2].set_xlabel(r"activity threshold")
    axes[2].set_ylabel("active-state fraction")
    axes[2].set_title("threshold robustness")
    axes[2].grid(True, alpha=0.20, linewidth=0.5)
    axes[2].spines[["top", "right"]].set_visible(False)
    axes[2].legend(loc="lower left", frameon=False)
    add_panel_label(axes[2], "c", outside=True)

    return save_figure(fig, "fig_basin_probability")


def make_basin_probability_main() -> list[Path]:
    preferred = RUNS / "basin_top1_noisy_n192_seeds60"
    run_dir = preferred if preferred.exists() else RUNS / "basin_top1_noisy_n192_seeds20"
    summary = pd.read_csv(run_dir / "basin_probability_summary.csv", index_col=0).reindex(SCHEME_ORDER)
    yerr = wilson_yerr(summary)

    fig, ax = plt.subplots(figsize=(3.35, 2.10), constrained_layout=True)
    x = np.arange(len(SCHEME_ORDER))
    colors = [SCHEME_COLORS[s] for s in SCHEME_ORDER]
    ax.bar(
        x,
        summary["active_fraction"],
        yerr=yerr,
        color=colors,
        edgecolor="black",
        linewidth=0.5,
        capsize=3,
        error_kw={"elinewidth": 0.8, "capthick": 0.8},
    )
    ax.set_xticks(x, [SCHEME_LABELS[s] for s in SCHEME_ORDER], rotation=18, ha="right")
    ax.set_ylim(0.0, 1.05)
    ax.set_ylabel("active-state probability")
    ax.set_title(r"$F=0.022,\ k=0.060625,\ n=192$")
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(axis="y", alpha=0.20, linewidth=0.5)
    for idx, row in enumerate(summary.itertuples()):
        ax.text(
            idx,
            1.02,
            f"{int(row.active_count)}/{int(row.trials)}",
            ha="center",
            va="bottom",
            fontsize=7,
        )
    return save_figure(fig, "fig_basin_probability_main")


def make_boundary_fields() -> list[Path]:
    run_dir = RUNS / "example_boundary_fields_n192"
    df = pd.read_csv(run_dir / "metrics.csv").set_index("scheme").loc[SCHEME_ORDER].reset_index()
    fields = np.load(run_dir / "final_v.npz")
    arrays = [fields[row.field_key] for row in df.itertuples()]
    vmin = 0.0
    vmax = max(float(np.max(arr)) for arr in arrays)

    fig, axes = plt.subplots(1, 3, figsize=(7.15, 2.25), constrained_layout=True)
    image = None
    for idx, (ax, row, array) in enumerate(zip(axes, df.itertuples(index=False), arrays)):
        image = ax.imshow(array, origin="lower", cmap="magma", vmin=vmin, vmax=vmax, interpolation="nearest")
        class_label = {
            "spot_like": "active spots",
            "mixed": "active mixed",
            "stripe_like": "active stripes",
            "homogeneous": "homogeneous",
        }.get(row.pattern_class, row.pattern_class)
        activity_label = r"$\mathrm{std}(v)<10^{-12}$" if row.v_std < 1.0e-12 else rf"$\mathrm{{std}}(v)={row.v_std:.3f}$"
        ax.set_title(f"{SCHEME_LABELS[row.scheme]}\n{class_label}, {activity_label}")
        ax.set_xticks([])
        ax.set_yticks([])
        add_panel_label(ax, chr(ord("a") + idx), color="white")
    if image is not None:
        cbar = fig.colorbar(image, ax=axes, location="right", shrink=0.82, pad=0.015)
        cbar.set_label(r"$v(x,y,t_f)$")
    return save_figure(fig, "fig_boundary_fields")


def load_refinement_frames() -> pd.DataFrame:
    frames = []
    preferred_basin = RUNS / "basin_top1_noisy_n192_seeds60"
    basin_run_name = "basin_top1_noisy_n192_seeds60" if preferred_basin.exists() else "basin_top1_noisy_n192_seeds20"
    run_names = [
        "refinement_top4_n96_n128",
        "refinement_top2_n192",
        basin_run_name,
        "convergence_top2_smooth_n96_n128_n192",
    ]
    for run_name in run_names:
        frame = prepare_metrics(pd.read_csv(RUNS / run_name / "metrics.csv"))
        frame["run_name"] = run_name
        frames.append(frame)
    df = pd.concat(frames, ignore_index=True)
    df = df.drop_duplicates(
        ["initial_condition", "feed", "kill", "n", "scheme", "seed"],
        keep="last",
    )
    return df


def make_refinement_summary() -> list[Path]:
    df = load_refinement_frames()
    df = df[
        ((np.isclose(df["feed"], 0.022) & np.isclose(df["kill"], 0.060625)))
        | ((np.isclose(df["feed"], 0.047) & np.isclose(df["kill"], 0.066875)))
    ].copy()
    df["point"] = np.where(
        np.isclose(df["feed"], 0.022),
        r"$F=0.022,\ k=0.060625$",
        r"$F=0.047,\ k=0.066875$",
    )

    summary = (
        df.groupby(["initial_condition", "point", "n", "scheme"], as_index=False)
        .agg(active_count=("active", "sum"), active_fraction=("active", "mean"), trials=("active", "size"))
        .sort_values(["initial_condition", "point", "n", "scheme"])
    )
    out_dir = RUNS / "refinement_summary"
    out_dir.mkdir(parents=True, exist_ok=True)
    summary.to_csv(out_dir / "refinement_summary.csv", index=False)

    points = [r"$F=0.022,\ k=0.060625$", r"$F=0.047,\ k=0.066875$"]
    fig, axes = plt.subplots(1, 2, figsize=(7.15, 2.55), sharey=True, constrained_layout=True)

    for ax, point, label in zip(axes, points, ["a", "b"]):
        for scheme in SCHEME_ORDER:
            noisy = summary[
                (summary["point"] == point)
                & (summary["scheme"] == scheme)
                & (summary["initial_condition"] == "noisy_square")
            ]
            smooth = summary[
                (summary["point"] == point)
                & (summary["scheme"] == scheme)
                & (summary["initial_condition"] == "smooth_disk")
            ]
            if not noisy.empty:
                ax.plot(
                    noisy["n"],
                    noisy["active_fraction"],
                    marker="o",
                    markersize=4,
                    linewidth=1.2,
                    color=SCHEME_COLORS[scheme],
                    label=SCHEME_LABELS[scheme],
                )
            if not smooth.empty:
                ax.plot(
                    smooth["n"],
                    smooth["active_fraction"],
                    marker="s",
                    markersize=4,
                    linewidth=1.0,
                    linestyle="--",
                    color=SCHEME_COLORS[scheme],
                    markerfacecolor="white",
                    markeredgewidth=0.8,
                )
        ax.set_title(point)
        ax.set_xlabel("grid points per side")
        ax.set_ylim(-0.03, 1.03)
        ax.set_xlim(88, 200)
        ax.set_xticks([96, 128, 192])
        ax.grid(True, alpha=0.20, linewidth=0.5)
        ax.spines[["top", "right"]].set_visible(False)
        add_panel_label(ax, label, outside=True)

    axes[0].set_ylabel("active-state fraction")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=3, frameon=False, bbox_to_anchor=(0.54, -0.08))
    return save_figure(fig, "fig_refinement_summary")


def make_pilot_maps() -> list[Path]:
    df = pd.read_csv(RUNS / "pilot" / "metrics.csv")
    schemes = SCHEME_ORDER
    vmax = float(df["v_std"].quantile(0.98))
    fig, axes = plt.subplots(1, 4, figsize=(7.15, 2.20), constrained_layout=True)

    image = None
    for ax, scheme, label in zip(axes[:3], schemes, ["a", "b", "c"]):
        pivot = (
            df[df["scheme"] == scheme]
            .pivot_table(index="kill", columns="feed", values="v_std", aggfunc="mean")
            .sort_index()
            .sort_index(axis=1)
        )
        image = ax.imshow(
            pivot.values,
            origin="lower",
            aspect="auto",
            interpolation="nearest",
            vmin=0.0,
            vmax=vmax,
            extent=[
                float(pivot.columns.min()),
                float(pivot.columns.max()),
                float(pivot.index.min()),
                float(pivot.index.max()),
            ],
            cmap="viridis",
        )
        ax.set_title(SCHEME_LABELS[scheme])
        ax.set_xlabel(r"$F$")
        ax.set_ylabel(r"$k$" if scheme == "fd5" else "")
        ax.tick_params(length=2.5)
        add_panel_label(ax, label)

    disagreement = pd.read_csv(RUNS / "pilot" / "scheme_disagreement.csv")
    pivot = (
        disagreement.pivot_table(index="kill", columns="feed", values="unique_classes", aggfunc="max")
        .sort_index()
        .sort_index(axis=1)
    )
    im = axes[3].imshow(
        pivot.values,
        origin="lower",
        aspect="auto",
        interpolation="nearest",
        vmin=1,
        vmax=3,
        extent=[
            float(pivot.columns.min()),
            float(pivot.columns.max()),
            float(pivot.index.min()),
            float(pivot.index.max()),
        ],
        cmap="magma",
    )
    axes[3].set_title("class disagreement")
    axes[3].set_xlabel(r"$F$")
    axes[3].set_ylabel("")
    add_panel_label(axes[3], "d", color="white")

    if image is not None:
        fig.colorbar(image, ax=axes[:3], location="bottom", shrink=0.82, pad=0.12, label=r"$\mathrm{std}(v)$")
    cbar = fig.colorbar(im, ax=axes[3], location="bottom", shrink=0.92, pad=0.12, ticks=[1, 2, 3])
    cbar.set_label("unique classes")
    return save_figure(fig, "fig_pilot_maps")


def make_local_boundary_scan() -> list[Path]:
    run_dir = RUNS / "boundary_scan_noisy_n192_3x3_seeds10"
    summary = pd.read_csv(run_dir / "boundary_summary.csv")

    fig, axes = plt.subplots(1, 3, figsize=(7.15, 2.25), constrained_layout=True, sharex=True, sharey=True)
    image = None
    target = (0.022, 0.060625)
    feed_values = np.sort(summary["feed"].unique())
    kill_values = np.sort(summary["kill"].unique())
    feed_step = float(np.min(np.diff(feed_values)))
    kill_step = float(np.min(np.diff(kill_values)))
    extent = [
        float(feed_values[0] - 0.5 * feed_step),
        float(feed_values[-1] + 0.5 * feed_step),
        float(kill_values[0] - 0.5 * kill_step),
        float(kill_values[-1] + 0.5 * kill_step),
    ]
    for ax, scheme, label in zip(axes, SCHEME_ORDER, ["a", "b", "c"]):
        part = summary[summary["scheme"] == scheme]
        pivot = (
            part.pivot_table(index="kill", columns="feed", values="active_fraction", aggfunc="mean")
            .sort_index()
            .sort_index(axis=1)
        )
        image = ax.imshow(
            pivot.values,
            origin="lower",
            interpolation="nearest",
            aspect="auto",
            extent=extent,
            cmap="viridis",
            vmin=0.0,
            vmax=1.0,
        )
        ax.plot(target[0], target[1], marker="x", color="white", markersize=5, markeredgewidth=1.3)
        ax.plot(target[0], target[1], marker="x", color="black", markersize=6.5, markeredgewidth=0.55)
        ax.set_title(SCHEME_LABELS[scheme])
        ax.set_xlabel(r"$F$")
        ax.set_xticks([0.021, 0.022, 0.023])
        ax.set_yticks([0.0595, 0.0605, 0.0615])
        ax.tick_params(length=2.5)
        ax.set_xlim(extent[0], extent[1])
        ax.set_ylim(extent[2], extent[3])
        ax.set_aspect("equal", adjustable="box")
        add_panel_label(ax, label, color="white")
    axes[0].set_ylabel(r"$k$")
    if image is not None:
        cbar = fig.colorbar(image, ax=axes, location="right", shrink=0.90, pad=0.02)
        cbar.set_label("active-state fraction")
    return save_figure(fig, "fig_local_boundary_scan")


def make_laplacian_symbol() -> list[Path]:
    theta = np.linspace(0.0, np.pi, 500)
    dx = 96.0 / 192.0
    dt = 1.0
    dv = 0.08
    r = dt * dv / dx**2

    symbols = {
        "fd5": 4.0 - 4.0 * np.cos(theta),
        "fd9": (20.0 - 16.0 * np.cos(theta) - 4.0 * np.cos(theta) ** 2) / 6.0,
        "spectral": 2.0 * theta**2,
    }

    fig, axes = plt.subplots(1, 2, figsize=(7.15, 2.35), constrained_layout=True)
    for scheme in SCHEME_ORDER:
        axes[0].plot(
            theta / np.pi,
            symbols[scheme],
            color=SCHEME_COLORS[scheme],
            linewidth=1.3,
            label=SCHEME_LABELS[scheme],
        )
        axes[1].plot(
            theta / np.pi,
            1.0 / (1.0 + r * symbols[scheme]),
            color=SCHEME_COLORS[scheme],
            linewidth=1.3,
            label=SCHEME_LABELS[scheme],
        )

    axes[0].set_xlabel(r"diagonal mode, $\theta/\pi$")
    axes[0].set_ylabel(r"$-\Delta x^2\lambda(\theta,\theta)$")
    axes[0].set_title("diffusion-operator symbol")
    axes[1].set_xlabel(r"diagonal mode, $\theta/\pi$")
    axes[1].set_ylabel(r"implicit damping factor")
    axes[1].set_title(r"$D_v=0.08,\ \Delta t=1,\ \Delta x=0.5$")

    for label, ax in zip(["a", "b"], axes):
        ax.grid(True, alpha=0.20, linewidth=0.5)
        ax.spines[["top", "right"]].set_visible(False)
        add_panel_label(ax, label, outside=True)
    axes[1].legend(loc="upper right", frameon=False)
    return save_figure(fig, "fig_laplacian_symbol")


def make_timestep_sensitivity() -> list[Path]:
    run_dir = RUNS / "timestep_top1_noisy_n192_seeds10"
    summary = pd.read_csv(run_dir / "timestep_summary.csv")

    fig, axes = plt.subplots(1, 2, figsize=(7.15, 2.35), constrained_layout=True)
    for scheme in SCHEME_ORDER:
        part = summary[summary["scheme"] == scheme].sort_values("dt")
        axes[0].errorbar(
            part["dt"],
            part["active_fraction"],
            yerr=wilson_yerr(part),
            marker="o",
            markersize=4,
            linewidth=1.2,
            capsize=2,
            elinewidth=0.7,
            color=SCHEME_COLORS[scheme],
            label=SCHEME_LABELS[scheme],
        )
        axes[1].plot(
            part["dt"],
            part["mean_activity"],
            marker="o",
            markersize=4,
            linewidth=1.2,
            color=SCHEME_COLORS[scheme],
            label=SCHEME_LABELS[scheme],
        )

    axes[0].set_ylabel("active-state fraction")
    axes[0].set_ylim(-0.03, 1.03)
    axes[1].set_ylabel(r"mean $\mathrm{std}(v)$")
    axes[1].set_ylim(-0.003, max(summary["mean_activity"]) * 1.15)
    for label, ax in zip(["a", "b"], axes):
        ax.set_xlabel(r"$\Delta t$")
        ax.set_xticks([0.5, 1.0, 2.0])
        ax.grid(True, alpha=0.20, linewidth=0.5)
        ax.spines[["top", "right"]].set_visible(False)
        add_panel_label(ax, label, outside=True)
    axes[1].legend(loc="upper right", frameon=False)
    return save_figure(fig, "fig_timestep_sensitivity")


def make_filter_sensitivity() -> list[Path]:
    run_dir = RUNS / "filter_sensitivity_noisy_n192_seeds20"
    summary = pd.read_csv(run_dir / "filter_summary.csv")

    fig, axes = plt.subplots(1, 2, figsize=(7.15, 2.35), constrained_layout=True)
    for scheme in SCHEME_ORDER:
        part = summary[summary["scheme"] == scheme].sort_values("initial_filter_sigma")
        axes[0].errorbar(
            part["initial_filter_sigma"],
            part["active_fraction"],
            yerr=wilson_yerr(part),
            marker="o",
            markersize=4,
            linewidth=1.2,
            capsize=2,
            elinewidth=0.7,
            color=SCHEME_COLORS[scheme],
            label=SCHEME_LABELS[scheme],
        )
        axes[1].plot(
            part["initial_filter_sigma"],
            part["mean_activity"],
            marker="o",
            markersize=4,
            linewidth=1.2,
            color=SCHEME_COLORS[scheme],
            label=SCHEME_LABELS[scheme],
        )

    axes[0].set_ylabel("active-state fraction")
    axes[0].set_ylim(-0.03, 1.03)
    axes[1].set_ylabel(r"mean $\mathrm{std}(v)$")
    axes[1].set_ylim(-0.003, max(summary["mean_activity"]) * 1.15)
    for label, ax in zip(["a", "b"], axes):
        ax.set_xlabel("initial filter width, grid cells")
        ax.set_xticks(sorted(summary["initial_filter_sigma"].unique()))
        ax.grid(True, alpha=0.20, linewidth=0.5)
        ax.spines[["top", "right"]].set_visible(False)
        add_panel_label(ax, label, outside=True)
    axes[1].legend(loc="upper right", frameon=False)
    return save_figure(fig, "fig_filter_sensitivity")


def make_classifier_robustness() -> list[Path]:
    run_dir = RUNS / "basin_top1_noisy_n192_seeds60"
    df = pd.read_csv(run_dir / "metrics.csv")
    thresholds = np.array([1.0e-8, 1.0e-5, 1.0e-3, 1.0e-2, 3.0e-2, 5.0e-2])
    rows = []
    for threshold in thresholds:
        for scheme in SCHEME_ORDER:
            values = df[df["scheme"] == scheme]["v_std"].to_numpy()
            rows.append(
                {
                    "threshold": threshold,
                    "scheme": scheme,
                    "active_fraction": float(np.mean(values > threshold)),
                    "active_count": int(np.sum(values > threshold)),
                    "trials": int(values.size),
                }
            )
    summary = pd.DataFrame(rows)
    summary.to_csv(run_dir / "threshold_robustness.csv", index=False)

    fig, ax = plt.subplots(1, 1, figsize=(3.45, 2.45), constrained_layout=True)
    for scheme in SCHEME_ORDER:
        part = summary[summary["scheme"] == scheme]
        ax.plot(
            part["threshold"],
            part["active_fraction"],
            marker="o",
            markersize=3.5,
            linewidth=1.2,
            color=SCHEME_COLORS[scheme],
            label=SCHEME_LABELS[scheme],
        )
    ax.set_xscale("log")
    ax.set_ylim(-0.03, 1.03)
    ax.set_xlabel(r"activity threshold on $\mathrm{std}(v)$")
    ax.set_ylabel("active-state fraction")
    ax.grid(True, alpha=0.20, linewidth=0.5)
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(loc="lower left", frameon=False)
    add_panel_label(ax, "a", outside=True)
    return save_figure(fig, "fig_classifier_robustness")


def make_brusselator_control() -> list[Path]:
    run_dir = RUNS / "brusselator_onset_pilot"
    summary = pd.read_csv(run_dir / "summary.csv")

    fig, axes = plt.subplots(1, 2, figsize=(7.15, 2.35), constrained_layout=True)
    for scheme in SCHEME_ORDER:
        part = summary[summary["scheme"] == scheme].sort_values("b")
        axes[0].plot(
            part["b"],
            part["active_fraction"],
            marker="o",
            markersize=3.5,
            linewidth=1.1,
            color=SCHEME_COLORS[scheme],
            label=SCHEME_LABELS[scheme],
        )
        axes[1].plot(
            part["b"],
            part["mean_activity"],
            marker="o",
            markersize=3.5,
            linewidth=1.1,
            color=SCHEME_COLORS[scheme],
            label=SCHEME_LABELS[scheme],
        )

    axes[0].set_ylabel("active-state fraction")
    axes[0].set_ylim(-0.03, 1.03)
    axes[1].set_ylabel(r"mean $\mathrm{std}(v)$")
    axes[1].set_ylim(-0.01, max(summary["mean_activity"]) * 1.15)
    for label, ax in zip(["a", "b"], axes):
        ax.set_xlabel(r"Brusselator parameter $B$")
        ax.grid(True, alpha=0.20, linewidth=0.5)
        ax.spines[["top", "right"]].set_visible(False)
        add_panel_label(ax, label, outside=True)
    axes[1].legend(loc="lower right", frameon=False)
    return save_figure(fig, "fig_brusselator_control")


def main() -> int:
    set_style()
    paths = []
    paths.extend(make_boundary_fields())
    paths.extend(make_laplacian_symbol())
    paths.extend(make_timestep_sensitivity())
    paths.extend(make_filter_sensitivity())
    paths.extend(make_classifier_robustness())
    paths.extend(make_brusselator_control())
    paths.extend(make_pilot_maps())
    paths.extend(make_local_boundary_scan())
    paths.extend(make_basin_probability())
    paths.extend(make_basin_probability_main())
    paths.extend(make_refinement_summary())
    for path in paths:
        print(path)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
