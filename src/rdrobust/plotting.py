from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

CLASS_ORDER = ["homogeneous", "spot_like", "stripe_like", "mixed", "unstable"]
CLASS_COLORS = {
    "homogeneous": "#f5f5f5",
    "spot_like": "#4477aa",
    "stripe_like": "#cc6677",
    "mixed": "#228833",
    "unstable": "#222222",
}


def _schemes(df: pd.DataFrame) -> list[str]:
    return list(dict.fromkeys(df["scheme"].tolist()))


def _pivot_mean(df: pd.DataFrame, scheme: str, value: str) -> pd.DataFrame:
    part = df[df["scheme"] == scheme]
    return part.pivot_table(index="kill", columns="feed", values=value, aggfunc="mean")


def plot_activity_heatmaps(df: pd.DataFrame, out_dir: Path) -> Path:
    schemes = _schemes(df)
    vmax = float(df["v_std"].quantile(0.98))
    vmax = max(vmax, 1.0e-3)

    fig, axes = plt.subplots(1, len(schemes), figsize=(4.5 * len(schemes), 3.8), constrained_layout=True)
    if len(schemes) == 1:
        axes = [axes]

    image = None
    for ax, scheme in zip(axes, schemes):
        pivot = _pivot_mean(df, scheme, "v_std").sort_index().sort_index(axis=1)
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
        )
        ax.set_title(scheme)
        ax.set_xlabel("feed F")
        ax.set_ylabel("kill k")

    if image is not None:
        fig.colorbar(image, ax=axes, label="std(v)")

    path = out_dir / "activity_heatmaps.png"
    fig.savefig(path, dpi=220)
    plt.close(fig)
    return path


def plot_classification_maps(df: pd.DataFrame, out_dir: Path) -> Path:
    schemes = _schemes(df)
    class_to_int = {name: idx for idx, name in enumerate(CLASS_ORDER)}

    fig, axes = plt.subplots(1, len(schemes), figsize=(4.5 * len(schemes), 3.8), constrained_layout=True)
    if len(schemes) == 1:
        axes = [axes]

    cmap = plt.matplotlib.colors.ListedColormap([CLASS_COLORS[name] for name in CLASS_ORDER])
    bounds = np.arange(-0.5, len(CLASS_ORDER) + 0.5, 1.0)
    norm = plt.matplotlib.colors.BoundaryNorm(bounds, cmap.N)

    image = None
    for ax, scheme in zip(axes, schemes):
        part = df[df["scheme"] == scheme].copy()
        part["class_id"] = part["pattern_class"].map(class_to_int)
        pivot = part.pivot_table(index="kill", columns="feed", values="class_id", aggfunc=lambda x: x.mode().iloc[0])
        pivot = pivot.sort_index().sort_index(axis=1)
        image = ax.imshow(
            pivot.values,
            origin="lower",
            aspect="auto",
            interpolation="nearest",
            cmap=cmap,
            norm=norm,
            extent=[
                float(pivot.columns.min()),
                float(pivot.columns.max()),
                float(pivot.index.min()),
                float(pivot.index.max()),
            ],
        )
        ax.set_title(scheme)
        ax.set_xlabel("feed F")
        ax.set_ylabel("kill k")

    if image is not None:
        cbar = fig.colorbar(image, ax=axes, ticks=range(len(CLASS_ORDER)))
        cbar.ax.set_yticklabels(CLASS_ORDER)

    path = out_dir / "classification_maps.png"
    fig.savefig(path, dpi=220)
    plt.close(fig)
    return path


def disagreement_table(df: pd.DataFrame) -> pd.DataFrame:
    rows = []
    group_cols = [col for col in ["n", "domain_size", "feed", "kill", "seed"] if col in df.columns]
    for key, group in df.groupby(group_cols):
        if not isinstance(key, tuple):
            key = (key,)
        row = dict(zip(group_cols, key))
        row.update(
            {
                "unique_classes": group["pattern_class"].nunique(),
                "activity_spread": float(group["v_std"].max() - group["v_std"].min()),
                "schemes": ",".join(group["scheme"].astype(str)),
                "classes": ",".join(group["pattern_class"].astype(str)),
            }
        )
        rows.append(row)
    return pd.DataFrame(rows)


def plot_scheme_disagreement(df: pd.DataFrame, out_dir: Path) -> Path:
    disagree = disagreement_table(df)
    disagree.to_csv(out_dir / "scheme_disagreement.csv", index=False)

    class_pivot = disagree.pivot_table(index="kill", columns="feed", values="unique_classes", aggfunc="max")
    spread_pivot = disagree.pivot_table(index="kill", columns="feed", values="activity_spread", aggfunc="mean")
    class_pivot = class_pivot.sort_index().sort_index(axis=1)
    spread_pivot = spread_pivot.sort_index().sort_index(axis=1)

    fig, axes = plt.subplots(1, 2, figsize=(9.0, 3.8), constrained_layout=True)
    im0 = axes[0].imshow(
        class_pivot.values,
        origin="lower",
        aspect="auto",
        interpolation="nearest",
        vmin=1,
        vmax=max(3, int(class_pivot.values.max())),
        extent=[
            float(class_pivot.columns.min()),
            float(class_pivot.columns.max()),
            float(class_pivot.index.min()),
            float(class_pivot.index.max()),
        ],
    )
    axes[0].set_title("classification disagreement")
    axes[0].set_xlabel("feed F")
    axes[0].set_ylabel("kill k")
    fig.colorbar(im0, ax=axes[0], label="unique classes")

    im1 = axes[1].imshow(
        spread_pivot.values,
        origin="lower",
        aspect="auto",
        interpolation="nearest",
        extent=[
            float(spread_pivot.columns.min()),
            float(spread_pivot.columns.max()),
            float(spread_pivot.index.min()),
            float(spread_pivot.index.max()),
        ],
    )
    axes[1].set_title("activity spread")
    axes[1].set_xlabel("feed F")
    axes[1].set_ylabel("kill k")
    fig.colorbar(im1, ax=axes[1], label="max std(v) - min std(v)")

    path = out_dir / "scheme_disagreement.png"
    fig.savefig(path, dpi=220)
    plt.close(fig)
    return path


def plot_sample_fields(df: pd.DataFrame, out_dir: Path, max_points: int = 4) -> Path | None:
    fields_path = out_dir / "final_v.npz"
    if not fields_path.exists():
        return None

    disagree = disagreement_table(df).sort_values(["unique_classes", "activity_spread"], ascending=False)
    disagree = disagree.head(max_points)
    if disagree.empty:
        return None

    fields = np.load(fields_path)
    schemes = _schemes(df)

    fig, axes = plt.subplots(
        len(disagree),
        len(schemes),
        figsize=(3.0 * len(schemes), 3.0 * len(disagree)),
        squeeze=False,
        constrained_layout=True,
    )

    for row_idx, row in enumerate(disagree.itertuples(index=False)):
        point = df[
            (np.isclose(df["feed"], row.feed))
            & (np.isclose(df["kill"], row.kill))
            & (df["seed"] == row.seed)
        ]
        row_fields = {}
        for scheme in schemes:
            match = point[point["scheme"] == scheme]
            if not match.empty:
                row_fields[scheme] = fields[match.iloc[0]["field_key"]]

        if row_fields:
            row_min = min(float(np.min(values)) for values in row_fields.values())
            row_max = max(float(np.max(values)) for values in row_fields.values())
            if np.isclose(row_min, row_max):
                delta = max(abs(row_min), 1.0) * 1.0e-6
                row_min -= delta
                row_max += delta
        else:
            row_min, row_max = 0.0, 1.0

        for col_idx, scheme in enumerate(schemes):
            ax = axes[row_idx, col_idx]
            if scheme not in row_fields:
                ax.axis("off")
                continue
            image = ax.imshow(
                row_fields[scheme],
                cmap="magma",
                interpolation="nearest",
                vmin=row_min,
                vmax=row_max,
            )
            ax.set_title(f"{scheme}\nF={row.feed:.4f}, k={row.kill:.4f}")
            ax.set_xticks([])
            ax.set_yticks([])
            fig.colorbar(image, ax=ax, fraction=0.046, pad=0.04)

    path = out_dir / "sample_fields.png"
    fig.savefig(path, dpi=220)
    plt.close(fig)
    return path


def write_all_plots(df: pd.DataFrame, out_dir: Path) -> list[Path]:
    paths = [
        plot_activity_heatmaps(df, out_dir),
        plot_classification_maps(df, out_dir),
        plot_scheme_disagreement(df, out_dir),
    ]
    sample_path = plot_sample_fields(df, out_dir)
    if sample_path is not None:
        paths.append(sample_path)
    return paths
