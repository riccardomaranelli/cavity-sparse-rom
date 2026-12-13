from __future__ import annotations

import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
import numpy as np
import pandas as pd
from matplotlib.tri import Triangulation
from scipy.spatial import cKDTree


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from cavity_sparse.io import load_ff_vector, load_mesh  # noqa: E402

OUT = ROOT / "results/figures"
OUT.mkdir(parents=True, exist_ok=True)


def save_all(fig: plt.Figure, stem: str) -> None:
    for suffix in ("png", "svg", "pdf"):
        fig.savefig(OUT / f"{stem}.{suffix}", dpi=240, bbox_inches="tight")
    plt.close(fig)


def beta_study() -> None:
    validation = pd.read_csv(ROOT / "results/tables/gradient_loss_validation.csv")
    histories = {}
    for beta, seed in zip(validation.beta, validation.seed):
        token = str(float(beta)).replace(".", "p")
        histories[beta] = pd.read_csv(ROOT / f"results/tables/history_beta_{token}_seed_{int(seed)}.csv")
    fig, axes = plt.subplots(1, 3, figsize=(14.2, 4.1))
    for beta, history in histories.items():
        axes[0].semilogy(history.epoch, history.train_total, label=fr"$\beta={beta:g}$ train")
        axes[0].semilogy(history.epoch, history.validation_total, ls="--", label=fr"$\beta={beta:g}$ val")
    axes[0].set(xlabel="epoch", ylabel="normalised loss", title="Training and early stopping")
    axes[0].legend(fontsize=7, ncol=2)
    x = np.arange(len(validation)); labels = [f"{v:g}" for v in validation.beta]
    axes[1].bar(x-.18, validation.validation_velocity_error, width=.36, label="velocity")
    axes[1].bar(x+.18, validation.validation_gradient_error, width=.36, label="gradient")
    axes[1].set_xticks(x, labels); axes[1].set(xlabel=r"weight $\beta$", ylabel="mean relative error",
                                              title="Validation errors")
    axes[1].legend(fontsize=8)
    axes[2].plot(validation.beta, validation.training_seconds, "o-", color="#D55E00")
    axes[2].set_xscale("symlog", linthresh=.005)
    axes[2].set(xlabel=r"weight $\beta$", ylabel="training time [s]", title="Measured cost (CPU)")
    axes[2].grid(alpha=.25)
    fig.tight_layout(); save_all(fig, "gradient_loss_beta_study")


def sensors_and_fields() -> None:
    dataset = np.load(ROOT / "data/processed/dataset.npz")
    observations = np.load(ROOT / "data/processed/observations_test.npz")
    x, y = dataset["x_p2"], dataset["y_p2"]
    table = pd.read_csv(ROOT / "results/tables/explicit_stability_scenarios.csv")
    re = 6500
    scenarios = ["S32_noise1_uniform_drop0", "S16_noise5_shear_excluded_drop25"]
    fig, axes = plt.subplots(1, 2, figsize=(11.2, 4.1), sharex=True, sharey=True)
    for ax, scenario in zip(axes, scenarios):
        row = table[(table.reynolds == re) & (table.scenario == scenario)].iloc[0]
        sample = int(row.sample_id)
        idx = observations["sensor_indices"][sample, observations["mask"][sample]].astype(int)
        ax.scatter(x, y, s=.12, color="0.82", rasterized=True)
        ax.add_patch(Rectangle((0, -.12), 1, .24, color="#E69F00", alpha=.2, lw=0))
        ax.scatter(x[idx], y[idx], s=34, facecolor="#D55E00", edgecolor="white", linewidth=.4)
        ax.set_aspect("equal"); ax.set(xlabel="x", ylabel="y",
                                      title=f"{scenario}\n{len(idx)} observed sensors")
    fig.suptitle("Sensor layouts used in the stability comparison (Re=6500); shaded: shear-layer box")
    fig.tight_layout(); save_all(fig, "explicit_scenario_sensor_maps")

    def field(tag: str) -> np.ndarray:
        prefix = ROOT / f"data/predictions/{tag}_Re_{re}"
        return np.concatenate((load_ff_vector(f"{prefix}_u.txt"), load_ff_vector(f"{prefix}_v.txt")))

    n = len(x); truth = field("cfd")
    columns = [("CFD", truth),
               (r"attention $\beta=0$", field("attbeta0_S32_noise1_uniform_drop0")),
               ("attention, gradient loss", field("attgrad_S32_noise1_uniform_drop0"))]
    max_speed = max(np.hypot(value[:n], value[n:]).max() for _, value in columns)
    max_error = max(np.hypot(value[:n]-truth[:n], value[n:]-truth[n:]).max() for _, value in columns[1:])
    fig, axes = plt.subplots(2, 3, figsize=(12.8, 6.8), sharex=True, sharey=True)
    for col, (label, value) in enumerate(columns):
        speed = np.hypot(value[:n], value[n:])
        artist_speed = axes[0, col].scatter(x, y, c=speed, s=.22, cmap="viridis", vmin=0, vmax=max_speed, rasterized=True)
        axes[0, col].set_title(label)
        error = np.hypot(value[:n]-truth[:n], value[n:]-truth[n:])
        artist_error = axes[1, col].scatter(x, y, c=error, s=.22, cmap="magma", vmin=0, vmax=max_error, rasterized=True)
        for ax in axes[:, col]: ax.set_aspect("equal"); ax.set_xlabel("x")
    axes[0, 0].set_ylabel("y"); axes[1, 0].set_ylabel("y")
    axes[0, 0].text(-.2, .5, r"$|U|$", transform=axes[0, 0].transAxes, rotation=90, va="center")
    axes[1, 0].text(-.2, .5, r"$|\widehat U-U|$", transform=axes[1, 0].transAxes, rotation=90, va="center")
    fig.colorbar(artist_speed, ax=axes[0], shrink=.72, label=r"$|U|$")
    fig.colorbar(artist_error, ax=axes[1], shrink=.72, label="pointwise error")
    fig.suptitle("Moderate scenario, Re=6500: common scale within each row")
    fig.tight_layout(rect=(0, 0, .94, .95)); save_all(fig, "controlled_loss_fields")


def overview() -> None:
    """One-page summary, also used in the README (docs/overview.png)."""
    re, scenario = 6500, "S32_noise1_uniform_drop0"
    dataset = np.load(ROOT / "data/processed/dataset.npz")
    observations = np.load(ROOT / "data/processed/observations_test.npz")
    x, y = dataset["x_p2"], dataset["y_p2"]
    mesh = load_mesh(ROOT / "data/raw/cfd/mesh_Re_14000.msh")
    _, vertex = cKDTree(np.column_stack((x, y))).query(mesh.vertices)  # P2 node of each vertex
    triangulation = Triangulation(mesh.vertices[:, 0], mesh.vertices[:, 1], mesh.triangles)

    def components(tag: str) -> np.ndarray:
        return np.array([load_ff_vector(ROOT / f"data/predictions/{tag}_Re_{re}_{c}.txt") for c in "uv"])

    truth, rebuilt = components("cfd"), components(f"attgrad_{scenario}")
    table = pd.read_csv(ROOT / "results/tables/explicit_stability_scenarios.csv")
    sample = int(table[(table.reynolds == re) & (table.scenario == scenario)].iloc[0].sample_id)
    sensors = observations["sensor_indices"][sample, observations["mask"][sample]].astype(int)

    fig, axes = plt.subplots(2, 2, figsize=(11, 6.6), layout="constrained")
    top = np.hypot(*truth).max()
    for ax, value, title, cmap, limit in [
            (axes[0, 0], np.hypot(*truth), f"CFD base flow, Re = {re}, and {len(sensors)} sensors", "viridis", top),
            (axes[0, 1], np.hypot(*rebuilt), "Reconstruction (self-attention)", "viridis", top),
            (axes[1, 0], np.hypot(*(rebuilt-truth)), "Pointwise error", "magma", None)]:
        artist = ax.tripcolor(triangulation, value[vertex], shading="gouraud", cmap=cmap, vmin=0, vmax=limit,
                              rasterized=True)
        ax.set(aspect="equal", xlabel="$x$", ylabel="$y$", title=title)
        fig.colorbar(artist, ax=ax, shrink=.75, label="$|U|$" if limit else r"$|\widehat U-U|$")
    axes[0, 0].scatter(x[sensors], y[sensors], s=22, color="#D55E00", edgecolor="white", linewidth=.6)

    tracked = pd.read_csv(ROOT / "results/tables/stability_tracked_branches.csv")
    tracked = tracked[tracked.scenario.isin(["reference", "moderate"])]
    ax = axes[1, 1]
    for method, label, style in [("cfd", "CFD", dict(color="black", marker="o", ms=8, mfc="none", lw=1.2)),
                                 ("gappy_mod", "gappy POD", dict(color="#D55E00", marker="s", ms=4, ls="none")),
                                 ("attgrad_mod", "self-attention", dict(color="#0072B2", marker="^", ms=5, ls="none"))]:
        group = tracked[tracked.method == method].sort_values("reynolds")
        ax.plot(group.reynolds, group.growth_rate, label=label, **style)
    ax.axhline(0, color="0.6", lw=.8, zorder=0)
    ax.set(xlabel="Re", ylabel="growth rate", title="Growth rate of the tracked cavity mode")
    ax.legend(frameon=False)
    save_all(fig, "overview")


def main() -> None:
    beta_study(); sensors_and_fields(); overview()
    print("Extension figures written as PNG, SVG and PDF")


if __name__ == "__main__":
    main()
