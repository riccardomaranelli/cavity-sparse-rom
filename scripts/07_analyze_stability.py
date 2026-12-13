from __future__ import annotations

"""Post-process the multi-shift FEM stability calculations.

The script deliberately separates three operations that are often conflated:
1. duplicate removal between overlapping shift-and-invert windows;
2. tracking one CFD branch across Reynolds by modal continuity;
3. associating reconstructed-base-flow modes to the CFD mode by a complex,
   phase-invariant, FEM-mass-weighted correlation.
"""

import sys
from functools import lru_cache
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import scipy.sparse as sp


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from cavity_sparse.io import load_ff_matrix, load_ff_vector  # noqa: E402

RAW_PATH = ROOT / "results/tables/stability_multishift_raw.csv"
TABLE_DIR = ROOT / "results/tables"
FIG_DIR = ROOT / "results/figures"
MODE_DIR = ROOT / "results/stability/modes"
FIG_DIR.mkdir(parents=True, exist_ok=True)

m2 = load_ff_matrix(ROOT / "data/processed/operators/mass_p2.ffmat")
MASS = sp.block_diag((m2, m2), format="csr")
FREE_STREAM = load_ff_vector(ROOT / "data/processed/operators/y_p2.txt") > 0.2
MAX_FREE_STREAM_ENERGY = 0.1


@lru_cache(maxsize=None)
def load_mode(method: str, reynolds: int, shift_id: int, eigen_index: int) -> np.ndarray:
    prefix = MODE_DIR / f"{method}_Re_{reynolds}_s{shift_id}_m{eigen_index}"
    u = load_ff_vector(f"{prefix}_ur.txt") + 1j * load_ff_vector(f"{prefix}_ui.txt")
    v = load_ff_vector(f"{prefix}_vr.txt") + 1j * load_ff_vector(f"{prefix}_vi.txt")
    return np.concatenate((u, v))


def row_mode(row: pd.Series) -> np.ndarray:
    return load_mode(str(row.method), int(row.reynolds), int(row.shift_id), int(row.eigen_index))


def correlation(left: np.ndarray, right: np.ndarray) -> float:
    """Absolute complex MAC-like correlation in the velocity mass product."""
    numerator = abs(np.vdot(left, MASS @ right))
    denominator = np.sqrt(abs(np.vdot(left, MASS @ left)) * abs(np.vdot(right, MASS @ right)))
    return float(numerator / max(denominator, 1e-300))


def free_stream_energy(mode: np.ndarray) -> float:
    """Fraction of the modal kinetic energy at y > 0.2 (lumped on the P2 nodes)."""
    density = np.real(np.conj(mode) * (MASS @ mode)).reshape(2, -1).sum(axis=0)
    return float(density[FREE_STREAM].sum() / density.sum())


def deduplicate_group(group: pd.DataFrame) -> list[dict]:
    """Merge the same eigenpair returned by both shift windows.

    A merge requires agreement in the complex eigenvalue *and* modal shape.
    The representative with the smallest explicit residual is retained.
    """
    clusters: list[list[pd.Series]] = []
    ordered = group.sort_values(["growth_rate", "frequency"], ascending=[False, True])
    for _, candidate in ordered.iterrows():
        lam = complex(candidate.growth_rate, candidate.frequency)
        matched = False
        for cluster in clusters:
            representative = min(cluster, key=lambda row: row.eigen_residual_relative)
            lam_ref = complex(representative.growth_rate, representative.frequency)
            eig_close = abs(lam - lam_ref) <= 5e-4 * max(1.0, abs(lam_ref))
            if eig_close and correlation(row_mode(candidate), row_mode(representative)) >= 0.98:
                cluster.append(candidate)
                matched = True
                break
        if not matched:
            clusters.append([candidate])

    output: list[dict] = []
    for unique_index, cluster in enumerate(clusters):
        representative = min(cluster, key=lambda row: row.eigen_residual_relative)
        record = representative.to_dict()
        record.update(
            unique_index=unique_index,
            duplicate_count=len(cluster),
            observed_shift_ids=";".join(str(int(row.shift_id)) for row in cluster),
            max_within_cluster_eigen_spread=max(
                abs(complex(row.growth_rate, row.frequency) -
                    complex(representative.growth_rate, representative.frequency))
                for row in cluster
            ),
        )
        output.append(record)
    return output


def track_cfd_branch(unique: pd.DataFrame) -> pd.DataFrame:
    records: list[dict] = []
    previous_row: pd.Series | None = None
    previous_mode: np.ndarray | None = None
    for reynolds in sorted(unique.loc[unique.method == "cfd", "reynolds"].unique()):
        candidates = unique[(unique.method == "cfd") & (unique.reynolds == reynolds) &
                            (unique.frequency > 0)].copy()
        # Spurious modes living in the free stream and near the inlet depend on the mesh and can
        # be more amplified than the cavity modes. Shear-layer modes carry almost no energy there.
        candidates = candidates[[free_stream_energy(row_mode(row)) < MAX_FREE_STREAM_ENERGY
                                 for _, row in candidates.iterrows()]]
        if candidates.empty:
            raise RuntimeError(f"No cavity mode among the CFD eigenpairs at Re={reynolds}")
        local_dominant = candidates.loc[candidates.growth_rate.idxmax()]
        if previous_row is None:
            selected = local_dominant
            corr_previous = np.nan
            rule = "initial_max_growth_in_union_window"
        else:
            scored = []
            for _, candidate in candidates.iterrows():
                corr = correlation(previous_mode, row_mode(candidate))
                frequency_jump = abs(candidate.frequency - previous_row.frequency)
                # Correlation is primary; the small penalty only breaks near ties.
                score = corr - 0.02 * frequency_jump / max(abs(previous_row.frequency), 1.0)
                scored.append((score, corr, candidate))
            _, corr_previous, selected = max(scored, key=lambda item: item[0])
            rule = "max_modal_continuity_with_frequency_tiebreak"
        mode = row_mode(selected)
        records.append({
            **selected.to_dict(),
            "reference_kind": "independent_confirmation" if int(reynolds) in (2750, 10750) else "old_test",
            "tracking_rule": rule,
            "correlation_with_previous_cfd": corr_previous,
            "is_local_dominant": bool(int(selected.unique_index) == int(local_dominant.unique_index)),
            "local_dominant_growth": float(local_dominant.growth_rate),
            "local_dominant_frequency": float(local_dominant.frequency),
        })
        previous_row, previous_mode = selected, mode
    return pd.DataFrame(records)


def associate_reconstructions(unique: pd.DataFrame, cfd_branch: pd.DataFrame) -> pd.DataFrame:
    records: list[dict] = []
    for _, cfd in cfd_branch.iterrows():
        records.append({
            "reynolds": int(cfd.reynolds), "scenario": "reference", "method": "cfd",
            "reference_kind": cfd.reference_kind, "growth_rate": cfd.growth_rate,
            "frequency": cfd.frequency, "growth_error": 0.0, "frequency_error": 0.0,
            "mode_correlation_with_cfd": 1.0, "association_failed": False,
            "stability_class_cfd": "unstable" if cfd.growth_rate > 1e-3 else "stable" if cfd.growth_rate < -1e-3 else "neutral",
            "stability_class_prediction": "unstable" if cfd.growth_rate > 1e-3 else "stable" if cfd.growth_rate < -1e-3 else "neutral",
            "classification_agrees": True, "eigen_residual_relative": cfd.eigen_residual_relative,
            "shift_id": int(cfd.shift_id), "eigen_index": int(cfd.eigen_index),
        })
        cfd_mode = row_mode(cfd)
        subsets = unique[(unique.reynolds == cfd.reynolds) & (unique.method != "cfd")]
        for (scenario, method), candidates in subsets.groupby(["scenario", "method"]):
            local = candidates[np.abs(candidates.frequency - cfd.frequency) <= 4.0]
            failed = local.empty
            if failed:
                local = candidates
            scored = [(correlation(cfd_mode, row_mode(candidate)), candidate)
                      for _, candidate in local.iterrows()]
            corr, selected = max(scored, key=lambda item: item[0])
            cfd_class = "unstable" if cfd.growth_rate > 1e-3 else "stable" if cfd.growth_rate < -1e-3 else "neutral"
            pred_class = "unstable" if selected.growth_rate > 1e-3 else "stable" if selected.growth_rate < -1e-3 else "neutral"
            records.append({
                "reynolds": int(cfd.reynolds), "scenario": scenario, "method": method,
                "reference_kind": cfd.reference_kind, "growth_rate": selected.growth_rate,
                "frequency": selected.frequency, "growth_error": selected.growth_rate-cfd.growth_rate,
                "frequency_error": selected.frequency-cfd.frequency,
                "mode_correlation_with_cfd": corr, "association_failed": failed,
                "stability_class_cfd": cfd_class, "stability_class_prediction": pred_class,
                "classification_agrees": cfd_class == pred_class,
                "eigen_residual_relative": selected.eigen_residual_relative,
                "shift_id": int(selected.shift_id), "eigen_index": int(selected.eigen_index),
            })
    return pd.DataFrame(records)


def plot_results(unique: pd.DataFrame, tracked: pd.DataFrame) -> None:
    palette = {"cfd": "black", "gappy_mod": "#D55E00", "attbeta0_mod": "#0072B2",
               "attgrad_mod": "#009E73", "gappy_stress": "#E69F00",
               "attbeta0_stress": "#56B4E9", "attgrad_stress": "#CC79A7"}
    fig, axes = plt.subplots(2, 4, figsize=(15.5, 7.4), sharex=False, sharey=False)
    for ax, reynolds in zip(axes.ravel(), sorted(unique.reynolds.unique())):
        subset = unique[unique.reynolds == reynolds]
        for method, group in subset.groupby("method"):
            ax.scatter(group.frequency, group.growth_rate, s=21, alpha=.72,
                       color=palette.get(method, "0.5"), label=method)
        ax.axhline(0, color="0.25", lw=.7)
        ax.set_title(f"Re = {int(reynolds)}")
        ax.set_xlabel(r"frequency $\omega_i$")
        ax.set_ylabel(r"growth $\omega_r$")
    legend_items = {}
    for ax in axes.ravel():
        for handle, label in zip(*ax.get_legend_handles_labels()):
            legend_items.setdefault(label, handle)
    fig.legend(legend_items.values(), legend_items.keys(), ncol=4, loc="lower center", fontsize=8)
    fig.suptitle("FEM spectra: deduplicated union of the two shift-and-invert windows")
    fig.tight_layout(rect=(0, .07, 1, .96))
    for suffix in ("png", "svg", "pdf"):
        fig.savefig(FIG_DIR / f"stability_spectra_multishift.{suffix}", dpi=240)
    plt.close(fig)

    fig, axes = plt.subplots(1, 3, figsize=(15, 4.2))
    for (method, scenario), group in tracked.groupby(["method", "scenario"], sort=False):
        label = "CFD" if method == "cfd" else f"{method} / {scenario}"
        group = group.sort_values("reynolds")
        kwargs = {"marker": "o", "ms": 4, "lw": 1.2, "label": label,
                  "color": palette.get(method, None)}
        # Do not connect one- or two-point subsets: a segment would suggest a
        # resolved Reynolds trend where only representative points exist.
        if len(group) >= 3:
            axes[0].plot(group.reynolds, group.growth_rate, **kwargs)
            axes[1].plot(group.reynolds, group.frequency, **kwargs)
            axes[2].plot(group.reynolds, group.mode_correlation_with_cfd, **kwargs)
        else:
            scatter_kwargs = {"s": 28, "label": label, "color": palette.get(method, None)}
            axes[0].scatter(group.reynolds, group.growth_rate, **scatter_kwargs)
            axes[1].scatter(group.reynolds, group.frequency, **scatter_kwargs)
            axes[2].scatter(group.reynolds, group.mode_correlation_with_cfd, **scatter_kwargs)
    axes[0].axhline(0, color="0.2", lw=.8)
    axes[0].set(xlabel="Re", ylabel="growth rate", title="CFD branch and associated modes")
    axes[1].set(xlabel="Re", ylabel="angular frequency", title="Frequency")
    axes[2].set(xlabel="Re", ylabel="mode correlation", title="Overlap with CFD", ylim=(0, 1.025))
    axes[0].legend(fontsize=7, ncol=2)
    fig.tight_layout()
    for suffix in ("png", "svg", "pdf"):
        fig.savefig(FIG_DIR / f"stability_tracked_branch.{suffix}", dpi=240)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(7.5, 4.3))
    values = unique.eigen_residual_relative.to_numpy()
    ax.hist(np.log10(np.maximum(values, 1e-18)), bins=28, color="#0072B2", alpha=.82)
    ax.set(xlabel=r"$\log_{10}$ explicit relative residual", ylabel="count",
           title="A posteriori check of the FEM eigenpairs")
    fig.tight_layout()
    for suffix in ("png", "svg", "pdf"):
        fig.savefig(FIG_DIR / f"eigenpair_residuals.{suffix}", dpi=240)
    plt.close(fig)


def main() -> None:
    raw = pd.read_csv(RAW_PATH)
    expected_columns = {"reynolds", "method", "scenario", "shift_id", "eigen_index",
                        "growth_rate", "frequency", "eigen_residual_relative"}
    missing = expected_columns.difference(raw.columns)
    if missing:
        raise ValueError(f"Missing raw columns: {sorted(missing)}")
    group_columns = ["reynolds", "method", "scenario"]
    unique_records: list[dict] = []
    for _, group in raw.groupby(group_columns, sort=False):
        unique_records.extend(deduplicate_group(group))
    unique = pd.DataFrame(unique_records).sort_values(group_columns + ["growth_rate"], ascending=[True, True, True, False])
    unique.to_csv(TABLE_DIR / "stability_unique_spectrum.csv", index=False)

    cfd_branch = track_cfd_branch(unique)
    cfd_branch.to_csv(TABLE_DIR / "stability_cfd_branch.csv", index=False)
    tracked = associate_reconstructions(unique, cfd_branch)
    tracked.to_csv(TABLE_DIR / "stability_tracked_branches.csv", index=False)

    comparison = tracked[tracked.method != "cfd"].copy()
    summary = comparison.groupby(["scenario", "method"]).agg(
        n=("reynolds", "size"),
        mean_abs_growth_error=("growth_error", lambda x: float(np.mean(np.abs(x)))),
        max_abs_growth_error=("growth_error", lambda x: float(np.max(np.abs(x)))),
        mean_abs_frequency_error=("frequency_error", lambda x: float(np.mean(np.abs(x)))),
        min_mode_correlation=("mode_correlation_with_cfd", "min"),
        mean_mode_correlation=("mode_correlation_with_cfd", "mean"),
        classification_accuracy=("classification_agrees", "mean"),
        association_failures=("association_failed", "sum"),
        max_explicit_eigen_residual=("eigen_residual_relative", "max"),
    ).reset_index()
    summary.to_csv(TABLE_DIR / "stability_errors_summary.csv", index=False)
    plot_results(unique, tracked)
    print(f"raw rows={len(raw)}, unique eigenpairs={len(unique)}, tracked rows={len(tracked)}")
    print(f"maximum explicit relative residual={raw.eigen_residual_relative.max():.3e}")
    print(summary.to_string(index=False))


if __name__ == "__main__":
    main()
