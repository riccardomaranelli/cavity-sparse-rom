from __future__ import annotations

import json
import sys
from pathlib import Path
from time import perf_counter

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import scipy.sparse as sp
import torch


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from cavity_sparse.io import load_ff_matrix  # noqa: E402
from cavity_sparse.models import SparseReconstructor, parameter_count  # noqa: E402
from cavity_sparse.training import predict  # noqa: E402


def observations(split: str) -> dict[str, np.ndarray]:
    data = np.load(ROOT / f"data/processed/observations_{split}.npz")
    return {name: data[name] for name in data.files}


selection = json.loads((ROOT / "models/selection.json").read_text(encoding="utf-8"))
prep = json.loads((ROOT / "models/preprocessing.json").read_text(encoding="utf-8"))
pod = np.load(ROOT / "models/velocity_pod.npz")
test = observations("test")
dataset = np.load(ROOT / "data/processed/dataset.npz")
velocity = dataset["velocity"]
reynolds_all = dataset["reynolds"].astype(int)
reference, modes = pod["reference"], pod["modes"]
coefficient_mean, coefficient_scale = pod["coefficient_mean"], pod["coefficient_scale"]
rank, n_p2 = modes.shape[1], len(reference)//2


def gappy_batched(obs: dict[str, np.ndarray], ridge: float):
    grams, rhs_values, condition, minimum_sv, ranks = [], [], [], [], []
    for sample in range(len(obs["features"])):
        mask = obs["mask"][sample]
        indices = obs["sensor_indices"][sample, mask].astype(int)
        measurement = obs["features"][sample, mask, 2:]*prep["velocity_scale_train_only"]
        design = np.vstack((modes[indices], modes[n_p2+indices]))
        rhs = np.concatenate((measurement[:, 0]-reference[indices],
                              measurement[:, 1]-reference[n_p2+indices]))
        gram = design.T@design
        eigenvalues = np.linalg.eigvalsh(gram)
        singular = np.sqrt(np.maximum(eigenvalues, 0.0))
        tolerance = singular[-1]*max(design.shape)*np.finfo(float).eps
        ranks.append(int((singular > tolerance).sum()))
        minimum_sv.append(float(singular[0]))
        condition.append(float(singular[-1]/singular[0]) if singular[0] > 0 else np.inf)
        grams.append(gram); rhs_values.append(design.T@rhs)
    grams, rhs_values = np.asarray(grams), np.asarray(rhs_values)
    prediction = np.linalg.solve(grams+ridge*np.eye(rank)[None, :, :], rhs_values[..., None])[..., 0]
    return prediction, np.asarray(condition), np.asarray(minimum_sv), np.asarray(ranks)


def load_model(family: str, seed: int) -> SparseReconstructor:
    cfg = selection["selected_models"][family]
    model = SparseReconstructor(rank, cfg["embedding"], cfg["kind"], cfg["heads"], cfg["blocks"])
    model.load_state_dict(torch.load(ROOT / f"models/{family}_seed_{seed}.pt", weights_only=True))
    model.eval()
    return model


# Reduced quadratic forms evaluate physical errors without storing thousands of full fields.
def prepare_error_operator(operator):
    reduced = modes.T @ (operator @ modes)
    base_norm, cross, denominator = [], [], []
    for case in range(len(velocity)):
        projected = reference+modes@pod["coefficients"][case]
        base = projected-velocity[case]
        base_norm.append(float(base @ (operator @ base)))
        cross.append(modes.T @ (operator @ base))
        denominator.append(float(velocity[case] @ (operator @ velocity[case])))
    return reduced, np.asarray(base_norm), np.asarray(cross), np.asarray(denominator)


def relative_from_reduced(predicted, obs, prepared):
    reduced, base_norm, cross, denominator = prepared
    case = obs["case_index"].astype(int)
    delta = predicted-obs["target_coefficients"]
    numerator = base_norm[case]+2*np.einsum("ij,ij->i", delta, cross[case])+np.einsum(
        "bi,ij,bj->b", delta, reduced, delta)
    return np.sqrt(np.maximum(numerator, 0.0)/np.maximum(denominator[case], np.finfo(float).tiny))


def absolute_affine_norm(predicted, operator, offset):
    base = reference-offset
    reduced = modes.T @ (operator @ modes)
    cross = modes.T @ (operator @ base)
    constant = float(base @ (operator @ base))
    values = constant+2*predicted@cross+np.einsum("bi,ij,bj->b", predicted, reduced, predicted)
    return np.sqrt(np.maximum(values, 0.0))


m2 = load_ff_matrix(ROOT / "data/processed/operators/mass_p2.ffmat")
shear2 = load_ff_matrix(ROOT / "data/processed/operators/shear_mass_p2.ffmat")
wall2 = load_ff_matrix(ROOT / "data/processed/operators/wall_region_mass_p2.ffmat")
kxx = load_ff_matrix(ROOT / "data/processed/operators/kxx_p2.ffmat")
kyy = load_ff_matrix(ROOT / "data/processed/operators/kyy_p2.ffmat")
kxy = load_ff_matrix(ROOT / "data/processed/operators/kxy_p2.ffmat")
mass = sp.block_diag((m2, m2), format="csr")
shear_mass = sp.block_diag((shear2, shear2), format="csr")
wall_mass = sp.block_diag((wall2, wall2), format="csr")
gradient = sp.block_diag((kxx+kyy, kxx+kyy), format="csr")
# Dataset vectors use component-block ordering [all u | all v]. A mixed FreeFEM
# P2/P2 matrix uses a different interleaving, so assemble the compatible block
# operator explicitly from scalar-space matrices.
divergence = sp.bmat([[kxx, kxy.T], [kxy, kyy]], format="csr")
inlet = load_ff_matrix(ROOT / "data/processed/operators/inlet_boundary_mass_p2.ffmat")
wall_boundary = load_ff_matrix(ROOT / "data/processed/operators/wall_boundary_mass_p2.ffmat")
symmetry = load_ff_matrix(ROOT / "data/processed/operators/symmetry_boundary_mass_p2.ffmat")
prepared = {"global_error": prepare_error_operator(mass),
            "shear_error": prepare_error_operator(shear_mass),
            "wall_layer_error": prepare_error_operator(wall_mass),
            "gradient_error": prepare_error_operator(gradient)}

prediction_sets = {}
timing_rows = []
begin = perf_counter()
gappy, condition, minimum_sv, matrix_rank = gappy_batched(test, selection["gappy_ridge"])
timing_rows.append({"method": "gappy", "seed": -1,
                    "seconds_per_example": (perf_counter()-begin)/len(gappy)})
prediction_sets[("gappy", -1)] = gappy

for family in ("deepsets", "attention"):
    for seed in selection["final_seeds"]:
        model = load_model(family, seed)
        begin = perf_counter(); standardized = predict(model, test); elapsed = perf_counter()-begin
        prediction_sets[(family, seed)] = standardized*coefficient_scale+coefficient_mean
        timing_rows.append({"method": family, "seed": seed, "seconds_per_example": elapsed/len(test["features"]),
                            "parameters": parameter_count(model)})
pd.DataFrame(timing_rows).to_csv(ROOT / "results/tables/test_inference_timing.csv", index=False)

metadata_names = ["sample_id", "case_index", "reynolds", "requested_sensors", "observed_sensors",
                  "noise_relative", "missing_fraction", "strategy"]
rows = []
zero = np.zeros_like(reference)
inlet_target = np.concatenate((np.ones(n_p2), np.zeros(n_p2)))
for (method, seed), predicted in prediction_sets.items():
    metrics = {name: relative_from_reduced(predicted, test, operator) for name, operator in prepared.items()}
    metrics["divergence_l2"] = absolute_affine_norm(predicted, divergence, zero)
    inlet_block = sp.block_diag((inlet, inlet), format="csr")
    wall_block = sp.block_diag((wall_boundary, wall_boundary), format="csr")
    symmetry_block = sp.block_diag((sp.csr_matrix(symmetry.shape), symmetry), format="csr")
    metrics["inlet_bc_l2"] = absolute_affine_norm(predicted, inlet_block, inlet_target)
    metrics["wall_bc_l2"] = absolute_affine_norm(predicted, wall_block, zero)
    metrics["symmetry_bc_l2"] = absolute_affine_norm(predicted, symmetry_block, zero)
    for sample in range(len(test["features"])):
        row = {name: test[name][sample].item() if hasattr(test[name][sample], "item") else test[name][sample]
               for name in metadata_names}
        row.update({"method": method, "seed": int(seed),
                    **{name: float(values[sample]) for name, values in metrics.items()}})
        if method == "gappy":
            row.update({"condition_number": condition[sample], "minimum_singular_value": minimum_sv[sample],
                        "observation_matrix_rank": matrix_rank[sample]})
        rows.append(row)
metrics = pd.DataFrame(rows)
metrics.to_csv(ROOT / "results/tables/test_metrics_per_observation.csv", index=False)

# Aggregations keep Reynolds as the independent physical unit; masks are repeated observations.
per_re = metrics.groupby(["method", "seed", "reynolds"], as_index=False).agg(
    global_error_mean=("global_error", "mean"), global_error_median=("global_error", "median"),
    shear_error_mean=("shear_error", "mean"), wall_layer_error_mean=("wall_layer_error", "mean"),
    gradient_error_mean=("gradient_error", "mean"), divergence_l2_mean=("divergence_l2", "mean"),
    inlet_bc_l2_mean=("inlet_bc_l2", "mean"), wall_bc_l2_mean=("wall_bc_l2", "mean"),
    symmetry_bc_l2_mean=("symmetry_bc_l2", "mean"))
per_re.to_csv(ROOT / "results/tables/test_metrics_per_reynolds.csv", index=False)
summary = per_re.groupby(["method", "seed"], as_index=False).mean(numeric_only=True)
summary.to_csv(ROOT / "results/tables/test_summary_by_seed.csv", index=False)

projection_rows = []
for case in pod["test_indices"]:
    projection_rows.append({"reynolds": int(reynolds_all[case]),
                            "pod_projection_lower_bound": float(np.sqrt(
                                pod["projection_residual_norm2"][case]/pod["truth_norm2"][case]))})
pd.DataFrame(projection_rows).to_csv(ROOT / "results/tables/test_pod_projection_lower_bound.csv", index=False)

# Compact figures.
method_colors = {"gappy": "tab:green", "deepsets": "tab:blue", "attention": "tab:red"}
fig, axes = plt.subplots(1, 2, figsize=(12, 4))
sensor_curve = metrics.groupby(["method", "requested_sensors"], as_index=False).global_error.mean()
noise_curve = metrics.groupby(["method", "noise_relative"], as_index=False).global_error.mean()
for method, group in sensor_curve.groupby("method"):
    axes[0].semilogy(group.requested_sensors, group.global_error, "o-", label=method, color=method_colors[method])
for method, group in noise_curve.groupby("method"):
    axes[1].semilogy(100*group.noise_relative, group.global_error, "o-", label=method, color=method_colors[method])
axes[0].set(xlabel="requested sensors", ylabel="mean global error", title="Number of sensors")
axes[1].set(xlabel="noise [% of training velocity scale]", ylabel="mean global error", title="Noise")
axes[0].legend(); axes[1].legend(); fig.tight_layout(); fig.savefig(ROOT / "results/figures/error_sensors_noise.png", dpi=180); plt.close(fig)

strategy = metrics.groupby(["method", "strategy"], as_index=False).agg(global_error=("global_error", "mean"),
                                                                        shear_error=("shear_error", "mean"),
                                                                        wall_error=("wall_layer_error", "mean"))
fig, axes = plt.subplots(1, 3, figsize=(16, 4), sharex=True)
for ax, column, title in zip(axes, ("global_error", "shear_error", "wall_error"),
                             ("global", "shear layer", "boundary layer")):
    pivot = strategy.pivot(index="strategy", columns="method", values=column)
    pivot.plot.bar(ax=ax, logy=True, color=[method_colors.get(c, None) for c in pivot.columns])
    ax.set_title(title); ax.set_xlabel(""); ax.tick_params(axis="x", rotation=30)
fig.tight_layout(); fig.savefig(ROOT / "results/figures/error_sensor_distribution.png", dpi=180); plt.close(fig)

sweep = pd.read_csv(ROOT / "results/tables/architecture_validation.csv")
fig, ax = plt.subplots(figsize=(7, 5))
for kind, group in sweep.groupby("kind"):
    ax.scatter(group.parameters, group.validation_global_error_mean, s=70, label=kind)
    for _, row in group.iterrows(): ax.annotate(row["name"].replace("attention_", "a_").replace("deepsets_", "d_"),
                                                (row.parameters, row.validation_global_error_mean), fontsize=7)
ax.set(xscale="log", yscale="log", xlabel="trainable parameters", ylabel="validation error",
       title="Architecture study"); ax.legend(); fig.tight_layout()
fig.savefig(ROOT / "results/figures/architecture_study.png", dpi=180); plt.close(fig)

# Representative network: the median-validation seed of each family.
final_validation = pd.read_csv(ROOT / "results/tables/final_seed_validation.csv")
representative_seed = {}
for family in ("deepsets", "attention"):
    part = final_validation[final_validation.kind == family].sort_values("validation_global_error_mean")
    representative_seed[family] = int(part.iloc[len(part)//2].seed)

# Attention weights are shown only as a model visualization, not physical sensitivity.
attention_model = load_model("attention", representative_seed["attention"])
sample = int(np.flatnonzero((test["reynolds"] == 6500) &
                            (test["requested_sensors"] == 32) & (test["strategy"] == "uniform"))[0])
features = torch.as_tensor(test["features"][sample:sample+1], dtype=torch.float32)
mask = torch.as_tensor(test["mask"][sample:sample+1], dtype=torch.bool)
with torch.no_grad(): _, attention_weights = attention_model(features, mask, return_attention=True)
importance = attention_weights[-1][0, :, mask[0]][:, :, mask[0]].mean(dim=(0, 1)).numpy()
indices = test["sensor_indices"][sample, test["mask"][sample]].astype(int)
fig, ax = plt.subplots(figsize=(7, 4)); artist = ax.scatter(dataset["x_p2"][indices], dataset["y_p2"][indices],
                                                            c=importance, s=55, cmap="viridis")
ax.set_aspect("equal"); ax.set(xlabel="x", ylabel="y", title="Mean attention weight (not a physical sensitivity)")
fig.colorbar(artist, ax=ax); fig.tight_layout(); fig.savefig(ROOT / "results/figures/attention_map.png", dpi=180); plt.close(fig)

print(summary[["method", "seed", "global_error_mean", "shear_error_mean", "gradient_error_mean"]].to_string(index=False))
