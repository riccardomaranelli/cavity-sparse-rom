from __future__ import annotations

import json
import sys
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd
import scipy.sparse as sp
import torch
import yaml


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from cavity_sparse.io import load_ff_matrix, load_ff_vector  # noqa: E402
from cavity_sparse.models import SparseReconstructor  # noqa: E402


def save_ff(path: Path, values: np.ndarray):
    with path.open("w", encoding="utf-8") as stream:
        stream.write(f" {len(values)}\n")
        np.savetxt(stream, np.asarray(values)[None, :], fmt="%.16e")


def load_model(config, checkpoint):
    model = SparseReconstructor(rank, config["embedding"], config["kind"], config["heads"], config["blocks"])
    model.load_state_dict(torch.load(checkpoint, weights_only=True)); model.eval()
    return model


def network_coefficients(model, features, mask):
    with torch.no_grad():
        standardized = model(torch.as_tensor(features[None], dtype=torch.float32),
                             torch.as_tensor(mask[None], dtype=torch.bool)).numpy()[0]
    return standardized*coefficient_scale+coefficient_mean


def gappy_coefficients(features, mask, indices, ridge):
    active = indices[mask].astype(int)
    measurement = features[mask, 2:]*preprocessing["velocity_scale_train_only"]
    design = np.vstack((modes[active], modes[n_p2+active]))
    rhs = np.concatenate((measurement[:, 0]-reference[active], measurement[:, 1]-reference[n_p2+active]))
    return np.linalg.solve(design.T@design+ridge*np.eye(rank), design.T@rhs)


extension = yaml.safe_load((ROOT / "config/project.yaml").read_text(encoding="utf-8"))
parent_selection = json.loads((ROOT / "models/selection.json").read_text(encoding="utf-8"))
gradient_selection = json.loads((ROOT / "models/gradient_loss/selection.json").read_text(encoding="utf-8"))
preprocessing = json.loads((ROOT / "models/preprocessing.json").read_text(encoding="utf-8"))
pod = np.load(ROOT / "models/velocity_pod.npz")
parent_data = np.load(ROOT / "data/processed/dataset.npz")
test = np.load(ROOT / "data/processed/observations_test.npz")
regions = np.load(ROOT / "data/processed/sensor_regions.npz")
reference, modes = pod["reference"], pod["modes"]
coefficient_mean, coefficient_scale = pod["coefficient_mean"], pod["coefficient_scale"]
rank, n_p2 = modes.shape[1], len(reference)//2
x_p2, y_p2 = parent_data["x_p2"], parent_data["y_p2"]
coordinate_mean = np.asarray(preprocessing["coordinate_mean_train_geometry"])
coordinate_scale = np.asarray(preprocessing["coordinate_scale_train_geometry"])

architecture = parent_selection["selected_models"]["attention"]
deepsets_cfg = parent_selection["selected_models"]["deepsets"]
# Representative networks: median-validation seed of each family, and beta=0 versus the
# gradient weight selected on validation (the largest one, should beta=0 ever win).
final_validation = pd.read_csv(ROOT / "results/tables/final_seed_validation.csv")


def median_seed(kind):
    part = final_validation[final_validation.kind == kind].sort_values("validation_global_error_mean")
    return int(part.iloc[len(part)//2].seed)


def gradient_checkpoint(beta, seed):
    return ROOT / f"models/gradient_loss/attention_beta_{str(float(beta)).replace('.', 'p')}_seed_{seed}.pt"


loss_cfg = extension["gradient_loss"]
first_seed = extension["project"]["seed"]
selected_beta = gradient_selection["selected_beta"]
models = {
    "deepsets": load_model(deepsets_cfg, ROOT / f"models/deepsets_seed_{median_seed('deepsets')}.pt"),
    "attbase": load_model(architecture, ROOT / f"models/attention_seed_{median_seed('attention')}.pt"),
    "attbeta0": load_model(architecture, gradient_checkpoint(0.0, first_seed)),
    "attgrad": load_model(architecture, gradient_checkpoint(
        selected_beta or max(loss_cfg["beta_candidates"]), first_seed)),
}

m2 = load_ff_matrix(ROOT / "data/processed/operators/mass_p2.ffmat")
kxx = load_ff_matrix(ROOT / "data/processed/operators/kxx_p2.ffmat")
kyy = load_ff_matrix(ROOT / "data/processed/operators/kyy_p2.ffmat")
mass = sp.block_diag((m2, m2), format="csr")
stiffness = sp.block_diag((kxx+kyy, kxx+kyy), format="csr")

# Full old-test comparison for all trained beta candidates and selected seeds.
def predict_many(model, observations):
    output = []
    begin = perf_counter()
    with torch.no_grad():
        for start in range(0, len(observations["features"]), 256):
            features = torch.as_tensor(observations["features"][start:start+256], dtype=torch.float32)
            mask = torch.as_tensor(observations["mask"][start:start+256], dtype=torch.bool)
            output.append(model(features, mask).numpy()*coefficient_scale+coefficient_mean)
    return np.concatenate(output), perf_counter()-begin

velocity_all = parent_data["velocity"]
true_gradient = np.einsum("ij,ij->i", velocity_all, (stiffness@velocity_all.T).T)
projection = reference+pod["coefficients"]@modes.T
residual = projection-velocity_all
gradient_reduced = modes.T@(stiffness@modes)
gradient_cross = (stiffness@residual.T).T@modes
gradient_constant = np.einsum("ij,ij->i", residual, (stiffness@residual.T).T)
comparison = []
candidate_checkpoints = [(beta, first_seed, gradient_checkpoint(beta, first_seed)) for beta in loss_cfg["beta_candidates"]]
candidate_checkpoints += [(selected_beta, seed, gradient_checkpoint(selected_beta, seed))
                          for seed in loss_cfg["final_seeds"] if seed != first_seed]
for beta, seed, checkpoint in candidate_checkpoints:
    model = load_model(architecture, checkpoint)
    predicted, elapsed = predict_many(model, test)
    case = test["case_index"].astype(int); delta = predicted-test["target_coefficients"]
    velocity_num = pod["projection_residual_norm2"][case]+np.sum(delta**2, axis=1)
    gradient_num = (gradient_constant[case]+2*np.einsum("ij,ij->i", delta, gradient_cross[case])
                    +np.einsum("bi,ij,bj->b", delta, gradient_reduced, delta))
    velocity_error = np.sqrt(np.maximum(velocity_num, 0)/pod["truth_norm2"][case])
    gradient_error = np.sqrt(np.maximum(gradient_num, 0)/true_gradient[case])
    for reynolds in sorted(np.unique(test["reynolds"])):
        chosen = test["reynolds"] == reynolds
        comparison.append({"beta": beta, "seed": seed, "reynolds": int(reynolds),
                           "velocity_error_mean": velocity_error[chosen].mean(),
                           "gradient_error_mean": gradient_error[chosen].mean(),
                           "examples": int(chosen.sum()), "inference_seconds_total": elapsed})
pd.DataFrame(comparison).to_csv(ROOT / "results/tables/gradient_loss_old_test_by_reynolds.csv", index=False)

# Load old and independently generated true fields on the common mesh.
truth = {}
pressure = {}
for re in extension["stability"]["old_test_reynolds"]:
    index = int(np.flatnonzero(parent_data["reynolds"] == re)[0])
    truth[re] = parent_data["velocity"][index]; pressure[re] = parent_data["pressure"][index]
for re in extension["stability"]["independent_confirmation_reynolds"]:
    u = load_ff_vector(ROOT / f"data/processed/fields/u_Re_{re}.txt")
    v = load_ff_vector(ROOT / f"data/processed/fields/v_Re_{re}.txt")
    truth[re] = np.concatenate((u, v)); pressure[re] = load_ff_vector(ROOT / f"data/processed/fields/p_Re_{re}.txt")

eligible = np.flatnonzero(regions["eligible"])
shear_excluded = np.flatnonzero(regions["eligible"] & ~regions["shear"])


def generate_explicit_observation(field, scenario_name, seed):
    cfg = extension["scenarios"][scenario_name]
    rng = np.random.default_rng(seed)
    pool = eligible if cfg["distribution"] == "uniform" else shear_excluded
    requested = cfg["requested_sensors"]
    indices = rng.choice(pool, requested, replace=False)
    observed = int(round(requested*(1-cfg["missing_fraction"])))
    if observed < requested: indices = rng.choice(indices, observed, replace=False)
    rng.shuffle(indices)
    u, v = field[indices].copy(), field[n_p2+indices].copy()
    noise_sigma = cfg["noise_relative"]*preprocessing["velocity_scale_train_only"]
    u += rng.normal(0, noise_sigma, observed); v += rng.normal(0, noise_sigma, observed)
    features = np.zeros((64, 4), np.float32); mask = np.zeros(64, bool); padded = np.full(64, -1, np.int32)
    features[:observed, :2] = (np.column_stack((x_p2[indices], y_p2[indices]))-coordinate_mean)/coordinate_scale
    features[:observed, 2:] = np.column_stack((u, v))/preprocessing["velocity_scale_train_only"]
    mask[:observed] = True; padded[:observed] = indices
    return features, mask, padded


scenario_rows = []
old_test_set = set(extension["stability"]["old_test_reynolds"])
for re, field in truth.items():
    # CFD reference.
    save_ff(ROOT / f"data/predictions/cfd_Re_{re}_u.txt", field[:n_p2])
    save_ff(ROOT / f"data/predictions/cfd_Re_{re}_v.txt", field[n_p2:])
    save_ff(ROOT / f"data/predictions/cfd_Re_{re}_p.txt", pressure[re])
    scenarios = list(extension["scenarios"]) if re in (6500, 10500) else ["S32_noise1_uniform_drop0"]
    for scenario_name in scenarios:
        cfg = extension["scenarios"][scenario_name]
        if re in old_test_set:
            candidates = np.flatnonzero((test["reynolds"] == re) &
                (test["requested_sensors"] == cfg["requested_sensors"]) &
                np.isclose(test["noise_relative"], cfg["noise_relative"]) &
                np.isclose(test["missing_fraction"], cfg["missing_fraction"]) &
                (test["strategy"] == cfg["distribution"]))
            sample = int(candidates[0])
            features, mask, sensor_indices = test["features"][sample], test["mask"][sample], test["sensor_indices"][sample]
            observation_seed = 20263009
            sample_id = int(test["sample_id"][sample])
        else:
            observation_seed = 20264000+re+(0 if scenario_name.startswith("S32") else 100000)
            features, mask, sensor_indices = generate_explicit_observation(field, scenario_name, observation_seed)
            sample_id = -1
        predictions = {"gappy": gappy_coefficients(features, mask, sensor_indices, parent_selection["gappy_ridge"])}
        predictions.update({name: network_coefficients(model, features, mask) for name, model in models.items()})
        true_coeff = (field-reference)@(mass@modes)
        for method, coefficients in predictions.items():
            reconstructed = reference+modes@coefficients
            tag = f"{method}_{scenario_name}_Re_{re}"
            save_ff(ROOT / f"data/predictions/{tag}_u.txt", reconstructed[:n_p2])
            save_ff(ROOT / f"data/predictions/{tag}_v.txt", reconstructed[n_p2:])
            save_ff(ROOT / f"data/predictions/{tag}_p.txt", np.zeros_like(pressure[re]))
            delta = coefficients-true_coeff
            projection_residual = reference+modes@true_coeff-field
            velocity_error = np.sqrt(max(float((projection_residual+modes@delta)@(mass@(projection_residual+modes@delta))), 0)
                                     /float(field@(mass@field)))
            gradient_error = np.sqrt(max(float((projection_residual+modes@delta)@(stiffness@(projection_residual+modes@delta))), 0)
                                     /float(field@(stiffness@field)))
            scenario_rows.append({"reynolds": re, "independent_confirmation": re not in old_test_set,
                                  "scenario": scenario_name, "method": method, "sample_id": sample_id,
                                  "observation_seed": observation_seed, "requested_sensors": cfg["requested_sensors"],
                                  "observed_sensors": int(mask.sum()), "noise_relative": cfg["noise_relative"],
                                  "noise_sigma_absolute": cfg["noise_relative"]*preprocessing["velocity_scale_train_only"],
                                  "missing_fraction": cfg["missing_fraction"], "distribution": cfg["distribution"],
                                  "velocity_error": velocity_error, "gradient_error": gradient_error})
pd.DataFrame(scenario_rows).to_csv(ROOT / "results/tables/explicit_stability_scenarios.csv", index=False)
print(pd.DataFrame(scenario_rows).groupby(["scenario", "method"])[["velocity_error", "gradient_error"]].mean())

# Initial guesses for the Newton comparison at Re=6500 (freefem/06_newton_warmstart.edp): the
# neighbouring Re=6000 base flow and the gradient-aware reconstruction, with zero pressure.
nearest = int(np.flatnonzero(parent_data["reynolds"] == 6000)[0])
save_ff(ROOT / "data/warmstart/nearest_u.txt", parent_data["velocity"][nearest, :n_p2])
save_ff(ROOT / "data/warmstart/nearest_v.txt", parent_data["velocity"][nearest, n_p2:])
save_ff(ROOT / "data/warmstart/nearest_p.txt", parent_data["pressure"][nearest])
for component in ("u", "v", "p"):
    source = ROOT / f"data/predictions/attgrad_S32_noise1_uniform_drop0_Re_6500_{component}.txt"
    (ROOT / f"data/warmstart/attgrad_{component}.txt").write_bytes(source.read_bytes())
