from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import scipy.sparse as sp
import yaml
from scipy.spatial import cKDTree


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from cavity_sparse.io import load_ff_matrix, load_mesh, weighted_relative_error  # noqa: E402
from cavity_sparse.pod import fit_pod  # noqa: E402


def locate(all_values: np.ndarray, selected: list[int]) -> np.ndarray:
    lookup = {int(value): index for index, value in enumerate(all_values)}
    return np.asarray([lookup[int(value)] for value in selected], dtype=int)


config = yaml.safe_load((ROOT / "config/project.yaml").read_text(encoding="utf-8"))
data = np.load(ROOT / "data/processed/dataset.npz")
reynolds = data["reynolds"].astype(int)
velocity = data["velocity"].astype(np.float64)
x_p2, y_p2 = data["x_p2"], data["y_p2"]
n_p2 = len(x_p2)
train_idx = locate(reynolds, config["data"]["train_reynolds"])
validation_idx = locate(reynolds, config["data"]["validation_reynolds"])
test_idx = locate(reynolds, config["data"]["test_reynolds"])
reference_idx = locate(reynolds, [config["data"]["reference_reynolds"]])[0]
assert set(train_idx).isdisjoint(validation_idx) and set(train_idx).isdisjoint(test_idx)
assert set(validation_idx).isdisjoint(test_idx)

m2 = load_ff_matrix(ROOT / "data/processed/operators/mass_p2.ffmat")
mass = sp.block_diag((m2, m2), format="csr")
pod = fit_pod(velocity[train_idx], mass, velocity[reference_idx])

# Rank selection uses validation projection error and never consults the test set.
rank_rows = []
for rank in config["pod"]["rank_candidates"]:
    coeff = pod.project(velocity[validation_idx], mass, rank)
    reconstruction = pod.reconstruct(coeff, rank)
    errors = [weighted_relative_error(truth, approx, mass)
              for truth, approx in zip(velocity[validation_idx], reconstruction, strict=True)]
    rank_rows.append({"rank": rank, "validation_mean_projection_error": float(np.mean(errors)),
                      "validation_max_projection_error": float(np.max(errors))})
rank_frame = pd.DataFrame(rank_rows)
best = rank_frame.validation_mean_projection_error.min()
threshold = best*(1+config["pod"]["validation_relative_slack"])+1e-15
rank = int(rank_frame.loc[rank_frame.validation_mean_projection_error <= threshold, "rank"].min())
rank_frame["selected"] = rank_frame["rank"] == rank
rank_frame.to_csv(ROOT / "results/tables/pod_rank_validation.csv", index=False)

modes = pod.modes[:, :rank]
coefficients = pod.project(velocity, mass, rank)
coefficient_mean = coefficients[train_idx].mean(axis=0)
coefficient_scale = coefficients[train_idx].std(axis=0)
coefficient_scale[coefficient_scale < 1e-12] = 1.0
coefficients_standardized = (coefficients-coefficient_mean)/coefficient_scale

# Sensor pool: P2 nodes are exact nodal evaluations of the FEM field. Exclude nodes
# too close to any boundary so prescribed wall/inlet data do not dominate examples.
mesh = load_mesh(ROOT / "data/raw/cfd/mesh_Re_14000.msh")
boundary_vertices = np.unique(mesh.boundary_edges.ravel())
boundary_coordinates = mesh.vertices[boundary_vertices]
distance_to_boundary, _ = cKDTree(boundary_coordinates).query(np.column_stack((x_p2, y_p2)))
sensors = config["sensors"]
eligible = distance_to_boundary >= sensors["minimum_boundary_distance"]
shear_cfg = sensors["shear_layer"]
shear = eligible & (x_p2 >= shear_cfg["x_min"]) & (x_p2 <= shear_cfg["x_max"]) & \
        (y_p2 >= shear_cfg["y_min"]) & (y_p2 <= shear_cfg["y_max"])
wall_cfg = sensors["cavity_boundary_layer"]
inside_cavity = (x_p2 >= wall_cfg["x_min"]) & (x_p2 <= wall_cfg["x_max"]) & (y_p2 <= wall_cfg["y_max"])
near_bottom = y_p2 <= wall_cfg["bottom_y_max"]
near_sides = (x_p2 <= wall_cfg["x_min"]+wall_cfg["side_width"]) | \
             (x_p2 >= wall_cfg["x_max"]-wall_cfg["side_width"])
wall = eligible & inside_cavity & (near_bottom | near_sides)
if min(eligible.sum(), shear.sum(), wall.sum()) < max(sensors["counts"]):
    raise RuntimeError("One sensor region is too small")

eligible_indices = np.flatnonzero(eligible)
shear_indices = np.flatnonzero(shear)
not_shear_indices = np.flatnonzero(eligible & ~shear)
wall_indices = np.flatnonzero(wall)
not_wall_indices = np.flatnonzero(eligible & ~wall)
coordinate_mean = np.array([x_p2[eligible].mean(), y_p2[eligible].mean()])
coordinate_scale = np.array([x_p2[eligible].std(), y_p2[eligible].std()])
training_measurements = np.concatenate((velocity[train_idx, :n_p2][:, eligible].ravel(),
                                        velocity[train_idx, n_p2:][:, eligible].ravel()))
velocity_scale = float(np.sqrt(np.mean(training_measurements**2)))

pool_by_strategy = {
    "uniform": eligible_indices,
    "shear_excluded": not_shear_indices,
    "wall_excluded": not_wall_indices,
}


def choose_sensors(rng: np.random.Generator, count: int, strategy: str) -> np.ndarray:
    if strategy in pool_by_strategy:
        return rng.choice(pool_by_strategy[strategy], size=count, replace=False)
    region = shear_indices if strategy == "shear_focused" else wall_indices
    outside = not_shear_indices if strategy == "shear_focused" else not_wall_indices
    focused = max(1, int(round(sensors["focused_fraction"]*count)))
    return np.concatenate((rng.choice(region, focused, replace=False),
                           rng.choice(outside, count-focused, replace=False)))


def make_example(case_index: int, requested: int, noise: float, missing: float,
                 strategy: str, rng: np.random.Generator):
    indices = choose_sensors(rng, requested, strategy)
    observed = max(4, int(round(requested*(1-missing))))
    if observed < requested:
        indices = rng.choice(indices, observed, replace=False)
    rng.shuffle(indices)
    u = velocity[case_index, indices].copy()
    v = velocity[case_index, n_p2+indices].copy()
    if noise:
        u += rng.normal(0.0, noise*velocity_scale, size=observed)
        v += rng.normal(0.0, noise*velocity_scale, size=observed)
    features = np.zeros((max(sensors["counts"]), 4), dtype=np.float32)
    mask = np.zeros(max(sensors["counts"]), dtype=bool)
    padded_indices = np.full(max(sensors["counts"]), -1, dtype=np.int32)
    features[:observed, :2] = ((np.column_stack((x_p2[indices], y_p2[indices]))-coordinate_mean)/coordinate_scale)
    features[:observed, 2] = u/velocity_scale
    features[:observed, 3] = v/velocity_scale
    mask[:observed] = True
    padded_indices[:observed] = indices
    return features, mask, padded_indices, observed


def generate(split_name: str, case_indices: np.ndarray, seed: int) -> dict[str, np.ndarray]:
    rng = np.random.default_rng(seed)
    specifications = []
    if split_name == "train":
        for case_index in case_indices:
            for _ in range(sensors["train_examples_per_reynolds"]):
                specifications.append((case_index, int(rng.choice(sensors["counts"])),
                                       float(rng.choice(sensors["noise_relative"])),
                                       float(rng.choice(sensors["missing_fractions"])),
                                       str(rng.choice(sensors["strategies"]))))
    else:
        for case_index in case_indices:
            for requested in sensors["counts"]:
                for noise in sensors["noise_relative"]:
                    for missing in sensors["missing_fractions"]:
                        for strategy in sensors["strategies"]:
                            for _ in range(sensors["evaluation_replicates"]):
                                specifications.append((case_index, requested, noise, missing, strategy))
    features, masks, indices, observed_values, metadata = [], [], [], [], []
    for sample_id, (case_index, requested, noise, missing, strategy) in enumerate(specifications):
        feat, mask, sensor_idx, observed = make_example(case_index, requested, noise, missing, strategy, rng)
        features.append(feat); masks.append(mask); indices.append(sensor_idx); observed_values.append(observed)
        metadata.append((sample_id, int(case_index), int(reynolds[case_index]), requested,
                         observed, noise, missing, strategy))
    meta = np.asarray(metadata, dtype=object)
    return {
        "features": np.asarray(features, np.float32), "mask": np.asarray(masks, bool),
        "sensor_indices": np.asarray(indices, np.int32),
        "target_coefficients": coefficients[meta[:, 1].astype(int)].astype(np.float32),
        "target_standardized": coefficients_standardized[meta[:, 1].astype(int)].astype(np.float32),
        "sample_id": meta[:, 0].astype(int), "case_index": meta[:, 1].astype(int),
        "reynolds": meta[:, 2].astype(int), "requested_sensors": meta[:, 3].astype(int),
        "observed_sensors": meta[:, 4].astype(int), "noise_relative": meta[:, 5].astype(float),
        "missing_fraction": meta[:, 6].astype(float), "strategy": meta[:, 7].astype(str),
    }


for split_name, indices, seed_offset in (("train", train_idx, 0), ("validation", validation_idx, 1000),
                                          ("test", test_idx, 2000)):
    observations = generate(split_name, indices, config["project"]["seed"]+seed_offset)
    np.savez_compressed(ROOT / f"data/processed/observations_{split_name}.npz", **observations)
    print(split_name, len(observations["features"]))

# Projection residual and field norm allow exact global error evaluation in reduced coordinates.
projection = pod.reconstruct(coefficients, rank)
residual_norm2 = np.einsum("ij,ij->i", velocity-projection, (mass @ (velocity-projection).T).T)
truth_norm2 = np.einsum("ij,ij->i", velocity, (mass @ velocity.T).T)
np.savez_compressed(ROOT / "models/velocity_pod.npz", reference=pod.reference, modes=modes,
                    eigenvalues=pod.eigenvalues, rank=rank, coefficients=coefficients,
                    coefficient_mean=coefficient_mean, coefficient_scale=coefficient_scale,
                    reynolds=reynolds, train_indices=train_idx, validation_indices=validation_idx,
                    test_indices=test_idx, projection_residual_norm2=residual_norm2,
                    truth_norm2=truth_norm2)

preprocessing = {
    "rank": rank, "reference_reynolds": int(reynolds[reference_idx]),
    "coordinate_mean_train_geometry": coordinate_mean.tolist(),
    "coordinate_scale_train_geometry": coordinate_scale.tolist(),
    "velocity_scale_train_only": velocity_scale,
    "coefficient_mean_train_only": coefficient_mean.tolist(),
    "coefficient_scale_train_only": coefficient_scale.tolist(),
    "number_of_p2_dofs": n_p2, "eligible_sensor_nodes": int(eligible.sum()),
    "shear_sensor_nodes": int(shear.sum()), "wall_layer_sensor_nodes": int(wall.sum()),
    "sensor_measurement": "exact nodal evaluation at common-mesh P2 DOFs",
    "shear_definition": shear_cfg, "wall_layer_definition": wall_cfg,
    "splits_frozen_before_observation_generation": True,
}
(ROOT / "models/preprocessing.json").write_text(json.dumps(preprocessing, indent=2), encoding="utf-8")
np.savez_compressed(ROOT / "data/processed/sensor_regions.npz", eligible=eligible, shear=shear,
                    wall=wall, distance_to_boundary=distance_to_boundary)
print(f"selected rank={rank}; eligible={eligible.sum()}, shear={shear.sum()}, wall={wall.sum()}")
