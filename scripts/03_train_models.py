from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd
import torch
import yaml


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from cavity_sparse.models import parameter_count  # noqa: E402
from cavity_sparse.training import predict, train_model  # noqa: E402


def load_observations(split: str) -> dict[str, np.ndarray]:
    data = np.load(ROOT / f"data/processed/observations_{split}.npz")
    return {name: data[name] for name in data.files}


def subset(data: dict[str, np.ndarray], length: int) -> dict[str, np.ndarray]:
    return {name: values[:length] for name, values in data.items()}


def global_errors(predicted_coefficients: np.ndarray, observations: dict[str, np.ndarray],
                  pod_data) -> np.ndarray:
    delta = predicted_coefficients-observations["target_coefficients"]
    case = observations["case_index"].astype(int)
    numerator = pod_data["projection_residual_norm2"][case]+np.sum(delta**2, axis=1)
    return np.sqrt(np.maximum(numerator, 0.0)/pod_data["truth_norm2"][case])


def model_record(name: str, candidate: dict, result, observations, pod_data, coefficient_mean,
                 coefficient_scale) -> dict:
    standardized = predict(result.model, observations)
    coefficients = standardized*coefficient_scale+coefficient_mean
    errors = global_errors(coefficients, observations, pod_data)
    robust = (observations["noise_relative"] == 0.05) | (observations["missing_fraction"] == 0.25)
    clean = (observations["noise_relative"] == 0.0) & (observations["missing_fraction"] == 0.0)
    begin = perf_counter()
    for _ in range(10):
        _ = predict(result.model, observations, batch_size=256)
    inference = (perf_counter()-begin)/10/len(errors)
    return {
        "name": name, "kind": candidate["kind"], "embedding": candidate["embedding"],
        "blocks": candidate["blocks"], "heads": candidate["heads"],
        "learning_rate": candidate["learning_rate"], "batch_size": candidate["batch_size"],
        "parameters": parameter_count(result.model), "epochs": len(result.history),
        "best_epoch": result.best_epoch, "training_seconds": result.wall_seconds,
        "validation_loss_physical_coefficients": result.best_validation_loss,
        "validation_global_error_mean": float(errors.mean()),
        "validation_global_error_median": float(np.median(errors)),
        "validation_clean_error_mean": float(errors[clean].mean()),
        "validation_robust_error_mean": float(errors[robust].mean()),
        "inference_seconds_per_example": inference,
    }


def gappy_predict(observations: dict[str, np.ndarray], pod_data, velocity_scale: float,
                  ridge: float) -> tuple[np.ndarray, pd.DataFrame]:
    modes = pod_data["modes"]
    reference = pod_data["reference"]
    n = len(reference)//2
    predictions, diagnostics = [], []
    for sample in range(len(observations["features"])):
        mask = observations["mask"][sample]
        indices = observations["sensor_indices"][sample, mask].astype(int)
        measurement = observations["features"][sample, mask, 2:]*velocity_scale
        design = np.vstack((modes[indices], modes[n+indices]))
        rhs = np.concatenate((measurement[:, 0]-reference[indices],
                              measurement[:, 1]-reference[n+indices]))
        singular = np.linalg.svd(design, compute_uv=False)
        condition = float(singular[0]/singular[-1]) if singular[-1] > 0 else float("inf")
        if ridge == 0.0:
            coefficient, *_ = np.linalg.lstsq(design, rhs, rcond=None)
        else:
            coefficient = np.linalg.solve(design.T@design+ridge*np.eye(design.shape[1]), design.T@rhs)
        predictions.append(coefficient)
        numerical_rank = int((singular > singular[0]*max(design.shape)*np.finfo(float).eps).sum())
        diagnostics.append({"sample_id": int(observations["sample_id"][sample]),
                            "matrix_rank": numerical_rank,
                            "condition_number": condition,
                            "minimum_singular_value": float(singular[-1])})
    return np.asarray(predictions), pd.DataFrame(diagnostics)


parser = argparse.ArgumentParser()
parser.add_argument("--benchmark", action="store_true")
args = parser.parse_args()
config = yaml.safe_load((ROOT / "config/project.yaml").read_text(encoding="utf-8"))
train = load_observations("train")
validation = load_observations("validation")
pod_data = np.load(ROOT / "models/velocity_pod.npz")
prep = json.loads((ROOT / "models/preprocessing.json").read_text(encoding="utf-8"))
rank = int(pod_data["rank"])
coefficient_mean = pod_data["coefficient_mean"]
coefficient_scale = pod_data["coefficient_scale"]
training_cfg = config["training"]

if args.benchmark:
    candidate = next(row for row in training_cfg["candidates"] if row["kind"] == "attention")
    result = train_model(subset(train, 512), subset(validation, 256), rank=rank,
                         maximum_epochs=3, patience=3, minimum_improvement=0.0,
                         weight_decay=training_cfg["weight_decay"],
                         coefficient_scale=coefficient_scale, seed=config["project"]["seed"],
                         **{key: candidate[key] for key in ("kind", "embedding", "heads", "blocks",
                                                            "learning_rate", "batch_size")})
    output = {"examples": 512, "epochs": 3, "wall_seconds": result.wall_seconds,
              "seconds_per_epoch": result.wall_seconds/3,
              "estimated_seconds_for_80_epochs_full_data": result.wall_seconds/3*80*2250/512}
    (ROOT / "results/logs/training_benchmark.json").write_text(json.dumps(output, indent=2), encoding="utf-8")
    print(json.dumps(output, indent=2)); raise SystemExit

# Select gappy ridge on exactly the same fixed validation observations. The sensor
# matrix and its SVD are built once per observation, then reused for every ridge.
begin_gappy = perf_counter()
print("GAPPY VALIDATION: assembling observation systems", flush=True)
ridges = [float(value) for value in config["gappy"]["ridge_candidates"]]
grams, projected_rhs = [], []
modes, reference = pod_data["modes"], pod_data["reference"]
n_dofs = len(reference)//2
for sample in range(len(validation["features"])):
    mask = validation["mask"][sample]
    indices = validation["sensor_indices"][sample, mask].astype(int)
    measurement = validation["features"][sample, mask, 2:]*prep["velocity_scale_train_only"]
    design = np.vstack((modes[indices], modes[n_dofs+indices]))
    rhs = np.concatenate((measurement[:, 0]-reference[indices],
                          measurement[:, 1]-reference[n_dofs+indices]))
    gram, projected = design.T@design, design.T@rhs
    grams.append(gram); projected_rhs.append(projected)
    if (sample+1) % 200 == 0:
        print(f"  assembled {sample+1}/{len(validation['features'])}", flush=True)
grams, projected_rhs = np.asarray(grams), np.asarray(projected_rhs)
# Batched eigenspectrum and solves avoid thousands of high-overhead tiny BLAS calls.
print("GAPPY VALIDATION: batched eigenspectrum", flush=True)
gram_eigenvalues = np.linalg.eigvalsh(grams)
singular_min = np.sqrt(np.maximum(gram_eigenvalues[:, 0], 0.0))
singular_max = np.sqrt(np.maximum(gram_eigenvalues[:, -1], 0.0))
conditions = np.divide(singular_max, singular_min, out=np.full_like(singular_max, np.inf),
                       where=singular_min > 0)
rank_threshold = singular_max[:, None]*max(2*max(config["sensors"]["counts"]), rank)*np.finfo(float).eps
numerical_ranks = (np.sqrt(np.maximum(gram_eigenvalues, 0.0)) > rank_threshold).sum(axis=1)
gappy_rows = []
for ridge in ridges:
    print("  ridge", ridge, flush=True)
    # A tiny numerical diagonal is used only when the candidate is exactly zero;
    # full-rank diagnostics above still report actual rank failures.
    effective_ridge = ridge if ridge > 0 else np.finfo(float).eps
    prediction = np.linalg.solve(grams+effective_ridge*np.eye(rank)[None, :, :],
                                 projected_rhs[..., None])[..., 0]
    errors = global_errors(prediction, validation, pod_data)
    gappy_rows.append({"ridge": ridge, "validation_global_error_mean": errors.mean(),
                       "validation_global_error_median": np.median(errors),
                       "failure_count": int((np.asarray(numerical_ranks) < rank).sum()),
                       "median_condition_number": float(np.median(conditions)),
                       "seconds_total_shared_study": perf_counter()-begin_gappy})
gappy_frame = pd.DataFrame(gappy_rows)
gappy_frame.to_csv(ROOT / "results/tables/gappy_ridge_validation.csv", index=False)
best_ridge = float(gappy_frame.loc[gappy_frame.validation_global_error_mean.idxmin(), "ridge"])

# Controlled one-seed architecture and learning-rate study.
records = []
for candidate in training_cfg["candidates"]:
    print("TRAIN SWEEP", candidate["name"], flush=True)
    result = train_model(train, validation, rank=rank,
                         maximum_epochs=training_cfg["maximum_epochs_sweep"],
                         patience=training_cfg["patience"],
                         minimum_improvement=training_cfg["minimum_improvement"],
                         weight_decay=training_cfg["weight_decay"],
                         coefficient_scale=coefficient_scale, seed=config["project"]["seed"],
                         **{key: candidate[key] for key in ("kind", "embedding", "heads", "blocks",
                                                            "learning_rate", "batch_size")})
    torch.save(result.model.state_dict(), ROOT / f"models/sweep_{candidate['name']}.pt")
    pd.DataFrame(result.history).to_csv(ROOT / f"results/tables/history_sweep_{candidate['name']}.csv", index=False)
    records.append(model_record(candidate["name"], candidate, result, validation, pod_data,
                                coefficient_mean, coefficient_scale))
sweep = pd.DataFrame(records)
sweep.to_csv(ROOT / "results/tables/architecture_validation.csv", index=False)

def select_family(kind: str) -> dict:
    family = sweep[sweep.kind == kind].copy()
    best_error = family.validation_global_error_mean.min()
    near = family[family.validation_global_error_mean <= 1.02*best_error]
    row = near.sort_values(["parameters", "inference_seconds_per_example"]).iloc[0]
    return next(candidate for candidate in training_cfg["candidates"] if candidate["name"] == row["name"])

selected = {"deepsets": select_family("deepsets"), "attention": select_family("attention")}
final_records = []
for family, candidate in selected.items():
    for seed in training_cfg["final_seeds"]:
        print("TRAIN FINAL", family, seed, flush=True)
        result = train_model(train, validation, rank=rank,
                             maximum_epochs=training_cfg["maximum_epochs_final"],
                             patience=training_cfg["patience"],
                             minimum_improvement=training_cfg["minimum_improvement"],
                             weight_decay=training_cfg["weight_decay"],
                             coefficient_scale=coefficient_scale, seed=int(seed),
                             **{key: candidate[key] for key in ("kind", "embedding", "heads", "blocks",
                                                                "learning_rate", "batch_size")})
        checkpoint = f"{family}_seed_{seed}.pt"
        torch.save(result.model.state_dict(), ROOT / "models" / checkpoint)
        pd.DataFrame(result.history).to_csv(ROOT / f"results/tables/history_{family}_seed_{seed}.csv", index=False)
        record = model_record(f"{family}_seed_{seed}", candidate, result, validation, pod_data,
                              coefficient_mean, coefficient_scale)
        record.update({"seed": int(seed), "checkpoint": checkpoint})
        final_records.append(record)
pd.DataFrame(final_records).to_csv(ROOT / "results/tables/final_seed_validation.csv", index=False)

selection = {"gappy_ridge": best_ridge, "selected_models": selected,
             "final_seeds": training_cfg["final_seeds"], "selection_rule": training_cfg["selection_rule"],
             "test_was_not_loaded": True}
(ROOT / "models/selection.json").write_text(json.dumps(selection, indent=2), encoding="utf-8")
print(json.dumps(selection, indent=2))
