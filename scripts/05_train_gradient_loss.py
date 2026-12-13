from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd
import scipy.sparse as sp
import torch
import yaml
from torch.utils.data import DataLoader, TensorDataset


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from cavity_sparse.io import load_ff_matrix  # noqa: E402
from cavity_sparse.models import SparseReconstructor, parameter_count  # noqa: E402


def load_observations(name: str) -> dict[str, np.ndarray]:
    source = np.load(ROOT / f"data/processed/observations_{name}.npz")
    return {key: source[key] for key in source.files}


def make_loader(data, batch_size, seed, shuffle):
    dataset = TensorDataset(
        torch.as_tensor(data["features"], dtype=torch.float32),
        torch.as_tensor(data["mask"], dtype=torch.bool),
        torch.as_tensor(data["target_coefficients"], dtype=torch.float32),
        torch.as_tensor(data["case_index"], dtype=torch.long),
    )
    generator = torch.Generator().manual_seed(seed)
    return DataLoader(dataset, batch_size=batch_size, shuffle=shuffle, generator=generator)


class PhysicalLoss:
    def __init__(self, pod, velocity, mass, stiffness, train_indices, beta):
        self.beta = float(beta)
        modes, reference, coefficients = pod["modes"], pod["reference"], pod["coefficients"]
        projected = reference+coefficients@modes.T
        residual = projected-velocity
        self.mass_constant = torch.as_tensor(pod["projection_residual_norm2"], dtype=torch.float32)
        self.gradient_reduced = torch.as_tensor(modes.T@(stiffness@modes), dtype=torch.float32)
        self.gradient_cross = torch.as_tensor((stiffness@residual.T).T@modes, dtype=torch.float32)
        self.gradient_constant = torch.as_tensor(
            np.einsum("ij,ij->i", residual, (stiffness@residual.T).T), dtype=torch.float32)
        truth_mass = pod["truth_norm2"]
        truth_gradient = np.einsum("ij,ij->i", velocity, (stiffness@velocity.T).T)
        self.velocity_scale = float(np.mean(truth_mass[train_indices]))
        self.gradient_scale = float(np.mean(truth_gradient[train_indices]))
        if self.velocity_scale <= 0 or self.gradient_scale <= 0:
            raise ValueError("Physical loss scales must be positive")
        self.truth_mass = truth_mass
        self.truth_gradient = truth_gradient

    def components(self, predicted_coefficients, true_coefficients, case_indices):
        delta = predicted_coefficients-true_coefficients
        mass = (delta**2).sum(dim=1)+self.mass_constant[case_indices]
        gradient = (((delta@self.gradient_reduced)*delta).sum(dim=1)
                    +2*(delta*self.gradient_cross[case_indices]).sum(dim=1)
                    +self.gradient_constant[case_indices])
        mass_component = mass/self.velocity_scale
        gradient_component = gradient/self.gradient_scale
        total = mass_component+self.beta*gradient_component
        return total.mean(), mass_component.mean(), gradient_component.mean()


def train_one(beta, seed, maximum_epochs, train, validation, pod, loss_data, cfg):
    np.random.seed(seed); torch.manual_seed(seed); torch.set_num_threads(1)
    rank = int(pod["rank"])
    architecture = json.loads((ROOT / "models/selection.json").read_text(encoding="utf-8"))["selected_models"]["attention"]
    model = SparseReconstructor(rank, architecture["embedding"], architecture["kind"],
                                architecture["heads"], architecture["blocks"])
    optimizer = torch.optim.Adam(model.parameters(), lr=cfg["learning_rate"], weight_decay=cfg["weight_decay"])
    train_loader = make_loader(train, cfg["batch_size"], seed, True)
    val_loader = make_loader(validation, 256, seed, False)
    coeff_mean = torch.as_tensor(pod["coefficient_mean"], dtype=torch.float32)
    coeff_scale = torch.as_tensor(pod["coefficient_scale"], dtype=torch.float32)
    best, best_epoch, best_state, stale, history = float("inf"), 0, None, 0, []
    begin = perf_counter()
    for epoch in range(1, maximum_epochs+1):
        model.train(); totals = np.zeros(3); seen = 0
        for features, mask, target, case in train_loader:
            optimizer.zero_grad(set_to_none=True)
            predicted = model(features, mask)*coeff_scale+coeff_mean
            loss, mass_component, gradient_component = loss_data.components(predicted, target, case)
            loss.backward(); optimizer.step()
            totals += np.array([float(loss), float(mass_component), float(gradient_component)])*len(features)
            seen += len(features)
        model.eval(); val_totals = np.zeros(3); val_seen = 0
        with torch.no_grad():
            for features, mask, target, case in val_loader:
                predicted = model(features, mask)*coeff_scale+coeff_mean
                values = loss_data.components(predicted, target, case)
                val_totals += np.array([float(value) for value in values])*len(features); val_seen += len(features)
        train_values, val_values = totals/seen, val_totals/val_seen
        history.append({"epoch": epoch, "train_total": train_values[0], "train_velocity": train_values[1],
                        "train_gradient": train_values[2], "validation_total": val_values[0],
                        "validation_velocity": val_values[1], "validation_gradient": val_values[2]})
        if val_values[0] < best-cfg["minimum_improvement"]:
            best, best_epoch = val_values[0], epoch
            best_state = {name: value.detach().clone() for name, value in model.state_dict().items()}; stale = 0
        else:
            stale += 1
        if stale >= cfg["patience"]:
            break
    model.load_state_dict(best_state); model.eval()
    return model, pd.DataFrame(history), best_epoch, best, perf_counter()-begin


def predict(model, data, pod):
    loader = make_loader(data, 256, 0, False)
    mean = torch.as_tensor(pod["coefficient_mean"], dtype=torch.float32)
    scale = torch.as_tensor(pod["coefficient_scale"], dtype=torch.float32)
    output = []
    with torch.no_grad():
        for features, mask, _, _ in loader:
            output.append((model(features, mask)*scale+mean).numpy())
    return np.concatenate(output)


def physical_errors(prediction, data, pod, loss_data):
    case = data["case_index"].astype(int)
    delta = prediction-data["target_coefficients"]
    mass_num = pod["projection_residual_norm2"][case]+np.sum(delta**2, axis=1)
    grad_num = (loss_data.gradient_constant.numpy()[case]
                +2*np.einsum("ij,ij->i", delta, loss_data.gradient_cross.numpy()[case])
                +np.einsum("bi,ij,bj->b", delta, loss_data.gradient_reduced.numpy(), delta))
    return np.sqrt(np.maximum(mass_num, 0)/loss_data.truth_mass[case]), \
           np.sqrt(np.maximum(grad_num, 0)/loss_data.truth_gradient[case])


parser = argparse.ArgumentParser(); parser.add_argument("--benchmark", action="store_true"); args = parser.parse_args()
extension = yaml.safe_load((ROOT / "config/project.yaml").read_text(encoding="utf-8"))
cfg = extension["gradient_loss"]
pod = np.load(ROOT / "models/velocity_pod.npz")
dataset = np.load(ROOT / "data/processed/dataset.npz")
velocity = dataset["velocity"].astype(np.float64)
train, validation = load_observations("train"), load_observations("validation")
m2 = load_ff_matrix(ROOT / "data/processed/operators/mass_p2.ffmat")
kxx = load_ff_matrix(ROOT / "data/processed/operators/kxx_p2.ffmat")
kyy = load_ff_matrix(ROOT / "data/processed/operators/kyy_p2.ffmat")
mass = sp.block_diag((m2, m2), format="csr")
stiffness = sp.block_diag((kxx+kyy, kxx+kyy), format="csr")

if args.benchmark:
    beta = 0.01
    loss_data = PhysicalLoss(pod, velocity, mass, stiffness, pod["train_indices"], beta)
    _, history, _, _, wall = train_one(beta, extension["project"]["seed"], 3, train, validation,
                                        pod, loss_data, cfg)
    result = {"beta": beta, "examples": len(train["features"]), "epochs": 3, "wall_seconds": wall,
              "seconds_per_epoch": wall/3, "estimated_full_140_epochs_seconds": wall/3*140,
              "velocity_energy_scale": loss_data.velocity_scale,
              "gradient_energy_scale": loss_data.gradient_scale}
    (ROOT / "results/logs/gradient_loss_benchmark.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps(result, indent=2)); raise SystemExit

candidate_rows = []
models = {}
for beta in cfg["beta_candidates"]:
    loss_data = PhysicalLoss(pod, velocity, mass, stiffness, pod["train_indices"], beta)
    seed = extension["project"]["seed"]
    print("TRAIN BETA", beta, "SEED", seed, flush=True)
    model, history, best_epoch, best_loss, wall = train_one(beta, seed, cfg["maximum_epochs"], train,
                                                            validation, pod, loss_data, cfg)
    tag = str(beta).replace(".", "p")
    torch.save(model.state_dict(), ROOT / f"models/gradient_loss/attention_beta_{tag}_seed_{seed}.pt")
    history.to_csv(ROOT / f"results/tables/history_beta_{tag}_seed_{seed}.csv", index=False)
    prediction = predict(model, validation, pod)
    velocity_error, gradient_error = physical_errors(prediction, validation, pod, loss_data)
    candidate_rows.append({"beta": beta, "seed": seed, "parameters": parameter_count(model),
                           "epochs": len(history), "best_epoch": best_epoch, "best_validation_loss": best_loss,
                           "training_seconds": wall, "validation_velocity_error": velocity_error.mean(),
                           "validation_gradient_error": gradient_error.mean(),
                           "validation_velocity_error_median": np.median(velocity_error),
                           "validation_gradient_error_median": np.median(gradient_error),
                           "velocity_energy_scale": loss_data.velocity_scale,
                           "gradient_energy_scale": loss_data.gradient_scale})
    models[float(beta)] = model
candidates = pd.DataFrame(candidate_rows)
candidates.to_csv(ROOT / "results/tables/gradient_loss_validation.csv", index=False)
best_velocity = candidates.validation_velocity_error.min()
eligible = candidates[candidates.validation_velocity_error <= 1.10*best_velocity]
selected_beta = float(eligible.loc[eligible.validation_gradient_error.idxmin(), "beta"])

final_rows = []
for seed in cfg["final_seeds"]:
    beta = selected_beta
    loss_data = PhysicalLoss(pod, velocity, mass, stiffness, pod["train_indices"], beta)
    if seed == extension["project"]["seed"]:
        model = models[beta]
        source = candidates[candidates.beta == beta].iloc[0]
        history = pd.read_csv(ROOT / f"results/tables/history_beta_{str(beta).replace('.', 'p')}_seed_{seed}.csv")
        best_epoch, best_loss, wall = int(source.best_epoch), source.best_validation_loss, source.training_seconds
    else:
        print("TRAIN SELECTED BETA", beta, "SEED", seed, flush=True)
        model, history, best_epoch, best_loss, wall = train_one(beta, seed, cfg["maximum_epochs"], train,
                                                                validation, pod, loss_data, cfg)
        tag = str(beta).replace(".", "p")
        torch.save(model.state_dict(), ROOT / f"models/gradient_loss/attention_beta_{tag}_seed_{seed}.pt")
        history.to_csv(ROOT / f"results/tables/history_beta_{tag}_seed_{seed}.csv", index=False)
    prediction = predict(model, validation, pod)
    velocity_error, gradient_error = physical_errors(prediction, validation, pod, loss_data)
    final_rows.append({"beta": beta, "seed": seed, "best_epoch": best_epoch, "best_validation_loss": best_loss,
                       "training_seconds": wall, "validation_velocity_error": velocity_error.mean(),
                       "validation_gradient_error": gradient_error.mean()})
pd.DataFrame(final_rows).to_csv(ROOT / "results/tables/gradient_loss_selected_seeds.csv", index=False)
selection = {"selected_beta": selected_beta, "selection_rule": cfg["selection_rule"],
             "architecture": json.loads((ROOT / "models/selection.json").read_text(encoding="utf-8"))["selected_models"]["attention"],
             "velocity_energy_scale_train": loss_data.velocity_scale,
             "gradient_energy_scale_train": loss_data.gradient_scale,
             "target": "full CFD field including POD truncation residual and gradient cross term",
             "test_was_not_loaded": True}
(ROOT / "models/gradient_loss/selection.json").write_text(json.dumps(selection, indent=2), encoding="utf-8")
print(json.dumps(selection, indent=2))
