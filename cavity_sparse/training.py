from __future__ import annotations

from dataclasses import dataclass
from time import perf_counter

import numpy as np
import torch
from torch.utils.data import DataLoader, TensorDataset

from .models import SparseReconstructor


@dataclass
class TrainingResult:
    model: SparseReconstructor
    history: list[dict[str, float]]
    best_epoch: int
    best_validation_loss: float
    wall_seconds: float


def tensors(observations: dict[str, np.ndarray]) -> TensorDataset:
    return TensorDataset(torch.as_tensor(observations["features"], dtype=torch.float32),
                         torch.as_tensor(observations["mask"], dtype=torch.bool),
                         torch.as_tensor(observations["target_standardized"], dtype=torch.float32))


def train_model(train: dict[str, np.ndarray], validation: dict[str, np.ndarray], *, rank: int,
                kind: str, embedding: int, heads: int, blocks: int, learning_rate: float,
                batch_size: int, weight_decay: float, maximum_epochs: int, patience: int,
                minimum_improvement: float, coefficient_scale: np.ndarray, seed: int) -> TrainingResult:
    np.random.seed(seed); torch.manual_seed(seed); torch.set_num_threads(1)
    model = SparseReconstructor(rank, embedding, kind, heads, blocks)
    optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate, weight_decay=weight_decay)
    scale_squared = torch.as_tensor(coefficient_scale**2, dtype=torch.float32)

    def loss_fn(prediction, target):
        # Outputs are standardized, but multiplication by scale restores the physical
        # Euclidean coefficient norm. POD mass orthonormality makes this a velocity norm.
        return (((prediction-target)**2)*scale_squared).sum(dim=1).mean()

    generator = torch.Generator().manual_seed(seed)
    loader = DataLoader(tensors(train), batch_size=batch_size, shuffle=True, generator=generator)
    val_features = torch.as_tensor(validation["features"], dtype=torch.float32)
    val_mask = torch.as_tensor(validation["mask"], dtype=torch.bool)
    val_target = torch.as_tensor(validation["target_standardized"], dtype=torch.float32)
    best_loss, best_epoch, best_state, stale, history = float("inf"), 0, None, 0, []
    begin = perf_counter()
    for epoch in range(1, maximum_epochs+1):
        model.train(); running = 0.0; seen = 0
        for features, mask, target in loader:
            optimizer.zero_grad(set_to_none=True)
            loss = loss_fn(model(features, mask), target)
            loss.backward(); optimizer.step()
            running += float(loss)*len(features); seen += len(features)
        model.eval()
        with torch.no_grad():
            val_loss = float(loss_fn(model(val_features, val_mask), val_target))
        history.append({"epoch": epoch, "train_loss": running/seen, "validation_loss": val_loss})
        if val_loss < best_loss-minimum_improvement:
            best_loss, best_epoch = val_loss, epoch
            best_state = {name: value.detach().clone() for name, value in model.state_dict().items()}
            stale = 0
        else:
            stale += 1
        if stale >= patience:
            break
    model.load_state_dict(best_state); model.eval()
    return TrainingResult(model, history, best_epoch, best_loss, perf_counter()-begin)


def predict(model: SparseReconstructor, observations: dict[str, np.ndarray], batch_size: int = 256) -> np.ndarray:
    dataset = tensors(observations)
    output = []
    model.eval()
    with torch.no_grad():
        for features, mask, _ in DataLoader(dataset, batch_size=batch_size):
            output.append(model(features, mask).numpy())
    return np.concatenate(output)
