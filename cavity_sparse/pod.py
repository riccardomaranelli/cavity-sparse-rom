from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import scipy.sparse as sp


@dataclass
class POD:
    reference: np.ndarray
    modes: np.ndarray
    eigenvalues: np.ndarray

    def project(self, snapshots: np.ndarray, mass: sp.spmatrix, rank: int | None = None) -> np.ndarray:
        r = self.modes.shape[1] if rank is None else rank
        return (np.atleast_2d(snapshots)-self.reference) @ (mass @ self.modes[:, :r])

    def reconstruct(self, coefficients: np.ndarray, rank: int | None = None) -> np.ndarray:
        r = self.modes.shape[1] if rank is None else rank
        return self.reference + np.atleast_2d(coefficients)[:, :r] @ self.modes[:, :r].T


def fit_pod(training: np.ndarray, mass: sp.spmatrix, reference: np.ndarray) -> POD:
    deviations = training-reference
    gram = deviations @ (mass @ deviations.T)
    values, vectors = np.linalg.eigh(0.5*(gram+gram.T))
    order = np.argsort(values)[::-1]
    values, vectors = values[order], vectors[:, order]
    keep = values > np.finfo(float).eps * max(values[0], 1.0) * len(values)
    values, vectors = values[keep], vectors[:, keep]
    modes = deviations.T @ vectors / np.sqrt(values)[None, :]
    return POD(reference.copy(), modes, values)

