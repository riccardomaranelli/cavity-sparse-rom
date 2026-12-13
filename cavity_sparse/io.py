from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import scipy.sparse as sp


def load_ff_vector(path: str | Path) -> np.ndarray:
    raw = np.fromstring(Path(path).read_text(encoding="utf-8"), sep=" ")
    expected = int(round(raw[0]))
    values = raw[1:].astype(np.float64, copy=False)
    if len(values) != expected:
        raise ValueError(f"{path}: header={expected}, values={len(values)}")
    return values


def load_ff_matrix(path: str | Path) -> sp.csr_matrix:
    content = [line.strip() for line in Path(path).read_text(encoding="utf-8").splitlines()
               if line.strip() and not line.startswith("#")]
    n, m, nnz = map(int, content[0].split()[:3])
    entries = np.loadtxt(content[1:], ndmin=2)
    if entries.shape != (nnz, 3):
        raise ValueError(f"{path}: expected {nnz} entries, got {entries.shape}")
    return sp.coo_matrix((entries[:, 2], (entries[:, 0].astype(int), entries[:, 1].astype(int))),
                         shape=(n, m)).tocsr()


@dataclass
class Mesh:
    vertices: np.ndarray
    triangles: np.ndarray
    boundary_edges: np.ndarray
    boundary_labels: np.ndarray

    @property
    def triangle_areas(self) -> np.ndarray:
        a, b, c = (self.vertices[self.triangles[:, i]] for i in range(3))
        return 0.5 * np.abs((b[:, 0]-a[:, 0])*(c[:, 1]-a[:, 1]) -
                            (b[:, 1]-a[:, 1])*(c[:, 0]-a[:, 0]))


def load_mesh(path: str | Path) -> Mesh:
    tokens = Path(path).read_text(encoding="utf-8").split()
    nv, nt, nbe = map(int, tokens[:3])
    cursor = 3
    vertices = np.asarray(tokens[cursor:cursor+3*nv], float).reshape(nv, 3)[:, :2]
    cursor += 3*nv
    triangles = np.asarray(tokens[cursor:cursor+4*nt], int).reshape(nt, 4)[:, :3] - 1
    cursor += 4*nt
    boundary = np.asarray(tokens[cursor:cursor+3*nbe], int).reshape(nbe, 3)
    return Mesh(vertices, triangles, boundary[:, :2]-1, boundary[:, 2])


def weighted_relative_error(truth: np.ndarray, prediction: np.ndarray, mass: sp.spmatrix) -> float:
    delta = prediction - truth
    return float(np.sqrt(max(float(delta @ (mass @ delta)), 0.0) /
                         max(float(truth @ (mass @ truth)), np.finfo(float).tiny)))

