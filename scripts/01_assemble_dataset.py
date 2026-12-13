from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from cavity_sparse.io import load_ff_matrix, load_ff_vector, load_mesh  # noqa: E402


def digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


config = yaml.safe_load((ROOT / "config/project.yaml").read_text(encoding="utf-8"))
split = {name: config["data"][f"{name}_reynolds"] for name in ("train", "validation", "test")}
reynolds = np.asarray(sorted(sum(split.values(), [])), dtype=int)
sets = {name: set(split[name]) for name in ("train", "validation", "test")}
assert sets["train"].isdisjoint(sets["validation"] | sets["test"])
assert sets["validation"].isdisjoint(sets["test"])

cfd_log = pd.read_csv(ROOT / "results/logs/cfd_generation.csv")
transfer_log = pd.read_csv(ROOT / "results/logs/mesh_transfer.csv")
if not set(reynolds) <= set(cfd_log.reynolds) & set(transfer_log.reynolds):
    raise RuntimeError("Incomplete CFD or transfer log")
if not cfd_log["converged"].astype(bool).all():
    raise RuntimeError("Non-converged CFD case present")

u_fields, v_fields, p_fields, manifest = [], [], [], []
for re in reynolds:
    mesh_path = ROOT / f"data/raw/cfd/mesh_Re_{re}.msh"
    solution_path = ROOT / f"data/raw/cfd/solution_Re_{re}.txt"
    mesh = load_mesh(mesh_path)
    areas = mesh.triangle_areas
    if areas.min() <= 0:
        raise RuntimeError(f"Degenerate mesh at Re={re}")
    u = load_ff_vector(ROOT / f"data/processed/fields/u_Re_{re}.txt")
    v = load_ff_vector(ROOT / f"data/processed/fields/v_Re_{re}.txt")
    p = load_ff_vector(ROOT / f"data/processed/fields/p_Re_{re}.txt")
    u_fields.append(u); v_fields.append(v); p_fields.append(p)
    cfd_row = cfd_log[cfd_log.reynolds == re].iloc[0]
    transfer_row = transfer_log[transfer_log.reynolds == re].iloc[0]
    split_name = next(name for name, values in sets.items() if int(re) in values)
    manifest.append({
        "reynolds": int(re), "split": split_name, "converged": bool(cfd_row.converged),
        "post_adapt_residual": cfd_row.post_adapt_residual,
        "cfd_cpu_seconds": cfd_row.cpu_seconds,
        "source_vertices": mesh.vertices.shape[0], "source_triangles": mesh.triangles.shape[0],
        "source_mixed_ndof": int(transfer_row.source_mixed_ndof),
        "target_p2_ndof": int(transfer_row.target_p2_ndof), "target_p1_ndof": int(transfer_row.target_p1_ndof),
        "minimum_triangle_area": float(areas.min()), "maximum_triangle_area": float(areas.max()),
        "source_velocity_l2": transfer_row.source_velocity_l2, "target_velocity_l2": transfer_row.target_velocity_l2,
        "mesh_sha256": digest(mesh_path), "solution_sha256": digest(solution_path),
    })

u_fields, v_fields, p_fields = map(np.vstack, (u_fields, v_fields, p_fields))
if len({array.shape[1] for array in (u_fields, v_fields)}) != 1:
    raise RuntimeError("Common velocity vectors do not share one length")
velocity = np.concatenate((u_fields, v_fields), axis=1)
x_p2 = load_ff_vector(ROOT / "data/processed/operators/x_p2.txt")
y_p2 = load_ff_vector(ROOT / "data/processed/operators/y_p2.txt")
x_p1 = load_ff_vector(ROOT / "data/processed/operators/x_p1.txt")
y_p1 = load_ff_vector(ROOT / "data/processed/operators/y_p1.txt")
if velocity.shape[1] != 2 * x_p2.size or p_fields.shape[1] != x_p1.size:
    raise RuntimeError("Dataset/operator shape mismatch")

for operator in ("mass_p2", "shear_mass_p2", "kxx_p2", "kyy_p2", "kxy_p2"):
    if load_ff_matrix(ROOT / f"data/processed/operators/{operator}.ffmat").shape != (x_p2.size, x_p2.size):
        raise RuntimeError(f"Bad operator shape: {operator}")

np.savez_compressed(
    ROOT / "data/processed/dataset.npz",
    reynolds=reynolds, velocity=velocity, pressure=p_fields,
    x_p2=x_p2, y_p2=y_p2, x_p1=x_p1, y_p1=y_p1,
)
pd.DataFrame(manifest).to_csv(ROOT / "data/processed/case_manifest.csv", index=False)
(ROOT / "data/processed/dataset_metadata.json").write_text(json.dumps({
    "number_of_cases": len(reynolds), "velocity_shape": list(velocity.shape), "pressure_shape": list(p_fields.shape),
    "split": split, "common_mesh_reynolds": config["data"]["common_mesh_reynolds"],
    "assembly_rule": "one row per Reynolds; velocity columns are [common P2 u | common P2 v]",
}, indent=2), encoding="utf-8")
print(f"Dataset assembled: velocity={velocity.shape}, pressure={p_fields.shape}")
