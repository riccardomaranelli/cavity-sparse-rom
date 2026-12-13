from __future__ import annotations

import json
import sys
import unittest
from pathlib import Path

import numpy as np
import scipy.sparse as sp
import torch
import yaml


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from cavity_sparse.io import load_ff_matrix, load_mesh  # noqa: E402
from cavity_sparse.models import SparseReconstructor  # noqa: E402


class SparseProjectTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.config = yaml.safe_load((ROOT / "config/project.yaml").read_text(encoding="utf-8"))
        cls.pod = np.load(ROOT / "models/velocity_pod.npz")
        cls.prep = json.loads((ROOT / "models/preprocessing.json").read_text(encoding="utf-8"))

    def test_reynolds_splits_have_no_leakage(self):
        sets = [set(self.config["data"][key]) for key in
                ("train_reynolds", "validation_reynolds", "test_reynolds")]
        self.assertTrue(sets[0].isdisjoint(sets[1] | sets[2]))
        self.assertTrue(sets[1].isdisjoint(sets[2]))
        for name, expected in zip(("train", "validation", "test"), sets):
            observations = np.load(ROOT / f"data/processed/observations_{name}.npz")
            self.assertEqual(set(observations["reynolds"].tolist()), expected)

    def test_common_mesh_and_pod_mass_orthonormality(self):
        mesh = load_mesh(ROOT / "data/raw/cfd/mesh_Re_14000.msh")
        self.assertGreater(mesh.triangle_areas.min(), 0.0)
        m2 = load_ff_matrix(ROOT / "data/processed/operators/mass_p2.ffmat")
        mass = sp.block_diag((m2, m2), format="csr")
        modes = self.pod["modes"]
        np.testing.assert_allclose(modes.T@(mass@modes), np.eye(modes.shape[1]), atol=3e-8, rtol=3e-8)

    def test_padding_and_sensor_indices_are_consistent(self):
        data = np.load(ROOT / "data/processed/observations_test.npz")
        self.assertTrue(np.all(data["mask"].sum(axis=1) == data["observed_sensors"]))
        self.assertTrue(np.all(data["sensor_indices"][~data["mask"]] == -1))
        self.assertTrue(np.all(data["features"][~data["mask"]] == 0.0))
        self.assertTrue(np.all(data["observed_sensors"] >= 4))

    def test_deepsets_and_attention_are_permutation_invariant(self):
        data = np.load(ROOT / "data/processed/observations_validation.npz")
        features = torch.as_tensor(data["features"][:4], dtype=torch.float32)
        mask = torch.as_tensor(data["mask"][:4], dtype=torch.bool)
        permutation = torch.randperm(features.shape[1], generator=torch.Generator().manual_seed(123))
        for family in ("deepsets", "attention"):
            selection = json.loads((ROOT / "models/selection.json").read_text(encoding="utf-8"))
            cfg = selection["selected_models"][family]
            model = SparseReconstructor(int(self.pod["rank"]), cfg["embedding"], cfg["kind"],
                                        cfg["heads"], cfg["blocks"])
            model.load_state_dict(torch.load(ROOT / f"models/{family}_seed_20261009.pt", weights_only=True))
            model.eval()
            with torch.no_grad():
                original = model(features, mask)
                permuted = model(features[:, permutation], mask[:, permutation])
            torch.testing.assert_close(original, permuted, rtol=2e-5, atol=2e-6)

    def test_padding_values_do_not_affect_output(self):
        data = np.load(ROOT / "data/processed/observations_validation.npz")
        features = torch.as_tensor(data["features"][:3], dtype=torch.float32)
        mask = torch.as_tensor(data["mask"][:3], dtype=torch.bool)
        changed = features.clone()
        changed[~mask] = 1234.5
        selection = json.loads((ROOT / "models/selection.json").read_text(encoding="utf-8"))
        cfg = selection["selected_models"]["attention"]
        model = SparseReconstructor(int(self.pod["rank"]), cfg["embedding"], cfg["kind"],
                                    cfg["heads"], cfg["blocks"])
        model.load_state_dict(torch.load(ROOT / "models/attention_seed_20261009.pt", weights_only=True))
        model.eval()
        with torch.no_grad():
            torch.testing.assert_close(model(features, mask), model(changed, mask), rtol=0, atol=0)

    def test_saved_model_round_trip(self):
        selection = json.loads((ROOT / "models/selection.json").read_text(encoding="utf-8"))
        cfg = selection["selected_models"]["deepsets"]
        first = SparseReconstructor(int(self.pod["rank"]), cfg["embedding"], cfg["kind"],
                                    cfg["heads"], cfg["blocks"])
        second = SparseReconstructor(int(self.pod["rank"]), cfg["embedding"], cfg["kind"],
                                     cfg["heads"], cfg["blocks"])
        state = torch.load(ROOT / "models/deepsets_seed_20261010.pt", weights_only=True)
        first.load_state_dict(state); second.load_state_dict(state)
        data = np.load(ROOT / "data/processed/observations_test.npz")
        x = torch.as_tensor(data["features"][:5], dtype=torch.float32)
        mask = torch.as_tensor(data["mask"][:5], dtype=torch.bool)
        first.eval(); second.eval()
        with torch.no_grad():
            torch.testing.assert_close(first(x, mask), second(x, mask), rtol=0, atol=0)


if __name__ == "__main__":
    unittest.main()
