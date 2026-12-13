"""Run the whole pipeline, from the cavity geometry to the final figures.

    python run_all.py                        # everything
    python run_all.py --list                 # show the steps
    python run_all.py --from train           # resume from a step
    python run_all.py --only evaluate        # a single step
    python run_all.py --freefem /path/to/FreeFem++

FreeFEM is the plain sequential executable (no MPI, no PETSc). It is looked up in this
order: --freefem, the FREEFEM environment variable, the PATH, the Windows default folder.
"""

from __future__ import annotations

import argparse
import os
import shutil
import subprocess
import sys
from pathlib import Path
from time import perf_counter

ROOT = Path(__file__).resolve().parent
FOLDERS = ["data/raw/cfd", "data/processed/fields", "data/processed/operators", "data/predictions",
           "data/warmstart", "models/gradient_loss", "results/tables", "results/figures",
           "results/logs", "results/stability/modes"]
STEPS = [
    ("seed", "freefem/01_base_flow_Re1000.edp", "mesh and first base flow, Re=1000"),
    ("sweep", "freefem/02_cfd_sweep.edp", "base flows up to Re=14000"),
    ("confirmation", "freefem/03_confirmation_cases.edp", "base flows at Re=2750 and 10750"),
    ("transfer", "freefem/04_transfer_to_common_mesh.edp", "interpolation on the Re=14000 mesh"),
    ("operators", "freefem/05_export_operators.edp", "mass, stiffness and boundary matrices"),
    ("dataset", "scripts/01_assemble_dataset.py", "snapshot matrix"),
    ("observations", "scripts/02_make_observations.py", "POD and sparse sensor sets"),
    ("train", "scripts/03_train_models.py", "gappy POD, Deep Sets, attention"),
    ("evaluate", "scripts/04_evaluate.py", "errors on the test Reynolds numbers"),
    ("gradient", "scripts/05_train_gradient_loss.py", "attention with velocity + gradient loss"),
    ("fields", "scripts/06_export_stability_fields.py", "reconstructed fields for FreeFEM"),
    ("warmstart", "freefem/06_newton_warmstart.edp", "Newton from the reconstruction"),
    ("stability", "freefem/07_stability.edp", "eigenvalues of CFD and reconstructed flows"),
    ("analysis", "scripts/07_analyze_stability.py", "mode tracking and spectra"),
    ("figures", "scripts/08_make_figures.py", "gradient-loss and field figures"),
]


def find_freefem(explicit: str | None) -> str:
    candidates = [explicit, os.environ.get("FREEFEM"), shutil.which("FreeFem++"),
                  r"C:\Program Files (x86)\FreeFem++\FreeFem++.exe"]
    for candidate in candidates:
        if candidate and Path(candidate).is_file():
            return str(candidate)
    raise SystemExit("FreeFem++ not found: pass --freefem or set the FREEFEM environment variable")


def main() -> None:
    names = [name for name, _, _ in STEPS]
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--freefem", help="FreeFem++ executable")
    parser.add_argument("--from", dest="start", choices=names, default=names[0])
    parser.add_argument("--only", choices=names)
    parser.add_argument("--list", action="store_true")
    args = parser.parse_args()
    if args.list:
        for name, script, description in STEPS:
            print(f"{name:13s} {script:42s} {description}")
        return

    for folder in FOLDERS:
        (ROOT / folder).mkdir(parents=True, exist_ok=True)
    selected = [step for step in STEPS if step[0] == args.only] if args.only else STEPS[names.index(args.start):]
    freefem = find_freefem(args.freefem) if any(s[1].endswith(".edp") for s in selected) else None
    environment = {**os.environ, "OMP_NUM_THREADS": "1", "MKL_NUM_THREADS": "1", "OPENBLAS_NUM_THREADS": "1"}
    for name, script, description in selected:
        print(f"[{name}] {description}", flush=True)
        # -nw: no graphics window; -ne: do not echo the script in the log.
        command = [freefem, "-nw", "-ne", script] if script.endswith(".edp") else [sys.executable, script]
        log = ROOT / f"results/logs/{name}.log"
        begin = perf_counter()
        with log.open("w", encoding="utf-8") as stream:
            code = subprocess.run(command, cwd=ROOT, env=environment, stdout=stream,
                                  stderr=subprocess.STDOUT).returncode
        if code:
            raise SystemExit(f"[{name}] failed with exit code {code}: see {log}")
        print(f"[{name}] done in {perf_counter()-begin:.0f} s", flush=True)


if __name__ == "__main__":
    main()
