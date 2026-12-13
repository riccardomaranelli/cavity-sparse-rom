# cavity-sparse-rom

Reconstruction of the steady base flow of a 2-D open cavity from a few noisy velocity
sensors, and assessment of the reconstructed flows through their linear stability.

The study compares gappy POD with two neural networks that treat the sensors as a set (Deep
Sets and self-attention). Since the eigenvalues depend on the gradients of the base flow, the
attention network is also trained with a loss on velocity gradients. The Reynolds number is
never an input of the reconstruction.

![Base flow, reconstruction, error and growth rate](docs/overview.png)

## Model

- **Flow**: steady incompressible Navier–Stokes, `Re = U D / nu`, geometry from Barbagallo,
  Sipp & Schmid ([JFM 2009](https://doi.org/10.1017/S0022112009991418)). 27 base flows from
  `Re = 1000` to `14000`, split by Reynolds number into 15 training, 6 validation and 6 test
  cases, plus two extra flows (`Re = 2750`, `10750`) for the stability check.
- **Sensors**: 16, 32 or 64 values `(x, y, u, v)`, with up to 5% noise, 25% missing sensors
  and five spatial distributions.
- **Reduced basis**: POD of the training flows in the finite-element inner product,
  `U ≈ U_ref + Σ a_k φ_k`. Every method predicts the coefficients `a_k` from the sensors.
- **Loss**: `‖Û − U‖²_M / E_M + β ‖Û − U‖²_K / E_K`, with `M` the mass matrix and `K` the
  stiffness matrix; `β` is chosen on the validation set.
- **Stability**: `A(U, Re) q = λ B q`. Growth rate, frequency and mode shape of each
  reconstructed flow are compared with those of the CFD flow.

## Run

Python 3.10–3.12 and [FreeFEM](https://freefem.org) 4.6, sequential.

```bash
pip install -r requirements.txt
python run_all.py
```

The pipeline starts from the cavity geometry and computes meshes, base flows, training,
stability and figures. `--list` shows the steps, `--from <step>` resumes from one of them,
`--freefem <path>` sets the FreeFEM executable. Outputs are written to `data/`, `models/` and
`results/`.

## Layout

```
config/project.yaml   data split, sensors, architectures, training settings
freefem/              base flows, FEM operators, Newton, stability
cavity_sparse/        FreeFEM readers, POD, networks, training
scripts/              dataset, training, evaluation, figures
docs/                 README figure
run_all.py            full pipeline
tests/                checks on the generated data and models
```

A reconstructed flow is not an exact steady solution, so its spectrum is a diagnostic until the
field has been corrected with Newton (`06_newton_warmstart.edp`).
