# Multigrain Data Generation — Documentation

*Transcribed from `../data/multigrain_summary_documentation.pdf` (dated October 13, 2026),
which is the authoritative source. Data-generation code:*
<https://github.com/MaMMoS-project/multigrain_data_generation>

The training data for this surrogate model are micromagnetic simulations of a cubic
multigrain volume. Each simulation yields a descending magnetization curve from which the
extrinsic magnetic properties are extracted.

> **Note (inverse model).** The dataset is **identical** to the forward multigrain model's
> (`data/multigrain_cube_80nm_8grains_fused.csv`); the data generation is unchanged. This
> **inverse** model simply learns the **reverse mapping** — predicting the intrinsic
> parameters `(Ms, A, K1)` from the extrinsic properties `(Hc, Mr, (BH)max)` — rather than the
> forward `(Ms, A, K1) → (Hc, Mr, (BH)max)`.


## Simulation setup

### Geometry
- Cubic multigrain volume with **80 nm side length**.
- Finite-element mesh control-size parameter of **2 nm**.
- A cube consists of **eight grains**, where each grain has an independently and
  isotropically sampled uniaxial easy-axis direction.

### Energy terms
- Isotropic exchange interaction with exchange constant `A`.
- Uniaxial anisotropy with anisotropy constant `K1`.
- Demagnetization energy with saturation magnetization `Ms`.
- Zeeman interaction with applied field value `Hext` and fixed field direction
  `h = (0, 0.01745, 0.99984)`.
- A **material point** is defined as the triple `(A, K1, Ms)`.

### Path-following magnetization-curve simulation
- The system is initialized with a uniform magnetization in the `ez` direction.
- The applied field value `Hext` is initialized at a positive high-field value.
- The applied field value is decreased stepwise, and the magnetization is relaxed at each
  fixed field value.
- The simulations follow either of the two field protocols listed below
  (`Bext = mu0*Hext`, `B_K = mu0*H_K`):
  - **a)** `B_ext = B_K * {+1.5, ..., 0, ..., -1.5}`, `dB_ext = -3*B_K/400`,
    with `B_K = 2*mu0*K1/Js` — **401 field points**.
  - **b)** `B_ext = {+5, ..., 0, ..., -5} T`, `dB_ext = -0.005 T` — **2,001 field points**.

### Ensemble simulation
- For every material point `(A, K1, Ms)`, the **same fixed ensemble of ten** multigrain
  structures is simulated.
- The ten magnetization curves are **averaged arithmetically** to the ensemble-averaged
  curve.
- The extrinsic parameters `(Mr, Hc, (BH)max)` are extracted from the ensemble-averaged
  curve.

### Parameter study
- The procedure is repeated for **12,012 material points** `(A, K1, Ms)`.
- The parameters are taken from the previous Beyond Stoner–Wohlfarth simulation study.
- The parameters were independently sampled from either **linear-uniform** or
  **log-uniform** distributions.
- Sampled points were accepted if
  `l_A = sqrt(2A / (mu0*Ms^2)) >= 1 nm` **and** `l_K = sqrt(A/K1) >= 1 nm`.
- Material points **1 to 8,008** belong to the linear-uniform batch.
- Material points **8,009 to 12,012** belong to the log-uniform batch.


## Limitations

### Two field protocols
- Field protocol **a)** led to results with negative remanence, especially in the
  soft-magnetic-like parameter range.
- These results were characterized within the criterion `Mmax/Ms < 0.95`, which are
  **2,433 material points**.
- The 2,433 material points were simulated again with field protocol **b)**; negative
  remanences did not occur.

### Limited ensemble convergence
- The ensemble average is based on **ten fixed grain structures**.
- Convergence with respect to the ensemble size has **not** been established.

### Mesh-size limitation
- The **2 nm** mesh is coarser than `l_A` or `l_K` for part of the accepted parameter space.
- A mesh convergence study has **not** been conducted.
- A dedicated mesh-convergence study was outside the scope of the present data-generation
  campaign.


## Dataset

### Summary file (on keeper)
The summarized result consists of:
- `(12,012 - 2,433) = 9,579` material points with field protocol **a)**, and
- `2,433` material points with field protocol **b)**.

Filename on keeper: **`multigrain_cube_80nm_8grains_fused.csv`**
(local copy: [`../data/multigrain_cube_80nm_8grains_fused.csv`](../data/multigrain_cube_80nm_8grains_fused.csv)).
This file includes the intrinsic (`Ms, A, K1`) and extrinsic (`Hc, Mr, (BH)max`) parameters
for training the AI model.

### Additional backup files (on keeper)
- `.../hysteresis_data/base_structures.zip` — ten multigrain structures.
- `.../hysteresis_data/bsw_full12012.zip` — magnetization-curve data from field protocol a).
- `.../hysteresis_data/bsw_soft_magnets2433.zip` — magnetization-curve data from field
  protocol b).
- `.../hysteresis_data/bsw_intrinsic_manifest.csv` — intrinsic parameters from the prior BSW
  study.


## Regeneration of the training data
To recreate the training data, use the data-generation code at
<https://github.com/MaMMoS-project/multigrain_data_generation>. See that repository for the
micromagnetic solver, the ensemble/structure generation, and the exact software requirements.
