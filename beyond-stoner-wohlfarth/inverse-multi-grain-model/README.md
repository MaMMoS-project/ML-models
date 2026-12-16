# INVERSE ML surrogate model for micromagnetic simulations — 80 nm eight-grain cube (Beyond Stoner–Wohlfarth)

This is the **inverse** multigrain surrogate: it predicts the **intrinsic** material parameters
`Ms, A, K1` **from** the **extrinsic** magnetic properties `Hc, Mr, (BH)max` — the reverse of the
forward multigrain model. It is trained on the same multigrain dataset; only the input/output
roles are swapped (plus the downstream changes the swap requires, see below).


## Current version of model
v1.0


## 0. Installation
Install the dependencies in `requirements.txt` (scikit-learn, mammos-entity / mammos-units,
skl2onnx, onnxruntime, forestci, …). In addition PyTorch, compatible with your system, must be
installed — it is used for the neural network and will run the NN hyper-parameter search on a
GPU automatically if one is available (CPU otherwise).

## Training data generation

The training data are micromagnetic simulations of an **80 nm cubic multigrain volume
containing eight grains**, discretised with a finite-element mesh control size of **2 nm**.
Each grain is assigned an independently and isotropically sampled uniaxial easy-axis
direction. The micromagnetic energy comprises isotropic exchange (constant `A`), uniaxial
anisotropy (constant `K1`), the demagnetizing field (saturation magnetization `Ms`), and the
Zeeman term with applied field `Hext` along the fixed direction
`h = (0, 0.01745, 0.99984)` (≈1° off the z-axis). A *material point* is a triple `(A, K1, Ms)`.

**Descending-branch (path-following) curves.** The system is initialised with a uniform
magnetization along `ez` at a high positive field; the field is then decreased stepwise and
the magnetization relaxed at each value. Two field protocols are used (`B = mu0*H`,
`B_K = 2*mu0*K1/Js`):

- **a) K1-scaled:** `B_ext = B_K * {+1.5 ... 0 ... -1.5}`, step `-3*B_K/400` (401 field points).
- **b) fixed range:** `B_ext = {+5 ... 0 ... -5} T`, step `-5 mT` (2001 field points).

**Ensemble averaging.** For each material point the *same fixed ensemble of ten* multigrain
structures is simulated; the ten magnetization curves are averaged arithmetically, and the
extrinsic properties **`Hc`, `Mr`, `(BH)max`** are extracted from the ensemble-averaged curve
(`Hc`, `Mr` use the external-field convention).

**Parameter study.** 12,012 material points `(A, K1, Ms)` are taken from the previous
Beyond Stoner–Wohlfarth (BSW) study, sampled from linear-uniform (points 1–8,008) or
log-uniform (points 8,009–12,012) distributions, and accepted only if
`l_A = sqrt(2A/(mu0*Ms^2)) >= 1 nm` and `l_K = sqrt(A/K1) >= 1 nm`.

**Fused dataset.** Protocol a) produced negative remanence in part of the soft-magnetic range
(criterion `Mmax/Ms < 0.95`, 2,433 points); those points were re-simulated with the more
robust protocol b). The delivered file therefore **fuses 9,579 points from protocol a) with
2,433 points from protocol b) → 12,012 material points** in total. This is the ML training
input: [data/multigrain_cube_80nm_8grains_fused.csv](data/multigrain_cube_80nm_8grains_fused.csv).
The data are **identical** to the forward multigrain model; the **inverse** model simply learns the
reverse mapping — **extrinsic inputs `Hc, Mr, BHmax` → intrinsic targets `Ms, A, K1`**.

See [`data/multigrain_summary_documentation.pdf`](data/multigrain_summary_documentation.pdf)
for the full description and the known limitations (ensemble of ten structures not checked for
convergence; the 2 nm mesh is coarser than `l_A`/`l_K` over part of the accepted parameter
space; no mesh-convergence study). Data-generation code:
https://github.com/MaMMoS-project/multigrain_data_generation


## 1. Analyze Magnetic Data

Run:

```
python3 -m scripts.analyze_magnetic_data

```
```mermaid
flowchart LR

    subgraph cluster_0["1. Analyze Magnetic Data"]
        direction TB

        A0["./data/multigrain_cube_80nm_8grains_fused.csv"] --> B0["python3 -m scripts.analyze_magnetic_data"]

        B0 --> O1["./plots/*.png<br/>analysis plots"]
        B0 --> O2["./plots/inverse_supervised_hardsoft_clustering_model.pkl"]
        B0 --> O3["./plots/inverse_supervised_hardsoft_clustering_pipeline.joblib / .onnx"]
        B0 --> O4["./plots/inverse_supervised_metrics.txt"]
    end
```

NEEDS:
- ./data/multigrain_cube_80nm_8grains_fused.csv

OUTPUT:
- stdout
- ./plots/*.png  # analysis plots (inc. inverse_3d_parameter_space.png)
- ./plots/inverse_supervised_hardsoft_clustering_model.pkl
- ./plots/inverse_supervised_hardsoft_clustering_pipeline.joblib / .onnx
- ./plots/inverse_supervised_metrics.txt

The ensemble-averaged dataset separates into two groups by the dimensionless remanence ratio Mr/Ms — hard magnets (Mr/Ms high) and soft magnets (Mr/Ms low, near 0). The hard/soft **label** is unchanged from the forward model (found by clustering on Mr/Ms; hard ⇔ Mr/Ms > 0.4). In the **inverse** model, however, the classifier must route from the **extrinsic inputs** `Hc, Mr, BHmax` alone — the forward physics feature `log_Q = log(2·K1/(mu0·Ms^2))` is **not available**, because `Ms` and `K1` are now *outputs*. The default classifier is therefore a supervised random forest trained on `Hc, Mr, BHmax` (no `log_Q`); it predicts the class from the extrinsic properties alone, so a material is routed to the correct specialist model without any simulation at inference time. The inverse clustering artifacts are written with an `inverse_` prefix (e.g. `inverse_supervised_hardsoft_clustering_pipeline.onnx`).

- Cluster 0 = soft magnetic materials
- Cluster 1 = hard magnetic materials


## 2. Model Training

Five regressors are trained — linear regression (LR), LASSO, a random forest (RF), a Gaussian process (GP) and a fully connected neural network (FCNN) — to predict the **intrinsic properties `Ms, A, K1` from the extrinsic properties `Hc, Mr, (BH)max`** (the inverse mapping). Separate regressors are trained for the hard cluster, the soft cluster, and the full (`all`) dataset.

Hyper-parameters are selected by cross-validation: RF and LR by grid search, the NN (hidden width / epochs / learning rate / batch size) and the GP (kernel type / length-scale / alpha, searched on a random subsample because a GP fit is O(n^3)) by a CV grid search, and LASSO by its built-in CV. The targets are `log1p`-transformed for training, so metrics are computed in **log space** by default (in `results/overall_results.json`), consistent with the forward pipeline. *(These optimisation features are inherited from the forward multigrain model and operate unchanged in the inverse direction.)*

Optionally, **physical-unit metrics** (here A/m for `Ms`; J/m for `A`; J/m^3 for `K1`) can additionally be reported by inverting the transform (`expm1`). Set `evaluation.report_physical: true` in the config (default `false`); when on, `overall_results.json` gains `*_physical` metric blocks (overall and per target) and the two artefacts below also carry physical R^2.

Two extra validation artefacts are also written: `results/robustness_cv.json` (repeated-K-fold R^2 mean ± std per model — log, plus physical when `report_physical` is on) and `results/routing_eval.json` (single all-data model vs. hard routing vs. soft routing by the classifier probability, plus the classifier accuracy and misroute counts).

Run:

```
python3 -m scripts.train_model --config config/ml_config_test.yaml
```

```mermaid
flowchart LR

    subgraph cluster_1["2. Train Model"]
        direction TB

        A1["./data/multigrain_cube_80nm_8grains_fused.csv"] --> B1["python3 -m scripts.train_model --config config/ml_config_test.yaml"]
        A2["./plots/ (outputs from Step 1)"] --> B1

        B1 --> O1["./results/models"]
        B1 --> O2["./results/plots"]
        B1 --> O3["./results/overall_results.json<br/>(log-space; physical if report_physical)"]
        B1 --> O4["./results/robustness_cv.json"]
        B1 --> O5["./results/routing_eval.json"]
    end
```

NEEDS:
- ./data/multigrain_cube_80nm_8grains_fused.csv
- output files ./plots/ of 1

OUTPUT:
- stdout
- ./results/models
- ./results/plots
- ./results/overall_results.json   # per-model metrics, log space (+ physical if report_physical)
- ./results/robustness_cv.json     # repeated-K-fold R^2 mean ± std (log; + physical if report_physical)
- ./results/routing_eval.json      # single vs. hard vs. soft routing + classifier accuracy

## 3. Metric Plots
Run:

```
python3 scripts/plot_metrics.py results
```

```mermaid
flowchart LR

    subgraph cluster_2["3. Generate Metrics Tables"]
        direction TB

        A3["./results/ (outputs from Step 2)"] --> B2["python3 scripts/plot_metrics.py results"]

        B2 --> O1["./results/metrics_tables"]
    end
```

NEEDS:
- ./results of 2.

OUTPUT:
- stdout
- ./results/metrics_tables

## Results

After the inverse target-scaling fix (per-output target standardisation for the NN; a robust
noise/jitter `alpha` for the GP), the three strong regressors -- Random Forest (RF), Neural
Network (NN) and Gaussian Process (GP) -- perform comparably in the inverse direction (overall
test R2 ~ 0.86-0.87). `Ms` and `K1` are recovered excellently; the exchange constant `A` is only
weakly recoverable (R2 ~ 0.5-0.8) because the extrinsic properties barely constrain it -- an
identifiability limit of the inverse problem, not a model defect (the same across all models).

The deployed ("best") model is the **random forest** (selected per cluster into
`results/best_model_cluster{0,1}`, which the ONNX inference pipeline loads). NN and GP are now
comparable alternatives but are intentionally not deployed. Metrics below are log-space test R2
(the default; set `evaluation.report_physical: true` for physical-unit metrics).

### Overall test R2 (log space)

| Model | all | soft (cluster0) | hard (cluster1) |
| ----- | --: | --: | --: |
| random_forest     | 0.859 | 0.897 | 0.831 |
| neural_network    | 0.867 | 0.910 | 0.844 |
| gaussian_process  | 0.868 | 0.906 | 0.845 |
| linear_regression | 0.795 | 0.826 | 0.814 |
| lasso_lars        | 0.625 | 0.612 | 0.656 |

### Per-target test R2 (log space; soft / hard)

| Target | RF | NN | GP |
| ------ | --: | --: | --: |
| Ms (A/m)   | 0.981 / 0.998 | 0.984 / 0.997 | 0.984 / 0.999 |
| K1 (J/m^3) | 0.963 / 0.993 | 0.968 / 0.992 | 0.967 / 0.994 |
| A (J/m)    | 0.747 / 0.503 | 0.777 / 0.542 | 0.767 / 0.544 |

### Robustness and routing

- Repeated-CV R2 (log, mean +/- std): RF 0.858 +/- 0.004, NN 0.869 +/- 0.003, GP 0.857 +/- 0.002 -- all stable.
- Hard/soft routing: the classifier is 99.7 % accurate; routing lifts the single all-model RF from
  0.859 to 0.913 (hard routing), and soft routing ties it (0.912) -- so the hard decision is sufficient
  and soft routing is not needed.


## 4. Inference

Given the extrinsic properties `(Hc, Mr, BHmax)`, the hard/soft classifier (which routes from
those extrinsic inputs) selects the matching specialist model, which predicts the intrinsic
properties `Ms, A, K1` of the 80 nm eight-grain ensemble — no micromagnetic simulation is run at
inference time. Routing is the hard 0/1 decision (there is no soft/probabilistic blending in the
inverse pipeline). The ~1 % simulation error is treated as **input noise** and propagated by
Monte-Carlo (`calculate_intrinsic_properties`, `n_mc` draws → 16th/84th-percentile `Ms_lo/Ms_hi …`
bands around each prediction).

The deployed pipeline lives in `scripts/load_onnx_models.py`
(`classify_magnetic_material(Hc, Mr, BHmax)` → per-class regressor → `calculate_intrinsic_properties`).
A single-point demo is built into its `__main__` (there is no `predict.py` in the inverse model):

```
python3 scripts/load_onnx_models.py
```


## 5. Held-out validation

The train/test metrics above already hold out 20 % of the data per split, but the deployed
models are fit on the rest of that same file, so no slice of it is fully unseen. For a genuine,
in-distribution generalisation check, `scripts/validate_holdout.py` carves the fused dataset
into a **held-in** and a **disjoint held-out** set, **retrains** the full deployed inverse pipeline
(hard/soft classifier + per-cluster random-forest regressors) on the **held-in set only**, then
validates on the **held-out set** through the end-to-end inverse inference path (hard/soft
classifier routing from `Hc, Mr, BHmax` → per-class RF on `log1p(Hc, Mr, BHmax)` → `expm1` →
`Ms, A, K1`), reporting **physical-unit** statistics and a parity plot.

```
python3 -m scripts.validate_holdout            # 20% held out, seed 42
python3 -m scripts.validate_holdout --frac 0.2 --seed 7
```

- By default it **reuses the original run's per-split best hyper-parameters** (from
  `results/overall_results.json`) so the held-out models carry the *deployed* configuration;
  pass `--research` to instead re-run the full grid search on the held-in set, or
  `--orig-results <path>` to point at a different source run.
- It writes everything under `validation_holdout/` (the split files, retrained `results/` and
  `plots/`, `stats.csv`, `parity.png`) and **never touches the deployed `results/`/`plots/`**.
- Unlike `scripts/validate_fresh_v1.py` — which validates against the single-grain
  `data/magnetic_materials.csv` and is therefore a *cross-domain* test (single-grain truth vs.
  multigrain inverse model, expected to disagree) — this check stays inside the multigrain domain
  and is the meaningful generalisation estimate for the inverse surrogate (per-target physical R²
  and median relative error on `Ms, A, K1`).

### Per-target results (held-out, physical units)

A representative run (20 % held out, seed 42; 2,401 unseen points, retrained on the held-in 80 %):

| Target (intrinsic) | R² | R²(log) | Median rel. error | MAE |
| --- | --: | --: | --: | --- |
| Spontaneous magnetisation `Ms` | **0.994** | 0.996 | **2.0 %** | 4.4×10⁴ A/m |
| Anisotropy constant `K1` | **0.993** | 0.979 | **7.4 %** | 1.4×10⁵ J/m³ |
| Exchange stiffness `A` | **0.595** | 0.595 | 20.5 % | 1.4×10⁻¹² J/m |

`Ms` and `K1` generalise excellently on unseen data (2 % and 7 % median error); `A` is only weakly
recoverable (~20 %), the identifiability limit of the inverse problem — the extrinsic properties
barely constrain the exchange stiffness. The hard/soft classifier routes the held-out points with
**98.0 %** accuracy.

`scripts/load_onnx_models.py` is the deployed inverse inference pipeline (ONNX) that both validation
scripts reuse: it loads the inverse hard/soft classifier from `plots/`
(`inverse_supervised_hardsoft_clustering_pipeline.onnx`) and the per-cluster regressors from
`results/models/`. (There is no validate-inputs classifier or in-module training-volume gate in the
inverse pipeline; `validate_fresh_v1.py`/`validate_holdout.py` compute the extrinsic-input bounds
themselves.)