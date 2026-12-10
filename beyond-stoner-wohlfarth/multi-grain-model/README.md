# ML surrogate model for micromagnetic simulations — 80 nm eight-grain cube (Beyond Stoner–Wohlfarth)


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
input: [data/multigrain_cube_80nm_8grains_fused.csv](data/multigrain_cube_80nm_8grains_fused.csv)
(intrinsic inputs `Ms, A, K1` → extrinsic targets `Hc, Mr, BHmax`).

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
        B0 --> O2["./plots/supervised_clustering_model.pkl"]
        B0 --> O3["./plots/supervised_clustering_pipeline.joblib"]
        B0 --> O4["./plots/supervised_metrics.txt"]
    end
```

NEEDS:
- ./data/multigrain_cube_80nm_8grains_fused.csv

OUTPUT:
- stdout
- ./plots/*.png  # analysis plots
- ./plots/supervised_clustering_model.pkl
- ./plots/supervised_clustering_pipeline.joblib
- ./plots/supervised_metrics.txt

The ensemble-averaged dataset separates into two groups by the dimensionless remanence ratio Mr/Ms — hard magnets (Mr/Ms high) and soft magnets (Mr/Ms low, near 0). The underlying physical discriminant is the quality factor `Q = 2·K1 / (mu0·Ms^2)` (hard ⇔ `Q` greater than ~1), which the classifier uses as a `log_Q` feature. The hard/soft label is found by clustering on Mr/Ms, and a classifier (the default is a supervised random forest trained on the intrinsic properties `Ms, A, K1` and `log_Q`) then predicts the class from intrinsic properties alone, so no simulation is needed at inference time to route a material to the correct specialist model.

- Cluster 0 = soft magnetic materials
- Cluster 1 = hard magnetic materials


## 2. Model Training

Five regressors are trained — linear regression (LR), LASSO, a random forest (RF), a Gaussian process (GP) and a fully connected neural network (FCNN) — to predict the extrinsic properties `Hc, Mr, (BH)max` from the intrinsic properties `Ms, A, K1`. Separate regressors are trained for the hard cluster, the soft cluster, and the full (`all`) dataset.

Hyper-parameters are selected by cross-validation: RF and LR by grid search, the NN (hidden width / epochs / learning rate / batch size) and the GP (kernel type / length-scale / alpha, searched on a random subsample because a GP fit is O(n^3)) by a CV grid search, and LASSO by its built-in CV. The targets are `log1p`-transformed for training, so metrics are computed in **log space** by default (in `results/overall_results.json`), consistent with the single-grain pipeline.

Optionally, **physical-unit metrics** (A/m for `Hc`, `Mr`; J/m^3 for `(BH)max`) can additionally be reported by inverting the transform (`expm1`). Set `evaluation.report_physical: true` in the config (default `false`); when on, `overall_results.json` gains `*_physical` metric blocks (overall and per target) and the two artefacts below also carry physical R^2.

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

## Results Soft Magnets

### Results for target Hc (A/m)

| Model             | Split |  MAPE |    R² | Adj. R² |   MSE |   Gini |   MAE |
| ----------------- | ----- | ----: | ----: | ------: | ----: | -----: | ----: |
| random_forest     | train | 0.618 | 0.950 |   0.950 | 0.011 | -0.346 | 0.063 |
| random_forest     | test  | 1.111 | 0.851 |   0.849 | 0.035 | -0.346 | 0.114 |
| neural_network    | train | 1.709 | 0.756 |   0.755 | 0.055 | -0.345 | 0.174 |
| neural_network    | test  | 1.620 | 0.773 |   0.770 | 0.053 | -0.345 | 0.167 |
| linear_regression | train | 2.342 | 0.536 |   0.534 | 0.104 | -0.343 | 0.240 |
| linear_regression | test  | 2.189 | 0.567 |   0.562 | 0.101 | -0.344 | 0.227 |
| lasso_lars        | train | 2.326 | 0.535 |   0.534 | 0.104 | -0.343 | 0.239 |
| lasso_lars        | test  | 2.174 | 0.565 |   0.559 | 0.102 | -0.344 | 0.226 |
| lasso_lars_cv     | train | 2.342 | 0.536 |   0.534 | 0.104 | -0.343 | 0.240 |
| lasso_lars_cv     | test  | 2.189 | 0.567 |   0.562 | 0.101 | -0.344 | 0.227 |
| gaussian_process  | train | 0.003 | 1.000 |   1.000 | 0.000 | -0.346 | 0.000 |
| gaussian_process  | test  | 1.026 | 0.860 |   0.859 | 0.033 | -0.346 | 0.106 |

 
### Results for target Mr (A/m)

| Model             | Split |  MAPE |    R² | Adj. R² |   MSE |   Gini |   MAE |
| ----------------- | ----- | ----: | ----: | ------: | ----: | -----: | ----: |
| random_forest     | train | 0.564 | 0.932 |   0.932 | 0.018 | -0.345 | 0.067 |
| random_forest     | test  | 0.974 | 0.862 |   0.861 | 0.037 | -0.345 | 0.116 |
| neural_network    | train | 1.617 | 0.710 |   0.709 | 0.079 | -0.344 | 0.191 |
| neural_network    | test  | 1.668 | 0.743 |   0.739 | 0.069 | -0.344 | 0.197 |
| linear_regression | train | 2.413 | 0.431 |   0.429 | 0.154 | -0.341 | 0.287 |
| linear_regression | test  | 2.424 | 0.448 |   0.441 | 0.148 | -0.342 | 0.289 |
| lasso_lars        | train | 2.377 | 0.426 |   0.424 | 0.156 | -0.341 | 0.283 |
| lasso_lars        | test  | 2.409 | 0.444 |   0.436 | 0.150 | -0.342 | 0.287 |
| lasso_lars_cv     | train | 2.413 | 0.431 |   0.429 | 0.154 | -0.341 | 0.287 |
| lasso_lars_cv     | test  | 2.424 | 0.448 |   0.441 | 0.148 | -0.342 | 0.289 |
| gaussian_process  | train | 0.002 | 1.000 |   1.000 | 0.000 | -0.346 | 0.000 |
| gaussian_process  | test  | 0.947 | 0.851 |   0.849 | 0.040 | -0.345 | 0.113 |


### Results for target (BH)max (J/m^3)

| Model             | Split |  MAPE |    R² | Adj. R² |   MSE |   Gini |   MAE |
| ----------------- | ----- | ----: | ----: | ------: | ----: | -----: | ----: |
| random_forest     | train | 0.190 | 0.999 |   0.999 | 0.001 | -0.354 | 0.024 |
| random_forest     | test  | 0.365 | 0.995 |   0.995 | 0.005 | -0.354 | 0.047 |
| neural_network    | train | 0.906 | 0.975 |   0.975 | 0.023 | -0.353 | 0.120 |
| neural_network    | test  | 0.927 | 0.972 |   0.972 | 0.027 | -0.354 | 0.124 |
| linear_regression | train | 0.699 | 0.986 |   0.986 | 0.013 | -0.353 | 0.091 |
| linear_regression | test  | 0.692 | 0.987 |   0.987 | 0.012 | -0.354 | 0.092 |
| lasso_lars        | train | 0.713 | 0.985 |   0.985 | 0.013 | -0.353 | 0.093 |
| lasso_lars        | test  | 0.715 | 0.987 |   0.986 | 0.013 | -0.354 | 0.095 |
| lasso_lars_cv     | train | 0.699 | 0.986 |   0.986 | 0.013 | -0.353 | 0.091 |
| lasso_lars_cv     | test  | 0.692 | 0.987 |   0.987 | 0.012 | -0.354 | 0.092 |
| gaussian_process  | train | 0.000 | 1.000 |   1.000 | 0.000 | -0.354 | 0.000 |
| gaussian_process  | test  | 0.194 | 0.998 |   0.998 | 0.002 | -0.354 | 0.025 |


## Results Hard Magnets

### Results for target Hc (A/m)

| Model             | Split |  MAPE |    R² | Adj. R² |   MSE |   Gini |   MAE |
| ----------------- | ----- | ----: | ----: | ------: | ----: | -----: | ----: |
| random_forest     | train | 0.166 | 0.999 |   0.999 | 0.002 | -0.359 | 0.021 |
| random_forest     | test  | 0.425 | 0.994 |   0.994 | 0.011 | -0.359 | 0.053 |
| neural_network    | train | 0.401 | 0.996 |   0.996 | 0.007 | -0.359 | 0.052 |
| neural_network    | test  | 0.410 | 0.996 |   0.996 | 0.007 | -0.359 | 0.053 |
| linear_regression | train | 1.860 | 0.930 |   0.930 | 0.124 | -0.359 | 0.241 |
| linear_regression | test  | 1.745 | 0.939 |   0.939 | 0.106 | -0.358 | 0.226 |
| lasso_lars        | train | 1.866 | 0.930 |   0.929 | 0.125 | -0.359 | 0.241 |
| lasso_lars        | test  | 1.757 | 0.938 |   0.938 | 0.108 | -0.358 | 0.227 |
| lasso_lars_cv     | train | 1.860 | 0.930 |   0.930 | 0.124 | -0.359 | 0.241 |
| lasso_lars_cv     | test  | 1.745 | 0.939 |   0.939 | 0.106 | -0.358 | 0.226 |
| gaussian_process  | train | 0.005 | 1.000 |   1.000 | 0.000 | -0.359 | 0.001 |
| gaussian_process  | test  | 0.111 | 0.999 |   0.999 | 0.002 | -0.359 | 0.013 |


### Results for target Mr (A/m)

| Model             | Split |  MAPE |    R² | Adj. R² |   MSE |   Gini |   MAE |
| ----------------- | ----- | ----: | ----: | ------: | ----: | -----: | ----: |
| random_forest     | train | 0.026 | 0.999 |   0.999 | 0.001 | -0.353 | 0.003 |
| random_forest     | test  | 0.085 | 0.991 |   0.991 | 0.009 | -0.353 | 0.011 |
| neural_network    | train | 0.266 | 0.995 |   0.995 | 0.006 | -0.353 | 0.036 |
| neural_network    | test  | 0.283 | 0.990 |   0.990 | 0.011 | -0.353 | 0.038 |
| linear_regression | train | 0.107 | 0.995 |   0.995 | 0.005 | -0.353 | 0.014 |
| linear_regression | test  | 0.119 | 0.990 |   0.990 | 0.011 | -0.353 | 0.016 |
| lasso_lars        | train | 0.134 | 0.995 |   0.995 | 0.005 | -0.353 | 0.018 |
| lasso_lars        | test  | 0.145 | 0.990 |   0.990 | 0.011 | -0.353 | 0.019 |
| lasso_lars_cv     | train | 0.108 | 0.995 |   0.995 | 0.005 | -0.353 | 0.014 |
| lasso_lars_cv     | test  | 0.119 | 0.990 |   0.990 | 0.011 | -0.353 | 0.016 |
| gaussian_process  | train | 0.003 | 1.000 |   1.000 | 0.000 | -0.353 | 0.000 |
| gaussian_process  | test  | 0.062 | 0.992 |   0.992 | 0.009 | -0.353 | 0.008 |


### Results for target (BH)max (J/m^3)

| Model             | Split |  MAPE |    R² | Adj. R² |   MSE |   Gini |   MAE |
| ----------------- | ----- | ----: | ----: | ------: | ----: | -----: | ----: |
| random_forest     | train | 0.039 | 1.000 |   1.000 | 0.000 | -0.377 | 0.004 |
| random_forest     | test  | 0.099 | 1.000 |   1.000 | 0.000 | -0.377 | 0.011 |
| neural_network    | train | 0.264 | 1.000 |   1.000 | 0.002 | -0.377 | 0.033 |
| neural_network    | test  | 0.267 | 1.000 |   1.000 | 0.002 | -0.377 | 0.034 |
| linear_regression | train | 0.289 | 0.999 |   0.999 | 0.003 | -0.377 | 0.035 |
| linear_regression | test  | 0.274 | 0.999 |   0.999 | 0.002 | -0.377 | 0.033 |
| lasso_lars        | train | 0.305 | 0.999 |   0.999 | 0.003 | -0.377 | 0.037 |
| lasso_lars        | test  | 0.290 | 0.999 |   0.999 | 0.003 | -0.377 | 0.036 |
| lasso_lars_cv     | train | 0.289 | 0.999 |   0.999 | 0.003 | -0.377 | 0.035 |
| lasso_lars_cv     | test  | 0.274 | 0.999 |   0.999 | 0.002 | -0.377 | 0.033 |
| gaussian_process  | train | 0.000 | 1.000 |   1.000 | 0.000 | -0.377 | 0.000 |
| gaussian_process  | test  | 0.016 | 1.000 |   1.000 | 0.000 | -0.377 | 0.002 |


## 4. Inference

Given the intrinsic properties `(Ms, A, K1)`, the hard/soft classifier routes the point to
the matching specialist model, which predicts the extrinsic properties `Hc, Mr, (BH)max` of
the 80 nm eight-grain ensemble — no micromagnetic simulation is run at inference time. The
training-volume bounds used to flag extrapolation are read from the multigrain training CSV.

To run an inference:

```
python3 ./scripts/predict.py
```


## 5. Held-out validation

The train/test metrics above already hold out 20 % of the data per split, but the deployed
models are fit on the rest of that same file, so no slice of it is fully unseen. For a genuine,
in-distribution generalisation check, `scripts/validate_holdout.py` carves the fused dataset
into a **held-in** and a **disjoint held-out** set, **retrains** the full deployed pipeline
(hard/soft classifier + per-cluster random-forest regressors) on the **held-in set only**, then
validates on the **held-out set** through the end-to-end inference path (valid-inputs → hard/soft
classifier routing → per-class RF → `expm1`), reporting **physical-unit** statistics and a parity
plot.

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
  multigrain model, expected to disagree) — this check stays inside the multigrain domain and is
  the meaningful generalisation estimate. A representative run (20 % held out) gives physical-unit
  R² ≈ 0.994 / 0.996 / 0.998 and median relative error ≈ 4.5 % / 2.3 % / 2.7 % for Hc / Mr /
  (BH)max, matching the internal test metrics.

`scripts/load_onnx_models.py` is the deployed inference pipeline (ONNX) that both validation
scripts reuse: it loads the two classifiers from `plots/` and the per-cluster regressors from
`results/models/`, and reads the training-volume bounds from the multigrain training CSV.