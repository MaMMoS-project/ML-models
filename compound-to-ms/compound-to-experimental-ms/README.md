# ML model for systematic errors between simulations and experimental measurements of the Spontaneous Magnetization

Machine-learning pipeline for correcting DFT-simulated saturation magnetisation (Ms)
values against experimental measurements. Models learn the systematic error between
simulated Ms (A/m) and experimental Ms (A/m) and predict a corrected value.

## Current version of model
v0.2

> **Data status (2026-11-09): rebuilt on genuine experimental data.**
> Earlier versions used Materials Project entries flagged "not theoretical" as the
> *experimental* side. That flag means "known to exist experimentally", not "measured
> Ms" — those values are DFT, so most of the old 4,225 "pairs" compared DFT with DFT
> and the reported R² (≈0.8–0.9) was inflated (see `ISSUES.md`).
> The experimental side now contains **measured Ms only** (literature values,
> Bhandari I/XIII, NEMAD; Materials Project excluded); the simulated side is DFT
> (OQMD, Bhandari XII, energy-filtered Materials Project). This leaves
> **473 genuine experiment–simulation pairs (206 RE / 267 RE-free)**, and honest
> cross-validated R² of ≈0.3–0.55. All results below are from this dataset
> (SLURM job 33161634, `run_1node-RE-delta.sh`, 2026-11-30).
>
> **Simulated data (2026-11-30):** `preprocessed_data/Simulated_Ms_*.csv` are copies of the
> current compound-to-simulated-ms output, where each Materials Project compound keeps all
> ferromagnetic entries and is reduced to their median (56,748 compounds). The pair count
> is unchanged; 59 of the 473 pairs (12 RE) have a different simulated value than in the
> previous run (job 32148042, archived in `results-job32148042-oldMPrule/` with its inputs
> in `preprocessed_data-oldMPrule/`).

## 0. Installation
Use requirements.txt. In addition pytorch, compatible with your system, must be installed.
- https://pytorch.org/

## Pipeline Overview

The pipeline runs in the stages below. **Stage 0 must be run first if
`data/merged_df_python.csv` does not already exist** — it builds that merged table from
the preprocessed experimental and simulated Ms tables; every later stage depends on it.

```mermaid
flowchart TB

%% =========================
%% Styles
%% =========================
classDef input   fill:#D6EAF8,stroke:#2E86C1,stroke-width:2px,color:#000;
classDef process fill:#D5F5E3,stroke:#27AE60,stroke-width:2px,color:#000;
classDef output  fill:#FDEBD0,stroke:#E67E22,stroke-width:2px,color:#000;

%% =========================
%% 0. Build merged dataset (run first if the merged CSV is missing)
%% =========================
subgraph cluster_build["0. Build merged dataset"]
    direction TB
    R0["preprocessed_data/\nExperimental_Ms_all.csv (measured),\nSimulated_Ms_all.csv (DFT)"]
    Bb["python3 -m src.build_merged_dataset"]
    R0 --> Bb
    Bb --> A0
end

%% =========================
%% 1. Data Augmentation
%% =========================
subgraph cluster_0["1. Data Augmentation (Bootstrap Sampling)"]
    direction TB
    A0["data/merged_df_python.csv"]
    B0["python3 -m src.augment_data\n[--ms-threshold VALUE]"]
    A0 --> B0
    B0 --> O1["outputs/Pairs_*.csv"]
    B0 --> O2["outputs/Augm_sim_*.csv"]
    B0 --> O3["outputs/Augm_exp_*.csv"]
    B0 --> O4["outputs/Augm_combined_*.csv"]
    B0 --> O5["outputs/distributions_plots/*.png"]
end

%% =========================
%% 2. Create Embeddings
%% =========================
subgraph cluster_1["2. Create Embeddings"]
    direction TB
    A1["data/embeddings/matscholar200.json"]
    B1["python3 -m src.create_embeddings"]
    A1 --> B1
    O1 --> B1
    O4 --> B1
    B1 --> O7["outputs/embeddings_tsne_plots/*.png"]
    B1 --> O8["outputs/*_w_embeddings.pkl"]
end

%% =========================
%% 3. PCA Compression
%% =========================
subgraph cluster_2["3. PCA Compression of Embeddings"]
    direction TB
    B2["python3 -m src.compress_embedding_PCA"]
    O8 --> B2
    B2 --> O10["outputs/*_w_embeddings_PCA.pkl"]
end

%% =========================
%% 4. Training
%% =========================
subgraph cluster_3["4. Training"]
    direction TB
    B3["python3 -m src.training_pairs\n[--ms-threshold VALUE]"]
    B4["python3 -m src.training_augmented\n[--ms-threshold VALUE]"]
    B5["python3 -m src.training_pairs_emb\n[--ms-threshold VALUE]"]
    B6["python3 -m src.training_augmented_emb\n[--ms-threshold VALUE]"]
    O1  --> B3
    O4  --> B4
    O10 --> B5
    O10 --> B6
    B3  --> O11["results/pairs_*/"]
    B4  --> O12["results/augmented_*/"]
    B5  --> O13["results/pairs_emb_*/"]
    B6  --> O14["results/augmented_emb_*/"]
end

%% =========================
%% Apply Classes
%% =========================
class A0,A1 input;
class B0,B1,B2,B3,B4,B5,B6 process;
class O1,O2,O3,O4,O5,O7,O8,O10,O11,O12,O13,O14 output;

style cluster_0 fill:#F8F9FA,stroke:#5D6D7E,stroke-width:2px
style cluster_1 fill:#F4F6F7,stroke:#5D6D7E,stroke-width:2px
style cluster_2 fill:#F8F9FA,stroke:#5D6D7E,stroke-width:2px
style cluster_3 fill:#F4F6F7,stroke:#5D6D7E,stroke-width:2px
```

| Stage | Script | Description |
|---|---|---|
| 0 | `src/build_merged_dataset.py` | Build `data/merged_df_python.csv` from `preprocessed_data/` (reduced-formula median join; **run first if it does not exist**) |
| 1 | `src/augment_data.py` | Bootstrap augmentation to generate mock Ms_exp / Ms_sim for unpaired rows |
| 2 | `src/create_embeddings.py` | Create 200-D Matscholar compound embeddings |
| 3 | `src/compress_embedding_PCA.py` | Compress embeddings to 8/16/32/64 PCA components |
| 4a | `src/training_pairs.py` | Train on real pairs only, no embeddings |
| 4b | `src/training_augmented.py` | Train on augmented data, no embeddings |
| 4c | `src/training_pairs_emb.py` | Train on real pairs with compound embeddings |
| 4d | `src/training_augmented_emb.py` | Train on augmented data with compound embeddings |

Models trained: Symbolic Regression (PySR), Linear (LASSO / Ridge / OLS), Random Forest, LightGBM, FCNN/MLP.

Datasets: All pairs (473), RE-only (rare-earth compounds, 206), RE-free (not containing RE elements, 267).

All models operate in log1p-space, and R²/RMSE/MAE are reported in `log1p(Ms_exp)` space.

## 1. Data Augmentation

Run:

```
src/augment_data.py
```

The pipeline reads a single merged table:

```
data/merged_df_python.csv
```

Columns: `composition`, `Ms (ampere/meter)_e` (experimental), `Ms (ampere/meter)_s`
(simulated), `material_id`, `has_rare_earth`.

If this file does not exist yet, build it first:

```
python3 -m src.build_merged_dataset
```

This reads the two preprocessed per-compound tables in `preprocessed_data/`:

| File | Content | Sources |
|---|---|---|
| `Experimental_Ms_all.csv` | measured Ms (4,464 compounds) | literature values, Bhandari I/XIII, NEMAD — **Materials Project excluded** |
| `Simulated_Ms_all.csv` | DFT Ms (56,748 compounds) | OQMD, Bhandari XII, energy-filtered Materials Project |

Both sides are re-keyed to the pymatgen reduced formula, duplicates are reduced with a
single median, and the tables are outer-merged: 60,739 compounds, of which 473 have
both values (the pairs), 56,275 are simulation-only and 3,991 experiment-only. The raw
provenance files are kept in `data/raw/` but are not read by the pipeline. The step
only needs to be re-run when `preprocessed_data/` changes.

### Statistical checks (written to `logs/augment_data.txt`)

**RE vs RE-free.** A two-sample KS test on the log-space deltas
`log1p(Ms_exp) − log1p(Ms_sim)` of the 473 pairs gives D = 0.189, p = 4.0·10⁻⁴
(RE: mean −0.06, std 1.01, n = 206; RE-free: mean −0.32, std 0.67, n = 267). The two
groups have different error distributions, which justifies separate models.

**Augmentation validation.** The augmented delta distribution is compared with the
original pairs by a subsampled KS test (median p over subsamples of the original size,
which avoids the sample-size artefact of a plain KS test) and the Wasserstein distance:

| Phase | Split | n orig | n augm | KS D | subsample p (median) | Wasserstein (normalised) |
|---|---|---:|---:|---:|---:|---:|
| 1 (sim-only → mock exp) | All | 473 | 56,748 | 0.0058 | 0.920 | 0.0099 (0.0118) |
| | RE | 206 | 19,974 | 0.0079 | 0.932 | 0.0111 (0.0111) |
| | RE-free | 267 | 36,774 | 0.0053 | 0.951 | 0.0076 (0.0115) |
| 3 (combined) | All | 473 | 60,739 | 0.0049 | 0.920 | 0.0082 (0.0097) |
| | RE | 206 | 22,775 | 0.0054 | 0.932 | 0.0098 (0.0097) |
| | RE-free | 267 | 37,964 | 0.0057 | 0.910 | 0.0081 (0.0122) |

H0 (same distribution) is not rejected for any split. Note what this does and does not
show: the bootstrap reproduces the *marginal* delta distribution of the pairs. It does
not show that the composition → delta relationship is preserved — mock values are drawn
independently of composition.

## 2. & 3. Embedding Creation and Compression

```bash
python3 -m src.create_embeddings
python3 -m src.compress_embedding_PCA
```

## 4a-d Model Training

```bash
python3 -m src.training_pairs
python3 -m src.training_pairs_emb
python3 -m src.training_augmented
python3 -m src.training_augmented_emb
```

## Options

### `--ms-threshold VALUE`

Accepted by: `augment_data`, `training_pairs`, `training_augmented`,
`training_pairs_emb`, `training_augmented_emb`.

Drops all rows where `Ms_sim` or `Ms_exp` is at or below `VALUE` (A/m) **before**
any log-space transformation or model training. This removes the low-Ms poor-DFT
regime where simulations are unreliable and which degrades model performance.

| Value | Effect |
|---|---|
| `50000` | Default — matches the filter used in the reference implementation |
| Any positive float | Custom threshold in A/m |
| `0` | Disable filtering entirely (use all data) |

Examples:

```bash
# Default (50,000 A/m threshold)
python3 -m src.training_pairs

# Custom threshold
python3 -m src.training_pairs --ms-threshold 100000

# Disable threshold
python3 -m src.training_pairs --ms-threshold 0
```

The threshold is applied consistently across:
- `DataLoader.load_pairs_data()` and `load_augmented_data()` in `base_trainer.py`
- Pairs, sim-only, and exp-only rows in `augment_data.py`
- PKL-loaded DataFrames in the embedding training scripts

### `--delta-learning`

Accepted by: `training_pairs`, `training_augmented`, `training_pairs_emb`,
`training_augmented_emb`. It is an on/off flag (no value).

When set, models train on the **correction** to the simulation rather than the
experimental value directly:

```
target = log1p(Ms_exp) - log1p(Ms_sim)      # instead of log1p(Ms_exp)
```

The simulation is treated as the baseline and the model only predicts the systematic
deviation from it. Predictions are reconstructed as
`log1p(Ms_sim) + model_output`, and the `log1p(Ms_sim)` baseline is added back
**before** metrics are computed — so reported R²/RMSE/MAE stay in `log1p(Ms_exp)`
space and remain directly comparable to direct-target runs.

Why it helps: `log1p(Ms_exp)` is dominated by `log1p(Ms_sim)` (the simulation is a
good first approximation). Predicting the target directly spends most of the model's
capacity reproducing that trivial identity; subtracting it focuses all capacity on the
element-specific correction — the hard part. This benefits flexible models (MLP,
RandomForest, Symbolic Regression) most, especially on the small, noisy rare-earth
(RE) data. Linear models are mathematically near-invariant to it.

```bash
# Direct target (default)
python3 -m src.training_pairs

# Delta-learning
python3 -m src.training_pairs --delta-learning

# Combine with a threshold
python3 -m src.training_pairs --ms-threshold 50000 --delta-learning
```

Historic measurement, **previous (Materials-Project-contaminated) dataset only**, test
R²: MLP on RE + embeddings 0.74 → 0.82, MLP on All + embeddings 0.83 → 0.89, Symbolic
Regression on RE 0.41 → 0.47 (`report_improvement_steps_for_results.txt`). The
delta-vs-direct ablation has not been repeated on the genuine 473-pair dataset. Note: Symbolic
Regression requires PySR installed in the run environment, otherwise its rows are
silently skipped.

### `--re-features`

Accepted by: `training_pairs`, `training_augmented`, `training_pairs_emb`,
`training_augmented_emb`. On/off flag (no value).

Appends rare-earth 4f **physics features** to `X`, computed per composition from a
RE³⁺ Hund's-rules lookup table (`src/re_features.py`) and aggregated over the formula.
For rare-earth compounds the DFT simulation-vs-experiment gap is dominated by the
localized 4f moment, which standard collinear DFT mistreats; these features give the
models a near-first-principles estimate of that correction. RE-free rows get all-zero
features, so the flag is safe for every split.

The seven features:

| Feature | Physics |
|---|---|
| `re_fraction` | total atomic fraction of RE elements |
| `mu_free` | Σ xᵢ·(g_J·J)ᵢ — free-ion saturation moment (magnitude of the correction) |
| `spin_proj` | Σ xᵢ·(g_J−1)·Jᵢ — spin projection (RKKY coupling sign/strength to 3d) |
| `de_gennes` | Σ xᵢ·(g_J−1)²J(J+1)ᵢ — exchange strength |
| `nf_weighted` | Σ xᵢ·n_fᵢ — mean 4f filling |
| `heavy_fraction` | atomic fraction of heavy-RE (n_f ≥ 7) atoms |
| `s_state_fraction` | atomic fraction of **S-state** RE (Gd³⁺, Eu²⁺; half-filled 4f⁷, L=0) |

`s_state_fraction` isolates the two ions (Gd, Eu²⁺) whose large, isotropic,
crystal-field-unquenched **pure-spin** moment collinear DFT misses most — these need
by far the largest correction (mean Δ: Eu +1.4, Gd +0.8; all other REs ~+0.01–0.07).
Because `mu_sat` and `de_gennes` rank Tb/Dy *above or near* Gd/Eu, no single continuous
feature isolates them linearly; the explicit flag does, which helps the linear and
symbolic-regression models in particular.

**Valence note:** Eu is modelled as Eu²⁺ (4f⁷, ~7 μ_B) and Yb as Yb²⁺ (4f¹⁴,
nonmagnetic), not the default trivalent states. The Eu²⁺ choice is well justified
(Eu is commonly divalent and was the largest residual anomaly); the Yb²⁺ choice is
more uncertain (few samples, genuine mixed valence).

```bash
python3 -m src.training_pairs --re-features                  # add RE features
python3 -m src.training_pairs --re-features --delta-learning # recommended combo
```

Historic measurement, **previous (Materials-Project-contaminated) dataset only** (test
R², RE pairs, no embedding, delta target): RandomForest 0.47 → 0.85, Ridge 0.47 → 0.74.
These numbers do not carry over to the genuine dataset and the with/without ablation
has not been repeated on it. What the current run does show is consistent with the
features carrying most of the usable signal for RE compounds: with `--re-features`,
RandomForest on RE pairs reaches the same R² with and without embeddings (0.532 with pca_8 vs
0.533 without). The companion diagnostic is `python3 -m src.residual_diagnostic`.

To enable for a full run, the SLURM scripts expose an `RE_FEATURES` variable
(`run_1node-RE-delta.sh` sets it to `--re-features` by default; `run_1node-RE.sh`
leaves it empty). The `s_state_fraction` feature is part of `--re-features` — no
separate flag is needed.

### `--cv N`

Accepted by: `training_pairs`, `training_augmented`, `training_pairs_emb`,
`training_augmented_emb`. `N` = number of folds (≥ 2); `0`/absent = single 80/20 split.

Reports **N-fold cross-validated metrics (mean ± std)** as the headline numbers
instead of a single split. Strongly recommended for the small, noisy **RE** split,
whose single-split R² swings by ±0.02–0.09 between otherwise-identical runs — the
swings that previously masqueraded as improvements/regressions.

Applies to **all five model families**:
- **Linear, RandomForest, LightGBM** — a fresh clone of the tuned model is refit on
  each fold (`cross_val_report`).
- **MLP** — a fresh network is trained per fold; early stopping uses a validation
  split carved from the fold's *training* data, so the held-out fold stays unseen.
- **Symbolic Regression** — a fresh symbolic search runs per fold. **This is slow**
  (N × the full SR cost); the per-fold train is subsampled (`max_train_samples`) as
  in the single-split path.

Single-split is still computed (it drives the prediction plot and, for SR, the
reported equation); CV means become the headline R²/RMSE/MAE and an `*_std` is added.

```bash
python3 -m src.training_pairs --cv 5 --delta-learning --re-features   # recommended
python3 -m src.training_pairs                                          # single split (default)
```

The SLURM scripts expose a `CV` variable (`run_1node-RE-delta.sh` sets `--cv 5`).

### `--scaler {standard,none}`

Accepted by: `training_pairs`, `training_augmented`, `training_pairs_emb`,
`training_augmented_emb`. Default: `standard`.

Controls feature scaling for the scale-sensitive model families:

| Value | Effect |
|---|---|
| `standard` | LASSO, Ridge and linear regression run behind a `StandardScaler`; the MLP standardises its inputs in a first layer. Mean and standard deviation are taken from the training part of each split only (grid search, single split, every CV fold). |
| `none` | Features are passed to these models unscaled. |

Random forest, LightGBM and symbolic regression are never scaled (tree models are
invariant to monotone feature transformations).

Why it matters: the features live on very different scales (`log1p(Ms_sim)` ≈ 11–14.5,
embedding components ≈ 0, rare-earth features 0–16). The L1/L2 penalties of LASSO and
Ridge act on coefficient size, and gradient-based MLP training is sensitive to input
scale and offset, so both benefit from standardised inputs.

```bash
python3 -m src.training_pairs --scaler standard   # default
python3 -m src.training_pairs --scaler none       # unscaled features
```

The SLURM script exposes a `SCALER` variable (`run_1node-RE-delta.sh` sets
`--scaler standard`).

## Outputs

| Path | Contents |
|---|---|
| `outputs/Pairs_*.csv` | Original paired rows (per dataset split) |
| `outputs/Augm_sim_*.csv` | Phase 1 augmented (sim-only → mock exp) |
| `outputs/Augm_exp_*.csv` | Phase 2 augmented (exp-only → mock sim) |
| `outputs/Augm_combined_*.csv` | Phase 3 combined augmented dataset |
| `outputs/*.pkl` | DataFrames with compound embeddings |
| `results/` | Model comparison CSVs and prediction plots |
| `logs/` | Per-stage stdout logs |

`./clean.sh` removes everything a pipeline run generates (`outputs/`, `results/`,
`figures/`, `data/merged_df_python.csv`, `logs/*.txt`) and keeps the inputs and the
SLURM output files; `-n` lists what would be removed, `-y` skips the confirmation.

## Source layout

```
src/
├── build_merged_dataset.py    Stage 0: build data/merged_df_python.csv from raw sources
├── augment_data.py            Bootstrap augmentation
├── create_embeddings.py       Matscholar200 compound embeddings
├── compress_embedding_PCA.py  PCA compression of embeddings
├── composition_data.py        Composition parsing utilities
├── re_features.py             Rare-earth 4f physics features (--re-features)
├── residual_diagnostic.py     Residual diagnostic for the RE correction
├── log_to_file.py             Stdout-to-file logging decorator
├── training_pairs.py          Entry point: pairs, no embeddings
├── training_augmented.py      Entry point: augmented, no embeddings
├── training_pairs_emb.py      Entry point: pairs + embeddings
├── training_augmented_emb.py  Entry point: augmented + embeddings
└── training/
    ├── base_trainer.py        DataLoader, ModelEvaluator, split_data
    ├── fcnn_mlp.py            FCNN/MLP trainer
    ├── linear_models.py       LASSO / Ridge / OLS trainer
    ├── random_forest.py       Random Forest trainer
    ├── lightgbm_trainer.py    LightGBM trainer
    └── symbolic_regression.py PySR trainer
```

## Results

Run configuration: `run_1node-RE-delta.sh` — `--ms-threshold 50000 --delta-learning
--re-features --cv 5 --scaler standard` (SLURM job 33161634, 2026-11-30). All numbers are **5-fold
cross-validated means** in `log1p(Ms_exp)` space (the delta prediction is added back
to `log1p(Ms_sim)` before the metrics are computed). Full tables including the
fold standard deviations are in `results/*_comparison/`.

### Summary

| Split | Pairs, no embedding | Pairs + embedding | Augmented, no embedding | Augmented + embedding |
|---|---|---|---|---|
| All | 0.427 (MLP) | **0.466** (RF, pca_8) | 0.395 (LGBM) | 0.398 (LGBM, raw_200D) |
| RE | **0.533** (RF) | 0.532 (RF, pca_8) | 0.292 (LGBM) | 0.302 (LGBM, pca_8) |
| RE-free | 0.305 (Ridge) | **0.344** (Ridge, pca_16) | 0.551 (MLP) | 0.551 (LGBM, pca_16) |

- **The correction is much harder than the previous numbers suggested.** With genuine
  measured data the best pairs models explain about half of the variance for RE
  compounds and about a third for RE-free compounds; the old R² of 0.77–0.90 was an
  artefact of DFT-vs-DFT pairs.
- **Tree ensembles lead on pairs** (RandomForest for RE and All, with fold std ≈ 0.05).
  Embeddings help the tree models on the All split (LightGBM 0.41 → 0.44, RandomForest
  0.35 → 0.47) and RE-free slightly (Ridge 0.31 → 0.34), and add nothing for RE once
  the RE physics features are present.
- **Symbolic regression is weak on 473 pairs** (PySR: 0.15 All, 0.06 RE, each with a
  fold standard deviation of about 0.10; 0.30 RE-free, where it finds a linear law in
  `log1p(Ms_sim)`). PySR is not seeded, so its result varies between runs (RE: 0.01 and
  0.09 in earlier runs).
- **The MLP is competitive without embeddings and unstable with them.** With
  standardised inputs it reaches 0.43 (All), 0.49 (RE) and 0.27 (RE-free) without
  embeddings; with the 32-D, 64-D and 200-D embeddings it overfits (0.15–0.30). The
  MLP is not seeded; its R² moves by up to ±0.07 between otherwise identical runs.
- **Effect of `--scaler standard`** (measured on the previous simulated data: job
  32148042 compared with the unscaled run, job 32130174, archived in
  `results-job32130174-noscaler/`): RandomForest and LightGBM are
  bit-identical. The MLP without embeddings improves strongly (All 0.20 → 0.44,
  RE 0.26 → 0.42, RE-free 0.21 → 0.28). The linear models are unchanged without
  embeddings and with the 8-/16-D PCA embeddings (within ±0.02), and lose 0.03–0.08
  with the 32-/64-/200-D embeddings, where standardisation inflates low-variance
  embedding components to unit variance. The best model per split is unchanged
  (RE-free Ridge pca_16: 0.355 → 0.347).
- **Pairs and augmented R² are not directly comparable.** Augmented models are
  cross-validated on the augmented set, where about 99 % of the targets are bootstrap
  mock values drawn independently of composition. On that set all model families
  converge to nearly the same R² (e.g. RE-free 0.51–0.55, RE 0.27–0.30).
- **Augmentation does not help on measured data.** In a leakage-free evaluation
  (`python3 deliverable_ms_analysis.py leakfree`: folds over the real pairs only, mock
  rows regenerated per fold from the training pairs, scored on held-out real pairs,
  no embedding) adding the augmented rows lowers R² on every split:

  | Split | Model | Pairs only | + augmentation |
  |---|---|---:|---:|
  | RE | RandomForest | 0.53 | −0.13 |
  | RE | LightGBM | 0.49 | −0.20 |
  | RE-free | OLS | 0.31 | 0.21 |
  | RE-free | LightGBM | 0.27 | 0.20 |
  | All | LightGBM | 0.41 | −0.04 |

  The mock corrections are independent of the compound: the Spearman correlation
  between the correction and `log1p(Ms_sim)` is −0.47 (RE) / −0.33 (RE-free) in the real
  pairs but only −0.10 / −0.02 in the augmented sets. The pairs models are the ones
  to use.

`deliverable_ms_analysis.py` also provides `stats` (distribution statistics) and
`parity` (out-of-fold parity figures of the best pairs models, written to `figures/`).

### Pairs dataset (473 pairs: 206 RE / 267 RE-free)

| Model Family       | Model  | Dataset       | Embedding |        R² |      RMSE |       MAE |
| ------------------ | ------ | ------------- | --------- | --------: | --------: | --------: |
| RandomForest | RF | All-Pairs | pca_8 | **0.466** | **0.592** | **0.448** |
| RandomForest | RF | All-Pairs | pca_16 | 0.455 | 0.598 | 0.455 |
| LightGBM | LGBM | All-Pairs | pca_8 | 0.444 | 0.604 | 0.466 |
| LightGBM | LGBM | All-Pairs | pca_16 | 0.437 | 0.608 | 0.472 |
| RandomForest | RF | All-Pairs | pca_32 | 0.435 | 0.608 | 0.468 |
| MLP | FCNN | All-Pairs | – | 0.427 | 0.614 | 0.480 |
| LightGBM | LGBM | All-Pairs | pca_32 | 0.418 | 0.618 | 0.484 |
| RandomForest | RF | All-Pairs | raw_200D | 0.414 | 0.618 | 0.477 |
| LightGBM | LGBM | All-Pairs | – | 0.414 | 0.621 | 0.477 |
| RandomForest | RF | All-Pairs | pca_64 | 0.410 | 0.622 | 0.484 |
| MLP | FCNN | All-Pairs | pca_16 | 0.409 | 0.622 | 0.486 |
| LightGBM | LGBM | All-Pairs | raw_200D | 0.409 | 0.622 | 0.481 |
| LightGBM | LGBM | All-Pairs | pca_64 | 0.391 | 0.633 | 0.498 |
| MLP | FCNN | All-Pairs | pca_8 | 0.364 | 0.646 | 0.503 |
| RandomForest | RF | All-Pairs | – | 0.348 | 0.654 | 0.501 |
| Linear | LASSO | All-Pairs | pca_8 | 0.343 | 0.658 | 0.532 |
| Linear | LASSO | All-Pairs | pca_16 | 0.333 | 0.663 | 0.539 |
| Linear | LASSO | All-Pairs | pca_32 | 0.313 | 0.672 | 0.545 |
| Linear | LASSO | All-Pairs | raw_200D | 0.307 | 0.675 | 0.546 |
| Linear | LASSO | All-Pairs | – | 0.295 | 0.681 | 0.548 |
| MLP | FCNN | All-Pairs | raw_200D | 0.295 | 0.680 | 0.523 |
| Linear | LASSO | All-Pairs | pca_64 | 0.288 | 0.685 | 0.539 |
| MLP | FCNN | All-Pairs | pca_32 | 0.232 | 0.705 | 0.527 |
| SymbolicRegression | PySR | All-Pairs | – | 0.153 | 0.747 | 0.571 |
| MLP | FCNN | All-Pairs | pca_64 | 0.149 | 0.745 | 0.579 |
| Linear | RIDGE | RE-Free-Pairs | pca_16 | **0.344** | **0.601** | **0.467** |
| Linear | RIDGE | RE-Free-Pairs | pca_8 | 0.320 | 0.612 | 0.473 |
| Linear | RIDGE | RE-Free-Pairs | – | 0.305 | 0.619 | 0.479 |
| SymbolicRegression | PySR | RE-Free-Pairs | – | 0.305 | 0.620 | 0.480 |
| RandomForest | RF | RE-Free-Pairs | pca_8 | 0.303 | 0.618 | 0.472 |
| RandomForest | RF | RE-Free-Pairs | pca_16 | 0.302 | 0.619 | 0.471 |
| Linear | LASSO | RE-Free-Pairs | raw_200D | 0.300 | 0.620 | 0.475 |
| LightGBM | LGBM | RE-Free-Pairs | pca_16 | 0.295 | 0.623 | 0.469 |
| MLP | FCNN | RE-Free-Pairs | pca_8 | 0.288 | 0.624 | 0.479 |
| LightGBM | LGBM | RE-Free-Pairs | pca_8 | 0.287 | 0.625 | 0.478 |
| LightGBM | LGBM | RE-Free-Pairs | raw_200D | 0.285 | 0.625 | 0.477 |
| Linear | LASSO | RE-Free-Pairs | pca_32 | 0.285 | 0.627 | 0.477 |
| RandomForest | RF | RE-Free-Pairs | raw_200D | 0.282 | 0.626 | 0.475 |
| Linear | LASSO | RE-Free-Pairs | pca_64 | 0.275 | 0.630 | 0.479 |
| LightGBM | LGBM | RE-Free-Pairs | pca_32 | 0.274 | 0.631 | 0.476 |
| RandomForest | RF | RE-Free-Pairs | pca_32 | 0.273 | 0.630 | 0.478 |
| LightGBM | LGBM | RE-Free-Pairs | pca_64 | 0.271 | 0.632 | 0.487 |
| LightGBM | LGBM | RE-Free-Pairs | – | 0.270 | 0.635 | 0.485 |
| MLP | FCNN | RE-Free-Pairs | – | 0.268 | 0.635 | 0.482 |
| RandomForest | RF | RE-Free-Pairs | pca_64 | 0.257 | 0.637 | 0.482 |
| RandomForest | RF | RE-Free-Pairs | – | 0.255 | 0.642 | 0.493 |
| MLP | FCNN | RE-Free-Pairs | pca_16 | 0.245 | 0.643 | 0.499 |
| MLP | FCNN | RE-Free-Pairs | pca_64 | 0.188 | 0.660 | 0.499 |
| MLP | FCNN | RE-Free-Pairs | raw_200D | 0.185 | 0.669 | 0.516 |
| MLP | FCNN | RE-Free-Pairs | pca_32 | 0.150 | 0.682 | 0.521 |
| RandomForest | RF | RE-Pairs | – | **0.533** | **0.594** | **0.445** |
| RandomForest | RF | RE-Pairs | pca_8 | 0.532 | 0.592 | 0.443 |
| RandomForest | RF | RE-Pairs | pca_16 | 0.516 | 0.603 | 0.451 |
| RandomForest | RF | RE-Pairs | pca_32 | 0.502 | 0.611 | 0.460 |
| LightGBM | LGBM | RE-Pairs | raw_200D | 0.499 | 0.615 | 0.451 |
| RandomForest | RF | RE-Pairs | raw_200D | 0.497 | 0.617 | 0.476 |
| RandomForest | RF | RE-Pairs | pca_64 | 0.491 | 0.618 | 0.470 |
| LightGBM | LGBM | RE-Pairs | – | 0.489 | 0.618 | 0.465 |
| MLP | FCNN | RE-Pairs | – | 0.485 | 0.623 | 0.485 |
| LightGBM | LGBM | RE-Pairs | pca_32 | 0.480 | 0.627 | 0.465 |
| LightGBM | LGBM | RE-Pairs | pca_16 | 0.472 | 0.633 | 0.470 |
| LightGBM | LGBM | RE-Pairs | pca_8 | 0.469 | 0.630 | 0.466 |
| LightGBM | LGBM | RE-Pairs | pca_64 | 0.456 | 0.638 | 0.486 |
| Linear | LASSO | RE-Pairs | pca_16 | 0.425 | 0.659 | 0.544 |
| MLP | FCNN | RE-Pairs | pca_8 | 0.410 | 0.665 | 0.528 |
| Linear | LASSO | RE-Pairs | pca_8 | 0.394 | 0.677 | 0.557 |
| Linear | LASSO | RE-Pairs | pca_64 | 0.382 | 0.685 | 0.561 |
| MLP | FCNN | RE-Pairs | pca_16 | 0.375 | 0.682 | 0.529 |
| Linear | LASSO | RE-Pairs | pca_32 | 0.353 | 0.701 | 0.579 |
| Linear | LASSO | RE-Pairs | raw_200D | 0.351 | 0.699 | 0.568 |
| Linear | RIDGE | RE-Pairs | – | 0.313 | 0.721 | 0.594 |
| MLP | FCNN | RE-Pairs | pca_32 | 0.283 | 0.733 | 0.558 |
| MLP | FCNN | RE-Pairs | pca_64 | 0.214 | 0.771 | 0.584 |
| MLP | FCNN | RE-Pairs | raw_200D | 0.192 | 0.776 | 0.582 |
| SymbolicRegression | PySR | RE-Pairs | – | 0.060 | 0.844 | 0.692 |

### Augmented dataset (60,739 rows: 22,775 RE / 37,964 RE-free)

Symbolic regression is run without embeddings only.

| Model Family       | Model  | Dataset       | Embedding |        R² |      RMSE |       MAE |
| ------------------ | ------ | ------------- | --------- | --------: | --------: | --------: |
| LightGBM | LGBM | All-Augm | raw_200D | **0.398** | **0.767** | **0.559** |
| LightGBM | LGBM | All-Augm | pca_8 | 0.398 | 0.767 | 0.559 |
| LightGBM | LGBM | All-Augm | pca_16 | 0.398 | 0.767 | 0.559 |
| LightGBM | LGBM | All-Augm | pca_32 | 0.398 | 0.767 | 0.560 |
| LightGBM | LGBM | All-Augm | pca_64 | 0.397 | 0.768 | 0.560 |
| MLP | FCNN | All-Augm | pca_8 | 0.396 | 0.768 | 0.561 |
| LightGBM | LGBM | All-Augm | – | 0.395 | 0.769 | 0.561 |
| MLP | FCNN | All-Augm | – | 0.395 | 0.769 | 0.561 |
| MLP | FCNN | All-Augm | pca_16 | 0.394 | 0.770 | 0.562 |
| RandomForest | RF | All-Augm | raw_200D | 0.394 | 0.770 | 0.563 |
| RandomForest | RF | All-Augm | pca_8 | 0.393 | 0.770 | 0.563 |
| RandomForest | RF | All-Augm | pca_64 | 0.392 | 0.771 | 0.564 |
| MLP | FCNN | All-Augm | pca_32 | 0.392 | 0.771 | 0.564 |
| MLP | FCNN | All-Augm | raw_200D | 0.391 | 0.772 | 0.564 |
| RandomForest | RF | All-Augm | pca_16 | 0.390 | 0.772 | 0.564 |
| RandomForest | RF | All-Augm | – | 0.388 | 0.773 | 0.566 |
| RandomForest | RF | All-Augm | pca_32 | 0.388 | 0.774 | 0.566 |
| Linear | LASSO | All-Augm | pca_32 | 0.388 | 0.774 | 0.568 |
| Linear | LASSO | All-Augm | pca_64 | 0.387 | 0.774 | 0.568 |
| Linear | LASSO | All-Augm | raw_200D | 0.387 | 0.774 | 0.568 |
| Linear | LASSO | All-Augm | pca_16 | 0.387 | 0.774 | 0.568 |
| MLP | FCNN | All-Augm | pca_64 | 0.387 | 0.774 | 0.567 |
| Linear | LASSO | All-Augm | pca_8 | 0.386 | 0.775 | 0.569 |
| Linear | LASSO | All-Augm | – | 0.385 | 0.775 | 0.569 |
| SymbolicRegression | PySR | All-Augm | – | 0.379 | 0.779 | 0.573 |
| MLP | FCNN | RE-Free-Augm | – | **0.551** | **0.578** | **0.429** |
| LightGBM | LGBM | RE-Free-Augm | pca_16 | 0.551 | 0.579 | 0.429 |
| LightGBM | LGBM | RE-Free-Augm | raw_200D | 0.551 | 0.579 | 0.429 |
| LightGBM | LGBM | RE-Free-Augm | pca_8 | 0.551 | 0.579 | 0.429 |
| LightGBM | LGBM | RE-Free-Augm | pca_32 | 0.551 | 0.579 | 0.429 |
| LightGBM | LGBM | RE-Free-Augm | pca_64 | 0.550 | 0.579 | 0.429 |
| LightGBM | LGBM | RE-Free-Augm | – | 0.550 | 0.579 | 0.429 |
| MLP | FCNN | RE-Free-Augm | pca_8 | 0.549 | 0.579 | 0.430 |
| Linear | RIDGE | RE-Free-Augm | pca_16 | 0.547 | 0.581 | 0.431 |
| Linear | LASSO | RE-Free-Augm | pca_32 | 0.547 | 0.581 | 0.431 |
| Linear | LASSO | RE-Free-Augm | raw_200D | 0.547 | 0.581 | 0.431 |
| MLP | FCNN | RE-Free-Augm | pca_16 | 0.547 | 0.581 | 0.431 |
| Linear | LASSO | RE-Free-Augm | pca_8 | 0.547 | 0.581 | 0.431 |
| Linear | LASSO | RE-Free-Augm | pca_64 | 0.547 | 0.581 | 0.431 |
| Linear | RIDGE | RE-Free-Augm | – | 0.546 | 0.581 | 0.431 |
| RandomForest | RF | RE-Free-Augm | pca_8 | 0.546 | 0.582 | 0.432 |
| RandomForest | RF | RE-Free-Augm | pca_16 | 0.545 | 0.582 | 0.432 |
| SymbolicRegression | PySR | RE-Free-Augm | – | 0.545 | 0.582 | 0.431 |
| RandomForest | RF | RE-Free-Augm | pca_32 | 0.543 | 0.584 | 0.432 |
| MLP | FCNN | RE-Free-Augm | pca_32 | 0.543 | 0.584 | 0.434 |
| MLP | FCNN | RE-Free-Augm | raw_200D | 0.542 | 0.584 | 0.434 |
| MLP | FCNN | RE-Free-Augm | pca_64 | 0.541 | 0.585 | 0.434 |
| RandomForest | RF | RE-Free-Augm | pca_64 | 0.539 | 0.586 | 0.434 |
| RandomForest | RF | RE-Free-Augm | raw_200D | 0.532 | 0.590 | 0.437 |
| RandomForest | RF | RE-Free-Augm | – | 0.512 | 0.603 | 0.453 |
| LightGBM | LGBM | RE-Augm | pca_8 | **0.302** | **0.902** | **0.699** |
| LightGBM | LGBM | RE-Augm | pca_16 | 0.302 | 0.902 | 0.699 |
| LightGBM | LGBM | RE-Augm | pca_32 | 0.302 | 0.902 | 0.700 |
| LightGBM | LGBM | RE-Augm | pca_64 | 0.300 | 0.903 | 0.700 |
| LightGBM | LGBM | RE-Augm | raw_200D | 0.299 | 0.904 | 0.701 |
| MLP | FCNN | RE-Augm | pca_8 | 0.296 | 0.906 | 0.701 |
| RandomForest | RF | RE-Augm | pca_32 | 0.296 | 0.906 | 0.702 |
| RandomForest | RF | RE-Augm | pca_16 | 0.295 | 0.906 | 0.702 |
| RandomForest | RF | RE-Augm | pca_64 | 0.294 | 0.907 | 0.703 |
| RandomForest | RF | RE-Augm | raw_200D | 0.294 | 0.907 | 0.703 |
| RandomForest | RF | RE-Augm | pca_8 | 0.293 | 0.908 | 0.703 |
| LightGBM | LGBM | RE-Augm | – | 0.292 | 0.908 | 0.708 |
| MLP | FCNN | RE-Augm | – | 0.292 | 0.909 | 0.708 |
| MLP | FCNN | RE-Augm | pca_16 | 0.291 | 0.909 | 0.706 |
| MLP | FCNN | RE-Augm | pca_32 | 0.289 | 0.911 | 0.705 |
| Linear | LASSO | RE-Augm | pca_64 | 0.284 | 0.914 | 0.713 |
| Linear | LASSO | RE-Augm | pca_32 | 0.283 | 0.914 | 0.713 |
| MLP | FCNN | RE-Augm | pca_64 | 0.283 | 0.914 | 0.709 |
| Linear | RIDGE | RE-Augm | raw_200D | 0.283 | 0.914 | 0.714 |
| Linear | LASSO | RE-Augm | pca_16 | 0.282 | 0.915 | 0.714 |
| Linear | LASSO | RE-Augm | pca_8 | 0.281 | 0.915 | 0.715 |
| Linear | LASSO | RE-Augm | – | 0.280 | 0.916 | 0.717 |
| MLP | FCNN | RE-Augm | raw_200D | 0.280 | 0.916 | 0.714 |
| RandomForest | RF | RE-Augm | – | 0.274 | 0.920 | 0.717 |
| SymbolicRegression | PySR | RE-Augm | – | 0.272 | 0.922 | 0.723 |

### Best model per dataset

| Dataset | Category | Model Family | Model | Embedding | R² | RMSE | MAE |
| --- | --- | --- | --- | --- | ---: | ---: | ---: |
| **All-Pairs** | Best with embedding | RandomForest | RF | pca_8 | **0.466** | 0.592 | 0.448 |
|  | Best without embedding | MLP | FCNN | – | 0.427 | 0.614 | 0.480 |
|  | Symbolic Regression baseline | SymbolicRegression | PySR | – | 0.153 | 0.747 | 0.571 |
| **RE-Free-Pairs** | Best with embedding | Linear | RIDGE | pca_16 | **0.344** | 0.601 | 0.467 |
|  | Best without embedding | Linear | RIDGE | – | 0.305 | 0.619 | 0.479 |
|  | Symbolic Regression baseline | SymbolicRegression | PySR | – | 0.305 | 0.620 | 0.480 |
| **RE-Pairs** | Best with embedding | RandomForest | RF | pca_8 | 0.532 | 0.592 | 0.443 |
|  | Best without embedding | RandomForest | RF | – | **0.533** | 0.594 | 0.445 |
|  | Symbolic Regression baseline | SymbolicRegression | PySR | – | 0.060 | 0.844 | 0.692 |
| **All-Augm** | Best with embedding | LightGBM | LGBM | raw_200D | **0.398** | 0.767 | 0.559 |
|  | Best without embedding | LightGBM | LGBM | – | 0.395 | 0.769 | 0.561 |
|  | Symbolic Regression baseline | SymbolicRegression | PySR | – | 0.379 | 0.779 | 0.573 |
| **RE-Free-Augm** | Best with embedding | LightGBM | LGBM | pca_16 | 0.551 | 0.579 | 0.429 |
|  | Best without embedding | MLP | FCNN | – | **0.551** | 0.578 | 0.429 |
|  | Symbolic Regression baseline | SymbolicRegression | PySR | – | 0.545 | 0.582 | 0.431 |
| **RE-Augm** | Best with embedding | LightGBM | LGBM | pca_8 | **0.302** | 0.902 | 0.699 |
|  | Best without embedding | LightGBM | LGBM | – | 0.292 | 0.908 | 0.708 |
|  | Symbolic Regression baseline | SymbolicRegression | PySR | – | 0.272 | 0.922 | 0.723 |
