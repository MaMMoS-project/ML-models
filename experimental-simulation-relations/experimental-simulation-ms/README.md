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
> **483 genuine experiment–simulation pairs (209 RE / 274 RE-free)**, and honest
> cross-validated R² of ≈0.3–0.56. All results below are from this dataset
> (SLURM job 33210723, `run_1node-RE-delta.sh`, 2026-12-02).
>
> **Experimental data (2026-12-02):** the NEMAD extraction was regenerated
> (`extract_ms.py --z-anchor`) and `preprocessed_data/Experimental_Ms_*.csv` rebuilt with
> `--keep-validation` (validation compounds are kept here; they are only held out of the
> compound-to-ms surrogates): 4,571 measured compounds, 483 pairs (previously 4,464 / 473,
> job 33161634; inputs in `backup-2026-12-02-before-nemad-regeneration/`). A first rerun
> without `--z-anchor` (job 33209310, `run-33209310-wrong-no-z-anchor/`) is invalid.
>
> **Simulated data (2026-11-30):** `preprocessed_data/Simulated_Ms_*.csv` are copies of the
> current compound-to-simulated-ms output, where each Materials Project compound keeps all
> ferromagnetic entries and is reduced to their median (56,748 compounds). The pair count
> was unchanged at that time; 59 of the 473 pairs (12 RE) had a different simulated value than in the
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

Datasets: All pairs (483), RE-only (rare-earth compounds, 209), RE-free (not containing RE elements, 274).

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
| `Experimental_Ms_all.csv` | measured Ms (4,571 compounds) | literature values, Bhandari I/XIII, NEMAD — **Materials Project excluded** |
| `Simulated_Ms_all.csv` | DFT Ms (56,748 compounds) | OQMD, Bhandari XII, energy-filtered Materials Project |

Both sides are re-keyed to the pymatgen reduced formula, duplicates are reduced with a
single median, and the tables are outer-merged: 60,836 compounds, of which 483 have
both values (the pairs), 56,265 are simulation-only and 4,088 experiment-only. The raw
provenance files are kept in `data/raw/` but are not read by the pipeline. The step
only needs to be re-run when `preprocessed_data/` changes.

### Statistical checks (written to `logs/augment_data.txt`)

**RE vs RE-free.** A two-sample KS test on the log-space deltas
`log1p(Ms_exp) − log1p(Ms_sim)` of the 483 pairs gives D = 0.189, p = 3.6·10⁻⁴
(RE: mean −0.05, std 1.01, n = 209; RE-free: mean −0.31, std 0.66, n = 274). The two
groups have different error distributions, which justifies separate models.

**Augmentation validation.** The augmented delta distribution is compared with the
original pairs by a subsampled KS test (median p over subsamples of the original size,
which avoids the sample-size artefact of a plain KS test) and the Wasserstein distance:

| Phase | Split | n orig | n augm | KS D | subsample p (median) | Wasserstein (normalised) |
|---|---|---:|---:|---:|---:|---:|
| 1 (sim-only → mock exp) | All | 483 | 56,748 | 0.0033 | 0.849 | 0.0041 (0.0049) |
| | RE | 209 | 19,974 | 0.0038 | 0.935 | 0.0074 (0.0074) |
| | RE-free | 274 | 36,774 | 0.0034 | 0.918 | 0.0033 (0.0049) |
| 3 (combined) | All | 483 | 60,836 | 0.0030 | 0.926 | 0.0035 (0.0041) |
| | RE | 209 | 22,825 | 0.0052 | 0.882 | 0.0083 (0.0083) |
| | RE-free | 274 | 38,011 | 0.0031 | 0.918 | 0.0027 (0.0040) |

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
delta-vs-direct ablation has not been repeated on the genuine 483-pair dataset. Note: Symbolic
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
RandomForest on RE pairs reaches nearly the same R² with and without embeddings (0.559 with pca_8 vs
0.549 without). The companion diagnostic is `python3 -m src.residual_diagnostic`.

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
--re-features --cv 5 --scaler standard` (SLURM job 33210723, 2026-12-02). All numbers are **5-fold
cross-validated means** in `log1p(Ms_exp)` space (the delta prediction is added back
to `log1p(Ms_sim)` before the metrics are computed). Full tables including the
fold standard deviations are in `results/*_comparison/`.

### Summary

| Split | Pairs, no embedding | Pairs + embedding | Augmented, no embedding | Augmented + embedding |
|---|---|---|---|---|
| All | 0.435 (LGBM) | **0.441** (RF, pca_8) | 0.409 (LGBM) | 0.412 (LGBM, raw_200D) |
| RE | 0.549 (RF) | **0.559** (RF, pca_8) | 0.305 (LGBM) | 0.313 (LGBM, pca_8) |
| RE-free | 0.318 (OLS) | **0.356** (LASSO, pca_16) | 0.544 (MLP) | 0.544 (LGBM, raw_200D) |

- **The correction is much harder than the previous numbers suggested.** With genuine
  measured data the best pairs models explain about half of the variance for RE
  compounds and about a third for RE-free compounds; the old R² of 0.77–0.90 was an
  artefact of DFT-vs-DFT pairs.
- **Tree ensembles lead on pairs** (RandomForest for RE and All, with fold std ≈ 0.07–0.10).
  Embeddings help the RandomForest on the All split (0.37 → 0.44) and the linear models on
  RE-free slightly (OLS 0.32 → LASSO pca_16 0.36; Ridge pca_16 0.355 is tied), and add
  little for RE once the RE physics features are present (RF 0.549 → 0.559).
- **Symbolic regression is weak on 483 pairs** (PySR: 0.17 All, 0.11 RE, each with a
  fold standard deviation of about 0.09; 0.32 RE-free, where it finds a linear law in
  `log1p(Ms_sim)`: `log1p(Ms_exp) = 0.68·log1p(Ms_sim) + 3.86`). PySR is not seeded, so its
  result varies between runs (RE: 0.01, 0.06 and 0.09 in earlier runs).
- **The MLP is competitive without embeddings and unstable with them.** With
  standardised inputs it reaches 0.41 (All), 0.54 (RE) and 0.26 (RE-free) without
  embeddings; with the 32-D, 64-D and 200-D embeddings it overfits (0.12–0.30). The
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
  converge to nearly the same R² (e.g. RE-free 0.51–0.54, RE 0.29–0.31).
- **Augmentation does not help on measured data.** In a leakage-free evaluation
  (`python3 deliverable_ms_analysis.py leakfree`: folds over the real pairs only, mock
  rows regenerated per fold from the training pairs, scored on held-out real pairs,
  no embedding) adding the augmented rows lowers R² on every split:

  | Split | Model | Pairs only | + augmentation |
  |---|---|---:|---:|
  | RE | RandomForest | 0.55 | −0.20 |
  | RE | LightGBM | 0.44 | −0.17 |
  | RE-free | OLS | 0.32 | 0.21 |
  | RE-free | LightGBM | 0.28 | 0.20 |
  | All | LightGBM | 0.44 | −0.05 |

  The mock corrections are independent of the compound: the Spearman correlation
  between the correction and `log1p(Ms_sim)` is −0.48 (RE) / −0.34 (RE-free) in the real
  pairs but only −0.09 / −0.02 in the augmented sets. The pairs models are the ones
  to use.

`deliverable_ms_analysis.py` also provides `stats` (distribution statistics) and
`parity` (out-of-fold parity figures of the best pairs models, written to `figures/`:
RE RandomForest pca_8, RE-free LASSO pca_16 — run with pandas ≥ 3 since the pickles in
`outputs/` are written by the HPC environment).

### Pairs dataset (483 pairs: 209 RE / 274 RE-free)

| Model Family       | Model  | Dataset       | Embedding |        R² |      RMSE |       MAE |
| ------------------ | ------ | ------------- | --------- | --------: | --------: | --------: |
| RandomForest | RF | All-Pairs | pca_8 | **0.441** | **0.596** | **0.456** |
| LightGBM | LGBM | All-Pairs | pca_8 | 0.438 | 0.600 | 0.465 |
| LightGBM | LGBM | All-Pairs | – | 0.435 | 0.603 | 0.467 |
| RandomForest | RF | All-Pairs | pca_16 | 0.428 | 0.602 | 0.463 |
| LightGBM | LGBM | All-Pairs | pca_32 | 0.419 | 0.610 | 0.478 |
| RandomForest | RF | All-Pairs | pca_32 | 0.418 | 0.608 | 0.472 |
| LightGBM | LGBM | All-Pairs | raw_200D | 0.416 | 0.610 | 0.477 |
| RandomForest | RF | All-Pairs | pca_64 | 0.407 | 0.616 | 0.481 |
| MLP | FCNN | All-Pairs | – | 0.406 | 0.619 | 0.489 |
| LightGBM | LGBM | All-Pairs | pca_16 | 0.406 | 0.613 | 0.473 |
| RandomForest | RF | All-Pairs | raw_200D | 0.402 | 0.617 | 0.482 |
| MLP | FCNN | All-Pairs | pca_8 | 0.399 | 0.619 | 0.484 |
| LightGBM | LGBM | All-Pairs | pca_64 | 0.395 | 0.623 | 0.492 |
| MLP | FCNN | All-Pairs | pca_16 | 0.371 | 0.633 | 0.492 |
| RandomForest | RF | All-Pairs | – | 0.370 | 0.631 | 0.486 |
| Linear | RIDGE | All-Pairs | pca_8 | 0.331 | 0.653 | 0.526 |
| Linear | LASSO | All-Pairs | pca_16 | 0.319 | 0.658 | 0.532 |
| Linear | LASSO | All-Pairs | – | 0.294 | 0.674 | 0.544 |
| Linear | LASSO | All-Pairs | pca_32 | 0.294 | 0.670 | 0.539 |
| Linear | LASSO | All-Pairs | raw_200D | 0.287 | 0.674 | 0.542 |
| MLP | FCNN | All-Pairs | pca_32 | 0.275 | 0.680 | 0.516 |
| Linear | LASSO | All-Pairs | pca_64 | 0.274 | 0.683 | 0.537 |
| MLP | FCNN | All-Pairs | raw_200D | 0.237 | 0.702 | 0.538 |
| SymbolicRegression | PySR | All-Pairs | – | 0.166 | 0.736 | 0.570 |
| MLP | FCNN | All-Pairs | pca_64 | 0.126 | 0.748 | 0.572 |
| Linear | LASSO | RE-Free-Pairs | pca_16 | **0.356** | **0.600** | **0.476** |
| Linear | LASSO | RE-Free-Pairs | pca_8 | 0.344 | 0.605 | 0.472 |
| RandomForest | RF | RE-Free-Pairs | pca_8 | 0.329 | 0.607 | 0.460 |
| Linear | LINEAR | RE-Free-Pairs | – | 0.318 | 0.618 | 0.478 |
| SymbolicRegression | PySR | RE-Free-Pairs | – | 0.318 | 0.618 | 0.478 |
| RandomForest | RF | RE-Free-Pairs | pca_32 | 0.312 | 0.617 | 0.472 |
| LightGBM | LGBM | RE-Free-Pairs | pca_8 | 0.306 | 0.622 | 0.477 |
| Linear | LASSO | RE-Free-Pairs | raw_200D | 0.304 | 0.621 | 0.475 |
| LightGBM | LGBM | RE-Free-Pairs | raw_200D | 0.302 | 0.621 | 0.474 |
| Linear | RIDGE | RE-Free-Pairs | pca_32 | 0.301 | 0.623 | 0.484 |
| MLP | FCNN | RE-Free-Pairs | pca_16 | 0.297 | 0.624 | 0.470 |
| Linear | RIDGE | RE-Free-Pairs | pca_64 | 0.291 | 0.623 | 0.483 |
| LightGBM | LGBM | RE-Free-Pairs | pca_32 | 0.284 | 0.630 | 0.485 |
| RandomForest | RF | RE-Free-Pairs | pca_16 | 0.277 | 0.629 | 0.473 |
| LightGBM | LGBM | RE-Free-Pairs | – | 0.276 | 0.634 | 0.486 |
| RandomForest | RF | RE-Free-Pairs | – | 0.273 | 0.636 | 0.484 |
| LightGBM | LGBM | RE-Free-Pairs | pca_16 | 0.264 | 0.637 | 0.490 |
| MLP | FCNN | RE-Free-Pairs | – | 0.262 | 0.643 | 0.487 |
| LightGBM | LGBM | RE-Free-Pairs | pca_64 | 0.248 | 0.645 | 0.495 |
| MLP | FCNN | RE-Free-Pairs | pca_8 | 0.245 | 0.652 | 0.499 |
| RandomForest | RF | RE-Free-Pairs | raw_200D | 0.237 | 0.643 | 0.493 |
| MLP | FCNN | RE-Free-Pairs | raw_200D | 0.235 | 0.652 | 0.492 |
| MLP | FCNN | RE-Free-Pairs | pca_32 | 0.209 | 0.657 | 0.495 |
| MLP | FCNN | RE-Free-Pairs | pca_64 | 0.196 | 0.664 | 0.500 |
| RandomForest | RF | RE-Free-Pairs | pca_64 | 0.186 | 0.664 | 0.508 |
| RandomForest | RF | RE-Pairs | pca_8 | **0.559** | **0.573** | **0.435** |
| RandomForest | RF | RE-Pairs | – | 0.549 | 0.582 | 0.434 |
| LightGBM | LGBM | RE-Pairs | pca_8 | 0.548 | 0.579 | 0.427 |
| MLP | FCNN | RE-Pairs | – | 0.541 | 0.587 | 0.447 |
| LightGBM | LGBM | RE-Pairs | pca_16 | 0.530 | 0.593 | 0.444 |
| LightGBM | LGBM | RE-Pairs | pca_32 | 0.515 | 0.602 | 0.456 |
| MLP | FCNN | RE-Pairs | pca_8 | 0.508 | 0.608 | 0.459 |
| LightGBM | LGBM | RE-Pairs | raw_200D | 0.507 | 0.606 | 0.465 |
| RandomForest | RF | RE-Pairs | pca_32 | 0.472 | 0.627 | 0.472 |
| RandomForest | RF | RE-Pairs | pca_16 | 0.467 | 0.630 | 0.470 |
| LightGBM | LGBM | RE-Pairs | pca_64 | 0.445 | 0.643 | 0.498 |
| LightGBM | LGBM | RE-Pairs | – | 0.443 | 0.636 | 0.458 |
| MLP | FCNN | RE-Pairs | pca_16 | 0.442 | 0.646 | 0.498 |
| RandomForest | RF | RE-Pairs | pca_64 | 0.436 | 0.648 | 0.487 |
| Linear | LASSO | RE-Pairs | pca_8 | 0.369 | 0.686 | 0.562 |
| Linear | RIDGE | RE-Pairs | pca_16 | 0.364 | 0.687 | 0.566 |
| RandomForest | RF | RE-Pairs | raw_200D | 0.364 | 0.687 | 0.513 |
| Linear | LASSO | RE-Pairs | pca_64 | 0.356 | 0.693 | 0.567 |
| Linear | LASSO | RE-Pairs | pca_32 | 0.347 | 0.698 | 0.573 |
| Linear | LASSO | RE-Pairs | raw_200D | 0.338 | 0.704 | 0.572 |
| Linear | RIDGE | RE-Pairs | – | 0.315 | 0.715 | 0.591 |
| MLP | FCNN | RE-Pairs | pca_32 | 0.300 | 0.725 | 0.535 |
| MLP | FCNN | RE-Pairs | pca_64 | 0.124 | 0.804 | 0.592 |
| MLP | FCNN | RE-Pairs | raw_200D | 0.118 | 0.804 | 0.605 |
| SymbolicRegression | PySR | RE-Pairs | – | 0.113 | 0.819 | 0.675 |

### Augmented dataset (60,836 rows: 22,825 RE / 38,011 RE-free)

Symbolic regression is run without embeddings only.

| Model Family       | Model  | Dataset       | Embedding |        R² |      RMSE |       MAE |
| ------------------ | ------ | ------------- | --------- | --------: | --------: | --------: |
| LightGBM | LGBM | All-Augm | raw_200D | **0.412** | **0.755** | **0.550** |
| LightGBM | LGBM | All-Augm | pca_16 | 0.412 | 0.755 | 0.551 |
| LightGBM | LGBM | All-Augm | pca_8 | 0.412 | 0.756 | 0.551 |
| LightGBM | LGBM | All-Augm | pca_32 | 0.411 | 0.756 | 0.551 |
| LightGBM | LGBM | All-Augm | pca_64 | 0.411 | 0.756 | 0.551 |
| MLP | FCNN | All-Augm | pca_8 | 0.410 | 0.756 | 0.552 |
| MLP | FCNN | All-Augm | pca_16 | 0.410 | 0.757 | 0.553 |
| LightGBM | LGBM | All-Augm | – | 0.409 | 0.757 | 0.553 |
| MLP | FCNN | All-Augm | – | 0.407 | 0.758 | 0.554 |
| MLP | FCNN | All-Augm | pca_32 | 0.406 | 0.759 | 0.556 |
| MLP | FCNN | All-Augm | raw_200D | 0.403 | 0.761 | 0.558 |
| RandomForest | RF | All-Augm | – | 0.402 | 0.761 | 0.557 |
| RandomForest | RF | All-Augm | pca_16 | 0.402 | 0.762 | 0.559 |
| Linear | LASSO | All-Augm | raw_200D | 0.402 | 0.762 | 0.559 |
| Linear | LASSO | All-Augm | pca_64 | 0.402 | 0.762 | 0.559 |
| Linear | RIDGE | All-Augm | pca_32 | 0.401 | 0.762 | 0.559 |
| MLP | FCNN | All-Augm | pca_64 | 0.401 | 0.762 | 0.557 |
| RandomForest | RF | All-Augm | pca_32 | 0.401 | 0.762 | 0.559 |
| Linear | RIDGE | All-Augm | pca_16 | 0.401 | 0.762 | 0.559 |
| RandomForest | RF | All-Augm | pca_8 | 0.401 | 0.763 | 0.559 |
| Linear | LASSO | All-Augm | pca_8 | 0.400 | 0.763 | 0.560 |
| Linear | LASSO | All-Augm | – | 0.399 | 0.763 | 0.560 |
| RandomForest | RF | All-Augm | pca_64 | 0.399 | 0.764 | 0.557 |
| RandomForest | RF | All-Augm | raw_200D | 0.393 | 0.768 | 0.560 |
| SymbolicRegression | PySR | All-Augm | – | 0.389 | 0.770 | 0.562 |
| MLP | FCNN | RE-Free-Augm | – | **0.544** | **0.581** | **0.430** |
| LightGBM | LGBM | RE-Free-Augm | raw_200D | 0.544 | 0.581 | 0.430 |
| LightGBM | LGBM | RE-Free-Augm | pca_8 | 0.544 | 0.581 | 0.431 |
| LightGBM | LGBM | RE-Free-Augm | pca_16 | 0.544 | 0.581 | 0.430 |
| LightGBM | LGBM | RE-Free-Augm | pca_32 | 0.544 | 0.582 | 0.431 |
| LightGBM | LGBM | RE-Free-Augm | pca_64 | 0.543 | 0.582 | 0.430 |
| LightGBM | LGBM | RE-Free-Augm | – | 0.543 | 0.582 | 0.431 |
| MLP | FCNN | RE-Free-Augm | pca_8 | 0.541 | 0.583 | 0.432 |
| Linear | LASSO | RE-Free-Augm | pca_32 | 0.539 | 0.584 | 0.433 |
| Linear | LASSO | RE-Free-Augm | raw_200D | 0.539 | 0.584 | 0.433 |
| Linear | LASSO | RE-Free-Augm | pca_64 | 0.539 | 0.584 | 0.433 |
| RandomForest | RF | RE-Free-Augm | pca_8 | 0.539 | 0.584 | 0.433 |
| Linear | LASSO | RE-Free-Augm | pca_16 | 0.539 | 0.584 | 0.433 |
| Linear | LASSO | RE-Free-Augm | pca_8 | 0.539 | 0.584 | 0.433 |
| Linear | LINEAR | RE-Free-Augm | – | 0.539 | 0.584 | 0.433 |
| MLP | FCNN | RE-Free-Augm | pca_16 | 0.539 | 0.585 | 0.434 |
| RandomForest | RF | RE-Free-Augm | pca_64 | 0.538 | 0.585 | 0.435 |
| RandomForest | RF | RE-Free-Augm | pca_16 | 0.537 | 0.586 | 0.433 |
| SymbolicRegression | PySR | RE-Free-Augm | – | 0.537 | 0.586 | 0.434 |
| RandomForest | RF | RE-Free-Augm | pca_32 | 0.535 | 0.587 | 0.434 |
| MLP | FCNN | RE-Free-Augm | pca_32 | 0.535 | 0.587 | 0.435 |
| MLP | FCNN | RE-Free-Augm | raw_200D | 0.535 | 0.587 | 0.435 |
| MLP | FCNN | RE-Free-Augm | pca_64 | 0.534 | 0.588 | 0.435 |
| RandomForest | RF | RE-Free-Augm | raw_200D | 0.524 | 0.594 | 0.437 |
| RandomForest | RF | RE-Free-Augm | – | 0.505 | 0.605 | 0.453 |
| LightGBM | LGBM | RE-Augm | pca_8 | **0.313** | **0.889** | **0.683** |
| LightGBM | LGBM | RE-Augm | pca_32 | 0.312 | 0.890 | 0.684 |
| LightGBM | LGBM | RE-Augm | pca_16 | 0.312 | 0.890 | 0.684 |
| LightGBM | LGBM | RE-Augm | raw_200D | 0.311 | 0.891 | 0.684 |
| LightGBM | LGBM | RE-Augm | pca_64 | 0.311 | 0.891 | 0.685 |
| RandomForest | RF | RE-Augm | pca_16 | 0.306 | 0.894 | 0.685 |
| MLP | FCNN | RE-Augm | pca_8 | 0.306 | 0.894 | 0.686 |
| RandomForest | RF | RE-Augm | pca_32 | 0.306 | 0.894 | 0.686 |
| LightGBM | LGBM | RE-Augm | – | 0.305 | 0.895 | 0.691 |
| RandomForest | RF | RE-Augm | raw_200D | 0.304 | 0.895 | 0.686 |
| MLP | FCNN | RE-Augm | pca_16 | 0.302 | 0.897 | 0.688 |
| MLP | FCNN | RE-Augm | – | 0.302 | 0.897 | 0.693 |
| RandomForest | RF | RE-Augm | pca_8 | 0.299 | 0.899 | 0.690 |
| RandomForest | RF | RE-Augm | pca_64 | 0.298 | 0.900 | 0.693 |
| Linear | LASSO | RE-Augm | pca_32 | 0.296 | 0.900 | 0.697 |
| Linear | RIDGE | RE-Augm | pca_16 | 0.296 | 0.901 | 0.698 |
| Linear | RIDGE | RE-Augm | pca_8 | 0.295 | 0.901 | 0.698 |
| MLP | FCNN | RE-Augm | pca_32 | 0.295 | 0.901 | 0.692 |
| Linear | LASSO | RE-Augm | raw_200D | 0.295 | 0.901 | 0.699 |
| Linear | LASSO | RE-Augm | pca_64 | 0.295 | 0.901 | 0.699 |
| Linear | RIDGE | RE-Augm | – | 0.293 | 0.902 | 0.701 |
| MLP | FCNN | RE-Augm | raw_200D | 0.289 | 0.905 | 0.698 |
| SymbolicRegression | PySR | RE-Augm | – | 0.288 | 0.906 | 0.698 |
| RandomForest | RF | RE-Augm | – | 0.288 | 0.906 | 0.698 |
| MLP | FCNN | RE-Augm | pca_64 | 0.287 | 0.906 | 0.699 |

### Best model per dataset

| Dataset | Category | Model Family | Model | Embedding | R² | RMSE | MAE |
| --- | --- | --- | --- | --- | ---: | ---: | ---: |
| **All-Pairs** | Best with embedding | RandomForest | RF | pca_8 | **0.441** | 0.596 | 0.456 |
|  | Best without embedding | LightGBM | LGBM | – | 0.435 | 0.603 | 0.467 |
|  | Symbolic Regression baseline | SymbolicRegression | PySR | – | 0.166 | 0.736 | 0.570 |
| **RE-Free-Pairs** | Best with embedding | Linear | LASSO | pca_16 | **0.356** | 0.600 | 0.476 |
|  | Best without embedding | Linear | LINEAR | – | 0.318 | 0.618 | 0.478 |
|  | Symbolic Regression baseline | SymbolicRegression | PySR | – | 0.318 | 0.618 | 0.478 |
| **RE-Pairs** | Best with embedding | RandomForest | RF | pca_8 | **0.559** | 0.573 | 0.435 |
|  | Best without embedding | RandomForest | RF | – | 0.549 | 0.582 | 0.434 |
|  | Symbolic Regression baseline | SymbolicRegression | PySR | – | 0.113 | 0.819 | 0.675 |
| **All-Augm** | Best with embedding | LightGBM | LGBM | raw_200D | **0.412** | 0.755 | 0.550 |
|  | Best without embedding | LightGBM | LGBM | – | 0.409 | 0.757 | 0.553 |
|  | Symbolic Regression baseline | SymbolicRegression | PySR | – | 0.389 | 0.770 | 0.562 |
| **RE-Free-Augm** | Best with embedding | LightGBM | LGBM | raw_200D | 0.544 | 0.581 | 0.430 |
|  | Best without embedding | MLP | FCNN | – | **0.544** | 0.581 | 0.430 |
|  | Symbolic Regression baseline | SymbolicRegression | PySR | – | 0.537 | 0.586 | 0.434 |
| **RE-Augm** | Best with embedding | LightGBM | LGBM | pca_8 | **0.313** | 0.889 | 0.683 |
|  | Best without embedding | LightGBM | LGBM | – | 0.305 | 0.895 | 0.691 |
|  | Symbolic Regression baseline | SymbolicRegression | PySR | – | 0.288 | 0.906 | 0.698 |
