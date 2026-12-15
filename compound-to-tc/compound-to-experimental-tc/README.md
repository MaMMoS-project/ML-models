# Predicting experimental Curie temperatures from compound embeddings

This pipeline trains machine learning models that predict experimental Curie temperatures
(Tc_exp, in Kelvin) directly from stoichiometric compound embeddings — without any
simulated Tc values or data augmentation.

## Pipeline overview

```mermaid
graph TD

    %% === Cluster 0: Process TC Data ===
    subgraph cluster_0["0. Process TC Data"]
        direction TB
        A0["data/curated/*_experimental.csv"] --> B0[src/process_tc_data.py]
        B0 --> A[preprocessed_data/*.csv]
    end

    %% === Cluster 1: Create Embeddings ===
    subgraph cluster_1["1. Create Embeddings"]
        direction TB
        A --> B[src/create_embeddings.py]
        B --> C[outputs/*_w_embeddings.pkl]
    end

    %% === Cluster 2: Compress Embeddings (PCA) ===
    subgraph cluster_2["2. Compress Embeddings (PCA)"]
        direction TB
        C --> D[src/compress_embeddings_pca.py]
        D --> E[outputs/*_w_embeddings_PCA.pkl]
    end

    %% === Cluster 3: Train Models ===
    subgraph cluster_3["3. Train Models"]
        direction TB
        E --> F1[src/train_exp_tc_re_free.py]
        E --> F2[src/train_exp_tc_re.py]
        E --> F3[src/train_exp_tc_all.py]

        F1 --> G1[results/RE-Free_results.csv]
        F2 --> G2[results/RE_results.csv]
        F3 --> G3[results/All_results.csv]
    end

    %% === Subtle styling ===

    %% Default nodes: clean white with soft border
    classDef node fill:#ffffff,stroke:#666,stroke-width:1px,color:#111;

    %% Only highlight pipeline flow (very soft blue)
    classDef flow fill:#f4f8ff,stroke:#4a78c2,stroke-width:1px,color:#111;

    %% Apply styles
    class A0,A,B0,C,D,E,F1,F2,F3,G1,G2,G3 node;

    class A,B,C,D,E flow;

    %% Light neutral cluster boxes
    style cluster_0 fill:#fcfcfc,stroke:#d0d0d0,stroke-width:1px
    style cluster_1 fill:#fcfcfc,stroke:#d0d0d0,stroke-width:1px
    style cluster_2 fill:#fcfcfc,stroke:#d0d0d0,stroke-width:1px
    style cluster_3 fill:#fcfcfc,stroke:#d0d0d0,stroke-width:1px
```

Three datasets are trained independently (steps 3a–3c can run in any order or in parallel):
- **RE-Free** — rare-earth-free compounds (5,840 rows — **curated**, see §1; 5,857 before the validation hold-out)
- **RE** — rare-earth-containing compounds (8,796 rows; 8,800 before the hold-out)
- **All** — combined dataset (14,636 rows; 14,657 before the hold-out)

> **Note:** `src/train_exp_tc.py` is still available as a convenience script that runs all
> three datasets in sequence and is the shared library used by the individual scripts.

## 0. Installation

Install Python dependencies:

```bash
pip install -r requirements.txt
```

PyTorch must be installed separately to match your hardware:

```bash
# CPU-only example — see https://pytorch.org/get-started/locally/ for GPU variants
pip install torch --index-url https://download.pytorch.org/whl/cpu
```

## 1. Pre-Process Data

> **RE-free data curation (with partner UU).** The rare-earth-free (RE-free) Tc data has been
> curated together with partner UU. Each raw-source entry was reviewed and classified as
> *experimental* or *theoretical* (mean-field / Monte-Carlo / RPA / ...); for RE-free compounds
> this expert classification (`Sim-TC-HH-NH-AV.xlsx`) takes **precedence** over the raw-source
> flag, and entries UU flagged as wrong/unusable were dropped. The raw sources were split
> accordingly into experimental/simulated files under `data/curated/`, and this
> (experimental-Tc) project now builds its datasets from the **experiment-only** curated files
> `data/curated/*_experimental.csv` and writes **experimental outputs only**. Because the audit
> found that many values the public databases had labelled "simulated" are in fact
> experimental, the experimental set GREW: RE-free 5,680 -> **5,857** (All 14,480 -> **14,657**);
> the RE set is unchanged (the curation is RE-free only). The original raw-source generator is
> kept at `src/process_tc_data.py.bak`.

1. **Aggregate** the curated experiment-only source files (`data/curated/*_experimental.csv`).  
2. **Clean** Tc values: remove units, symbols, and uncertainties; convert to float.  
3. **Drop** invalid (non-numeric) Tc entries.  
4. **Canonicalise & deduplicate**: reduce each formula to its pymatgen *reduced formula* (so H₂O/H₄O₂, CoFe₂O₄/Fe₂CoO₄ and other spelling / element-ordering / stoichiometric-multiple variants pool together; unparsable strings are dropped), then take the **median Tc** per reduced composition.  
5. **Flag** compositions containing rare-earth elements.  
6. **Hold out the validation compounds** (since 2026-12-02): every compound of
   `data/validation_reference.csv` with a true Curie temperature (`is_curie_temperature = yes`)
   is removed from the training data by reduced-formula match, so the external validation is
   genuinely out-of-sample. In the current data this removes 21 compounds (4 RE, 17 RE-free;
   RE 8,800 -> 8,796, RE-free 5,857 -> 5,840). They are listed in
   `preprocessed_data/excluded_validation_compounds.csv`. The non-scored control entries
   (antiferromagnets, non-magnets) are not removed. `--keep-validation` restores the old
   behaviour.  
7. **Split** data into RE-containing and RE-free subsets.  
8. **Save** clean, structured datasets for analysis.


Run:

```bash
python src/process_tc_data.py
```
**Needs:**
```
data/curated/DS1+DS2_experimental.csv
data/curated/MagneticMaterials_All_experimental.csv
data/curated/combinded_tables_experimental.csv
data/curated/literature_values_prepared_experimental.csv
data/curated/m-tcsum_nur_new_experimental.csv
```
**Outputs:**
```
preprocessed_data/Experimental_Tc_all.csv
preprocessed_data/Experimental_Tc.csv            (adds a contains_re column)
preprocessed_data/Experimental_Tc_RE.csv
preprocessed_data/Experimental_Tc_RE-Free.csv
preprocessed_data/excluded_validation_compounds.csv   (held-out validation compounds)
```

> **Job order on the HPC:** only `run_1node-RE-free.sh` runs the preprocessing, embedding and
> PCA steps; `run_1node-RE.sh` and `run_1node-ALL.sh` only train. After a change of the
> training data, submit the RE-free job first, then RE and ALL, then `run_1node-predict.sh`.

## 2. Create compound embeddings

Generates element-abundance-weighted compound embeddings from the Matscholar200
element vectors (200-dimensional). For example:

```
Fe2O3 embedding = (2/5) × [Fe vec] + (3/5) × [O vec]
```

Run:

```bash
python src/create_embeddings.py
```

**Needs:**
```
preprocessed_data/Experimental_Tc_RE-Free.csv
preprocessed_data/Experimental_Tc_RE.csv
preprocessed_data/Experimental_Tc_all.csv
data/embeddings/element/matscholar200.json
```

**Outputs:**
```
outputs/Experimental_Tc_RE-Free_w_embeddings.pkl
outputs/Experimental_Tc_RE_w_embeddings.pkl
outputs/Experimental_Tc_all_w_embeddings.pkl
logs/create_embeddings.txt
```

Each pickle contains the original `composition` and `Tc_exp` columns plus a
`compound_embedding` column holding a 200-D numpy array per row. Rows whose
compositions cannot be parsed or contain elements absent from the Matscholar200
vocabulary are dropped.

## 3. Compress embeddings with PCA

Fits PCA on each dataset independently and adds compressed embedding columns for
component sizes 8, 16, 32, and 64.

Run:

```bash
python src/compress_embeddings_pca.py
```

**Needs:**
```
outputs/Experimental_Tc_RE-Free_w_embeddings.pkl
outputs/Experimental_Tc_RE_w_embeddings.pkl
outputs/Experimental_Tc_all_w_embeddings.pkl
```

**Outputs:**
```
outputs/Experimental_Tc_RE-Free_w_embeddings_PCA.pkl
outputs/Experimental_Tc_RE_w_embeddings_PCA.pkl
outputs/Experimental_Tc_all_w_embeddings_PCA.pkl
logs/compress_embeddings_pca.txt
```

Each output pickle extends the input with columns `comp_emb_pca_8`, `comp_emb_pca_16`,
`comp_emb_pca_32`, and `comp_emb_pca_64`.

## 4. Train models

The framework supports **four model families**, but the shipped `training_config.yaml`
enables only the top-two — **LightGBM and Random Forest** (Linear and MLP are available but
disabled, since they trail badly on Tc). Each (family × embedding) is trained as an
**ensemble** of N members on different random train/test splits (N per family, default 10),
so the shipped default is 2 × 5 × 10 = **100 fits per dataset**.

| Model family | Notes |
|---|---|
| Linear (Lasso / Ridge, best of two) | all 5 embedding variants |
| Random Forest (randomised CV, tuned once per embedding) | all 5 embedding variants |
| MLP with early stopping (PyTorch) | all 5 embedding variants |
| LightGBM (gradient-boosted trees, randomised CV, tuned once per embedding) | all 5 embedding variants |

**Enabled in the shipped config:** LightGBM + Random Forest only (the top-two on Tc). Linear
and MLP remain in the table because they are implemented and can be re-enabled in
`training_config.yaml`.

Embedding variants: `raw_200D`, `pca_8`, `pca_16`, `pca_32`, `pca_64`.

Hyperparameters are scaled to the training-set size:
- **RF / LightGBM `n_iter`** scales inversely with n_train (the search is run **once**
  per (dataset, embedding) and the best params are reused across all ensemble members).
- **MLP architecture**: `(128, 64, 32)` for n_train < 6 000; `(256, 128, 64)` otherwise.

> **ONNX note:** every model — Linear, RF, MLP **and LightGBM** — is exported to ONNX
> (`results/onnx_models/`) for use by `predict_tc.py`. LightGBM export requires the
> `onnxmltools` package (in `requirements.txt`); if it is missing, only LightGBM is
> skipped and training still completes. With `re_features` enabled the ONNX input
> changes from a 200-D embedding to `[embedding | 7 RE feats]` (207-D), and `predict_tc`
> supplies the extra features automatically (see the `re_features` row below).

### Configuration (`training_config.yaml`)

Which families to train, the ensemble size, and the rare-earth feature toggle are all
controlled by `training_config.yaml`:

```yaml
  re_features: true         # shipped default: rare-earth physics features ON (see below)
  models:                   # shipped default enables only the top-two families (LGBM + RF)
    linear:
      enabled: false        # trails badly on Tc -> disabled
      ensemble: 10
    rf:
      enabled: true
      ensemble: 10          # train 10 members on different splits; headline = mean ± std
    mlp:
      enabled: false        # trails badly on Tc -> disabled
      ensemble: 10
    lgbm:                   # LightGBM (gradient-boosted trees)
      enabled: true
      ensemble: 10
```

**Options:**

| Key | Values | Meaning |
|---|---|---|
| `models.<family>.enabled` | `true` / `false` | Train this family or skip it entirely. Families: `linear`, `rf`, `mlp`, `lgbm`. |
| `models.<family>.ensemble` | integer ≥ 1 | Number of ensemble members (different random splits). Reported metrics are the **mean ± std** across members. `ensemble: 1` reproduces a single split (std = 0). |
| `re_features` | `true` / `false` | When `true`, append 7 rare-earth physics features (de Gennes factor, S-state fraction, free-ion moment, …) to the embedding. Zero for RE-free compounds, so safe on every dataset. The exported ONNX then takes a **207-D** input `[embedding \| 7 feats]` (**raw_200D only** — PCA variants are skipped, as they'd need an in-graph ColumnTransformer), written with a **`_refeats`** suffix so it doesn't collide with the embedding-only models; `predict_tc` detects the 207-D input and computes & appends the features from the formula automatically. Code default `false`, but the **shipped config sets it `true`**. |

Shorthands: a family may be given as a bare bool (`rf: true` ⇒ enabled, ensemble 1); an
omitted family defaults to enabled with ensemble 1; if the file is missing, all four
families train with ensemble 1 and `re_features` off. `lgbm` requires the optional
`lightgbm` package (otherwise it is skipped with a note).

Each dataset is trained by a dedicated script. Run them individually:

```bash
python src/train_exp_tc_re_free.py   # RE-Free dataset
python src/train_exp_tc_re.py        # RE dataset
python src/train_exp_tc_all.py       # All (combined) dataset
```

Or run all three in one go (backward-compatible):

```bash
python src/train_exp_tc.py
```

**Needs (per script):**
```
outputs/Experimental_Tc_RE-Free_w_embeddings_PCA.pkl    ← train_exp_tc_re_free.py
outputs/Experimental_Tc_RE_w_embeddings_PCA.pkl         ← train_exp_tc_re.py
outputs/Experimental_Tc_all_w_embeddings_PCA.pkl        ← train_exp_tc_all.py
```

**Outputs (per script):**
```
results/<Dataset>_results.csv             (one row per ensemble member)
results/<Dataset>_results_agg.csv         (ensemble mean ± std per model/embedding)
results/exp_tc_comparison.csv             (aggregated, updated from all datasets run so far)
results/exp_tc_best_by_dataset.csv        (best by mean R², updated from all datasets run so far)
results/figures/<dataset>_<embedding>_<model>.png
results/onnx_models/<dataset>_<embedding>_<model>.onnx   (except LightGBM / re_features runs)
logs/train_exp_tc_re_free.txt  |  train_exp_tc_re.txt  |  train_exp_tc_all.txt
```

## 5. Predict Tc for new compounds

`src/predict_tc.py` predicts Tc for any chemical formula using the exported ONNX models
— you give it a formula and it does all preprocessing (embedding, PCA, scaling, and the
RE features if needed) internally.

```bash
# best model for the compound's type (RE vs RE-free is auto-detected)
python src/predict_tc.py --compound Nd2Fe14B --best

# every applicable model, as a comparison table (ensemble mean ± std)
python src/predict_tc.py --compound Fe --all

# a specific model file
python src/predict_tc.py --compound SmCo5 --model results/onnx_models/RE_raw_200D_lgbm_e0.onnx

# many compounds from a file (one formula per line)
python src/predict_tc.py --compounds-file new_materials.txt --best

# list available models
python src/predict_tc.py --list
```

**Choosing a model:** `--best`/`--all` auto-detect rare-earth content and pick the right
dataset's model(s) — `--best` uses the best **RE** model for a rare-earth compound and the
best **RE-Free** model for a rare-earth-free one. If you pass `--model` yourself, match it
to the chemistry — **RE-Free** or **All** for rare-earth-free compounds (Fe, Co, Ni…),
**RE** or **All** for rare-earth compounds (Nd₂Fe₁₄B, SmCo₅…). The RE and RE-Free models
extrapolate poorly across the RE boundary, so `predict_tc` **refuses** a mismatched
`--model` (a RE model on a RE-free compound, or vice-versa) with an error telling you to
use an `All_*` model; the `All` model is always valid.

**RE-features models:** models trained with `re_features: true` are saved with a
`_refeats` suffix and take a 207-D input. `predict_tc` detects this from the ONNX graph
and computes & appends the 7 features automatically — no extra arguments. `--best`/`--all`
resolve to these `_refeats` files when they are the ones on disk (exact embedding-only
name first, `_refeats` as fallback).


### Validate against a reference set (`src/validate_reference_data.py`)

`src/validate_reference_data.py` scores the models against an external reference list of
compounds with known Curie/Néel temperatures (`data/validation_reference.csv`). For each
compound it predicts Tc with **only the best model for that chemistry** — the best **RE**
model for rare-earth compounds, the best **RE-Free** model otherwise (from
`results/exp_tc_best_by_dataset.csv`) — as the **ensemble mean ± std** over the model's
ONNX members (never a best-of-N pick). It reuses the exact prediction path from
`predict_tc.py`, so it can't drift from the deployed predictor.

```bash
python src/validate_reference_data.py
# or point at a different reference / output file
python src/validate_reference_data.py --ref data/validation_reference.csv --out table.csv
```

It prints a table (`compound | RE? | reference | prediction | std | error | best model`),
writes the same to `results/validation_reference_predictions.csv`, and reports a summary
**MAE computed only over the true ferro/ferrimagnetic Curie temperatures** — antiferromagnets
(Néel T) and non-magnetic entries are shown for sanity but excluded from the error, since
the model only predicts a Curie temperature. See `validation_idea.txt` for the rationale
and how to read the results.

Since 2026-12-02 the table also has an **`in_training`** column (reduced-formula comparison of
each reference compound with `preprocessed_data/Experimental_Tc_all.csv`), and the summary
reports the MAE separately for the compounds that are not in the training data. With the
hold-out of step 1.6 all Curie-temperature reference compounds should be `no`.

**Validation results (predict job 33207921, 2026-12-01, `table.csv`):** all 54 Curie-temperature
reference compounds are out of sample (`in_training = no`). Over the 25 ferro/ferrimagnets
with a measured reference the MAE is **93.9 K** (median 44.6 K; 16 of 25 within 50 K); the
largest errors are under-predictions of high Curie temperatures (Fe2B −474 K, Co2MnSi
−399 K, Co −375 K). The 29 RE-free "unknown"-type compounds have a *simulated* (mean-field)
reference from UU, so they are not a like-for-like test of this experimental model
(MAE 266.9 K). Over all 54: MAE 186.8 K (median 96.0 K). For comparison, the previous
models (trained with 21 of the 25 compounds in the training data) gave a misleadingly small
MAE of 43.9 K (median 15.3 K) on the 25.

---

## Results

Metrics are on held-out 20 % test splits, reported as the **ensemble mean ± std** over
the N members (default N = 10) — not the single luckiest split. R² higher is better;
MAE and RMSE in Kelvin lower is better.

> **Current run:** all three datasets are from the latest run (SLURM jobs 33206645 RE,
> 33205010 RE-Free, 33206646 All; 2026-12-01, validation compounds held out of the training
> data, step 1.6) with the two families enabled in the shipped
> `training_config.yaml` — **LightGBM** and **Random Forest** — × 5 embeddings,
> `re_features: true` (rare-earth physics features on), N = 10 members each.
> The numbers below are taken from `results/<Dataset>_results_agg.csv` and
> `results/exp_tc_best_by_dataset.csv`. Linear and MLP were not trained in this run
> (disabled in the config).

### Best model per dataset (ensemble mean ± std)

| Dataset | Model        | Embedding |                R² |  MAE (K) |  RMSE (K) |
| ------- | ------------ | --------- | ----------------: | -------: | --------: |
| RE | **LightGBM** | raw_200D | **0.930 ± 0.010** | **40.4** | **71.7** |
| All | **LightGBM** | raw_200D | **0.857 ± 0.010** | **58.0** | **100.8** |
| RE-Free | **LightGBM** | raw_200D | **0.734 ± 0.017** | **80.4** | **133.8** |

LightGBM with the full 200-D embedding is the best model on **all three datasets**; on
RE-Free and All it is closely followed by Random Forest (raw_200D, R² 0.734 and 0.854).
RE compounds are substantially more predictable (R² ≈ **0.93**) than the combined dataset
(≈ **0.86**) and RE-Free compounds (≈ **0.73**). PCA compression does not improve accuracy
for either family; pca_8 is the weakest variant for each family on every dataset.

### All — all models × embeddings (ensemble mean ± std, with RE features)

Latest run: 2 families (LightGBM, Random Forest), `re_features: true`, N = 10 members. Sorted by R².

| Embedding | Model |   R² (mean ± std) |      MAE (K) |      RMSE (K) |
| --------- | ----- | ----------------: | -----------: | ------------: |
| **raw_200D** | **LGBM** | **0.857 ± 0.010** | **58.0 ± 1.2** | **100.8 ± 3.5** |
| raw_200D | RF | 0.854 ± 0.011 | 58.9 ± 1.4 | 101.6 ± 4.1 |
| pca_64 | LGBM | 0.851 ± 0.010 | 61.1 ± 1.4 | 102.9 ± 3.7 |
| pca_32 | RF | 0.849 ± 0.011 | 60.6 ± 1.6 | 103.5 ± 4.1 |
| pca_16 | RF | 0.849 ± 0.011 | 60.5 ± 1.6 | 103.5 ± 4.1 |
| pca_32 | LGBM | 0.849 ± 0.010 | 61.7 ± 1.5 | 103.6 ± 3.8 |
| pca_16 | LGBM | 0.843 ± 0.011 | 63.4 ± 1.5 | 105.4 ± 4.0 |
| pca_64 | RF | 0.841 ± 0.010 | 63.7 ± 1.6 | 106.3 ± 4.0 |
| pca_8 | RF | 0.835 ± 0.011 | 64.4 ± 1.5 | 108.3 ± 3.8 |
| pca_8 | LGBM | 0.825 ± 0.012 | 67.9 ± 1.5 | 111.3 ± 3.8 |

---

### RE — all models × embeddings (ensemble mean ± std, with RE features)

Latest run: 2 families (LightGBM, Random Forest), `re_features: true`, N = 10 members. Sorted by R².

| Embedding | Model |   R² (mean ± std) |      MAE (K) |      RMSE (K) |
| --------- | ----- | ----------------: | -----------: | ------------: |
| **raw_200D** | **LGBM** | **0.930 ± 0.010** | **40.4 ± 1.8** | **71.7 ± 5.2** |
| pca_64 | LGBM | 0.928 ± 0.009 | 42.2 ± 1.5 | 72.8 ± 4.7 |
| pca_32 | LGBM | 0.927 ± 0.009 | 42.7 ± 1.4 | 73.1 ± 4.7 |
| raw_200D | RF | 0.926 ± 0.010 | 43.4 ± 1.9 | 73.9 ± 5.3 |
| pca_16 | LGBM | 0.922 ± 0.009 | 45.1 ± 1.5 | 75.7 ± 4.5 |
| pca_32 | RF | 0.921 ± 0.009 | 45.5 ± 1.6 | 76.0 ± 4.9 |
| pca_16 | RF | 0.920 ± 0.009 | 45.3 ± 1.6 | 76.7 ± 4.5 |
| pca_64 | RF | 0.916 ± 0.009 | 48.9 ± 1.7 | 78.6 ± 4.6 |
| pca_8 | LGBM | 0.916 ± 0.010 | 47.4 ± 1.6 | 78.6 ± 5.0 |
| pca_8 | RF | 0.914 ± 0.009 | 47.0 ± 1.5 | 79.3 ± 4.5 |

LightGBM beats Random Forest for every embedding variant on RE (by 0.001–0.012 in R²).

---

### RE-Free — all models × embeddings (ensemble mean ± std, with RE features)

Latest run: 2 families (LightGBM, Random Forest), `re_features: true`, N = 10 members. Sorted by R². (RE features are all-zero for RE-free compounds.)

| Embedding | Model |   R² (mean ± std) |      MAE (K) |      RMSE (K) |
| --------- | ----- | ----------------: | -----------: | ------------: |
| **raw_200D** | **LGBM** | **0.734 ± 0.017** | **80.4 ± 3.1** | **133.8 ± 5.0** |
| raw_200D | RF | 0.734 ± 0.019 | 81.0 ± 3.5 | 133.8 ± 5.5 |
| pca_32 | LGBM | 0.732 ± 0.017 | 82.8 ± 3.0 | 134.6 ± 4.7 |
| pca_64 | LGBM | 0.729 ± 0.020 | 82.5 ± 3.3 | 135.1 ± 5.1 |
| pca_32 | RF | 0.729 ± 0.016 | 83.1 ± 3.8 | 135.2 ± 5.1 |
| pca_16 | RF | 0.724 ± 0.015 | 83.9 ± 3.5 | 136.4 ± 4.8 |
| pca_64 | RF | 0.717 ± 0.018 | 85.6 ± 3.6 | 138.2 ± 5.0 |
| pca_16 | LGBM | 0.715 ± 0.017 | 87.9 ± 3.6 | 138.6 ± 5.2 |
| pca_8 | RF | 0.693 ± 0.013 | 89.9 ± 2.8 | 143.8 ± 4.3 |
| pca_8 | LGBM | 0.680 ± 0.015 | 92.7 ± 2.1 | 146.9 ± 3.4 |

On the RE-Free dataset, LightGBM and Random Forest perform almost equally (R² ≈ 0.73 for
raw_200D). RE-Free remains the harder prediction task, with consistently lower R² and
larger errors than RE.

---
