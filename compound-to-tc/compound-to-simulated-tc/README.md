
# Predicting simulated Curie temperatures from compound embeddings

This pipeline trains machine learning models that predict simulated Curie temperatures
(Tc_sim, in Kelvin) directly from stoichiometric compound embeddings — without any
experimental Tc values or data augmentation.

## Pipeline overview

```mermaid
graph TD

    %% === Cluster 1: Process TC Data ===
    subgraph cluster_1["1. Process TC Data"]
        direction TB
        A0["data/curated/*_simulated.csv"] --> B0[src/process_tc_data.py]
        B0 --> A[preprocessed_data/*.csv]
    end

    %% === Cluster 2: Create Embeddings ===
    subgraph cluster_2["2. Create Embeddings"]
        direction TB
        A --> B[src/create_embeddings.py]
        B --> C[outputs/*_w_embeddings.pkl]
    end

    %% === Cluster 3: Compress Embeddings (PCA) ===
    subgraph cluster_3["3. Compress Embeddings (PCA)"]
        direction TB
        C --> D[src/compress_embeddings_pca.py]
        D --> E[outputs/*_w_embeddings_PCA.pkl]
    end

    %% === Cluster 4: Train Models ===
    subgraph cluster_4["4. Train Models"]
        direction TB
        E --> F1[src/train_sim_tc_re_free.py]
        E --> F2[src/train_sim_tc_re.py]
        E --> F3[src/train_sim_tc_all.py]

        F1 --> G1[results/RE-Free_sim_results.csv]
        F2 --> G2[results/RE_sim_results.csv]
        F3 --> G3[results/All_sim_results.csv]
    end

    %% === Styling ===
    classDef input fill:#f0f0f0,stroke:#333,stroke-width:1px,color:#000;
    classDef process fill:#e0e8ff,stroke:#333,stroke-width:1px,color:#000;
    classDef output fill:#d0e8d0,stroke:#333,stroke-width:1px,color:#000;

    class A0,A input
    class B0,B,C,D,F1,F2,F3 process
    class G1,G2,G3 output

    class cluster_1,cluster_2,cluster_3,cluster_4 fill:#ffffff,stroke:#ccc,stroke-width:1px;
```

Three datasets are trained independently (steps 3a–3c can run in any order or in parallel):
- **RE-Free** — rare-earth-free compounds (383 rows — **curated**, see §1; 392 before the validation hold-out)
- **RE** — rare-earth-containing compounds (1,145 rows; 1,148 before the hold-out)
- **All** — combined dataset (1,528 rows; 1,540 before the hold-out)

> **Note:** `src/train_sim_tc.py` is still available as a convenience script that runs all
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
> flag -- correcting many values the public databases had mislabelled as "simulated" -- and
> entries UU flagged as wrong/unusable were dropped. The raw sources were split accordingly
> into experimental/simulated files under `data/curated/`, and this (simulated-Tc) project now
> builds its datasets from the **simulation-only** curated files `data/curated/*_simulated.csv`
> and writes **simulation outputs only**. Net effect: the RE-free simulated set went from 959
> -> **392** reduced compounds (All 2,107 -> **1,540**); the RE set is unchanged (the curation
> is RE-free only). The original raw-source generator is kept at `src/process_tc_data.py.bak`.

1. **Aggregate** the curated simulation-only source files (`data/curated/*_simulated.csv`).  
2. **Clean** Tc values: remove units, symbols, and uncertainties; convert to float.  
3. **Drop** invalid (non-numeric) Tc entries.  
4. **Canonicalise & deduplicate**: reduce each formula to its pymatgen *reduced formula* (so H₂O/H₄O₂, CoFe₂O₄/Fe₂CoO₄ and other spelling / element-ordering / stoichiometric-multiple variants pool together; unparsable strings are dropped), then take the **median Tc** per reduced composition.  
5. **Flag** compositions containing rare-earth elements.  
6. **Hold out the validation compounds**: every compound of `data/validation_reference.csv` with a true Curie temperature (`is_curie_temperature = yes`, 54 compounds) is removed from the training data (reduced-formula match), so that the external validation below is genuinely out-of-sample. With the current data this removes **12** compounds (CoFeCrAl, CoNi, EuO, Gd, MnFe2O4, Co2MnSi, Ni2MnIn, Ni2MnSb, Ni2MnSn, CoFeTiSi, Co2VSn, Y3Fe5O12): All 1,540 -> **1,528**, RE 1,148 -> **1,145**, RE-free 392 -> **383**. The removed rows are listed in `preprocessed_data/excluded_validation_compounds.csv`. The non-scored controls (antiferromagnets, nonmagnetic) are not removed. `--keep-validation` restores the previous behaviour (byte-identical to the earlier files).  
7. **Split** data into RE-containing and RE-free subsets.  
8. **Save** clean, structured datasets for analysis.


Run:

```bash
python src/process_tc_data.py                    # validation compounds held out (default)
python src/process_tc_data.py --keep-validation  # previous behaviour
```

> Because the training data change, the whole chain (embeddings, PCA, training of RE-Free,
> RE and All, then validation/prediction) must be rerun after this step: first
> `run_1node-RE-free.sh` (it also does preprocessing, embeddings and PCA), then
> `run_1node-RE.sh` and `run_1node-ALL.sh`, then `run_1node-predict.sh`.

**Needs:**
```
data/curated/DS1+DS2_simulated.csv
data/curated/MagneticMaterials_All_simulated.csv
data/curated/combinded_tables_simulated.csv
data/curated/literature_values_prepared_simulated.csv
data/curated/m-tcsum_nur_new_simulated.csv
```
**Outputs:**
```
preprocessed_data/Simulation_Tc_all.csv
preprocessed_data/Simulation_Tc_RE.csv
preprocessed_data/Simulation_Tc_RE-Free.csv
preprocessed_data/Simulated_Tc.csv            (copy of Simulation_Tc_all.csv)
preprocessed_data/excluded_validation_compounds.csv   (held-out validation compounds)
```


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
preprocessed_data/Simulation_Tc_RE-Free.csv
preprocessed_data/Simulation_Tc_RE.csv
preprocessed_data/Simulation_Tc_all.csv
data/embeddings/element/matscholar200.json
```

**Outputs:**
```
outputs/Simulation_Tc_RE-Free_w_embeddings.pkl
outputs/Simulation_Tc_RE_w_embeddings.pkl
outputs/Simulation_Tc_all_w_embeddings.pkl
logs/create_embeddings.txt
```

Each pickle contains the original `composition` and `Tc_sim` columns plus a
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
outputs/Simulation_Tc_RE-Free_w_embeddings.pkl
outputs/Simulation_Tc_RE_w_embeddings.pkl
outputs/Simulation_Tc_all_w_embeddings.pkl
```

**Outputs:**
```
outputs/Simulation_Tc_RE-Free_w_embeddings_PCA.pkl
outputs/Simulation_Tc_RE_w_embeddings_PCA.pkl
outputs/Simulation_Tc_all_w_embeddings_PCA.pkl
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
python src/train_sim_tc_re_free.py   # RE-Free dataset
python src/train_sim_tc_re.py        # RE dataset
python src/train_sim_tc_all.py       # All (combined) dataset
```

Or run all three in one go (backward-compatible):

```bash
python src/train_sim_tc.py
```

 
**Outputs (per script):**
```
results/<Dataset>_sim_results.csv         (one row per ensemble member)
results/<Dataset>_sim_results_agg.csv     (ensemble mean ± std per model/embedding)
results/sim_tc_comparison.csv             (aggregated, updated from all datasets run so far)
results/sim_tc_best_by_dataset.csv        (best by mean R², updated from all datasets run so far)
results/figures/<dataset>_<embedding>_<model>.png
results/onnx_models/<dataset>_<embedding>_<model>.onnx   (LightGBM needs onnxmltools;
                                                          re_features adds a _refeats, raw_200D-only, 207-D variant)
logs/train_sim_tc_re_free.txt  |  train_sim_tc_re.txt  |  train_sim_tc_all.txt
```

## 5. Predict Tc for new compounds

`src/predict_tc.py` predicts (simulated) Tc for any chemical formula using the exported
ONNX models — you give it a formula and it does all preprocessing (embedding, PCA,
scaling, and the RE features if needed) internally.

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
`results/sim_tc_best_by_dataset.csv`) — as the **ensemble mean ± std** over the model's ONNX
members (never a best-of-N pick). It reuses the exact prediction path from `predict_tc.py`,
so it can't drift from the deployed predictor.

```bash
python src/validate_reference_data.py
# or point at a different reference / output file
python src/validate_reference_data.py --ref data/validation_reference.csv --out table.csv
```

It prints a table (`compound | RE? | reference | prediction | std | error | best model`),
writes the same to `results/validation_reference_predictions.csv`, and reports a summary MAE
over the true ferro/ferrimagnetic Curie temperatures — antiferromagnets (Néel T) and
non-magnetic entries are shown for sanity but excluded from the error stat.

The last column, `in_training`, states whether the compound (as a reduced formula) is in the
training data `preprocessed_data/Simulation_Tc_all.csv`, and the summary reports the MAE
separately for compounds in and not in the training data. Since step 6 of the preprocessing
removes the Curie-temperature reference compounds, all of them should be `no` (with the
earlier models, 12 of the 54 were in the training data: MAE 90 K in-sample vs 200 K
out-of-sample).

**Validation results (predict job 33208457, 2026-12-01, `table.csv`):** all 54
Curie-temperature reference compounds are out of sample (`in_training = no`). Against the
25 *experimental* references (ferro/ferrimagnets) the MAE is **224.9 K** (median 201.3 K;
previous models 204.7 K / 182.6 K); against the 29 like-for-like *simulated* references
from UU (mostly Heuslers) it is **184.1 K** (median 177.6 K; previous models, with 7 of the
29 in the training data, 150.0 K / 115.5 K). Over all 54: MAE 203.0 K (median 193.0 K).

> **Note (simulated model):** the reference values are *experimental* Curie/Néel temperatures,
> whereas this model predicts a *simulated* (DFT / spin-dynamics) Tc; read the error column as
> bundling that simulation-vs-experiment offset with model error, not pure accuracy. See
> `validation_idea.txt`.

---

## Results

Metrics are on held-out 20 % test splits, reported as the **ensemble mean ± std** over
the N members (default N = 10) — not the single luckiest split. R² higher is better;
MAE and RMSE in Kelvin lower is better.

> **Current run:** all three datasets are from the latest run (SLURM jobs 33207459 RE,
> 33207099 RE-Free, 33207461 All; 2026-12-01, validation compounds held out of the training
> data, step 1.6) with the two families enabled in the shipped
> `training_config.yaml` — **Random Forest** and **LightGBM** — × 5 embeddings,
> `re_features: true` (rare-earth physics features on), N = 10 members each.
> The numbers below are taken from `results/<Dataset>_sim_results_agg.csv` and
> `results/sim_tc_best_by_dataset.csv`. Linear and MLP were not trained in this run
> (disabled in the config). The simulated-Tc datasets are small (RE 1,145 rows,
> RE-Free 383, All 1,528), so the per-split variance is sizeable (note the ± std).

### Best model per dataset (ensemble mean ± std)

| Dataset | Rows | Model | Embedding | R² | MAE (K) | RMSE (K) |
| ------- | ---: | ----- | --------- | -: | ------: | -------: |
| RE | 1,145 | **Random Forest** | raw_200D | **0.770 ± 0.054** | **57.3 ± 4.3** | **93.5 ± 10.8** |
| All | 1,528 | **Random Forest** | raw_200D | **0.686 ± 0.059** | **92.0 ± 7.4** | **154.9 ± 21.9** |
| RE-Free | 383 | **Random Forest** | raw_200D | **0.376 ± 0.161** | **184.3 ± 13.1** | **259.1 ± 43.0** |

Random Forest with the full 200-D embedding is the best model on **all three datasets**.
RE compounds are by far the most predictable (R² ≈ **0.77**), followed by the combined
dataset (≈ **0.69**); the curated RE-Free set (383 compounds) is the hardest
(R² ≈ **0.38**, with a large spread of ± 0.16 between splits). PCA compression does not
improve the best model on any dataset.

### All — all models × embeddings (ensemble mean ± std, with RE features)

Latest run: 2 families (Random Forest, LightGBM), `re_features: true`, N = 10 members. Sorted by R².

| Embedding | Model |   R² (mean ± std) |      MAE (K) |      RMSE (K) |
| --------- | ----- | ----------------: | -----------: | ------------: |
| **raw_200D** | **RF** | **0.686 ± 0.059** | **92.0 ± 7.4** | **154.9 ± 21.9** |
| pca_32 | RF | 0.670 ± 0.053 | 96.3 ± 7.2 | 158.9 ± 20.1 |
| pca_64 | RF | 0.668 ± 0.048 | 98.5 ± 7.2 | 159.5 ± 19.1 |
| pca_16 | RF | 0.665 ± 0.061 | 96.1 ± 8.2 | 160.1 ± 21.6 |
| raw_200D | LGBM | 0.659 ± 0.067 | 93.2 ± 8.0 | 161.6 ± 23.6 |
| pca_32 | LGBM | 0.656 ± 0.062 | 98.4 ± 8.2 | 162.2 ± 21.8 |
| pca_64 | LGBM | 0.652 ± 0.063 | 97.3 ± 7.7 | 163.0 ± 21.8 |
| pca_8 | RF | 0.650 ± 0.059 | 97.9 ± 7.9 | 163.4 ± 20.4 |
| pca_16 | LGBM | 0.640 ± 0.070 | 101.5 ± 10.0 | 165.9 ± 23.1 |
| pca_8 | LGBM | 0.630 ± 0.086 | 100.6 ± 10.8 | 167.8 ± 26.0 |

Random Forest beats LightGBM for every embedding variant on the combined dataset.

---

### RE — all models × embeddings (ensemble mean ± std, with RE features)

Latest run: 2 families (Random Forest, LightGBM), `re_features: true`, N = 10 members. Sorted by R².

| Embedding | Model |   R² (mean ± std) |      MAE (K) |      RMSE (K) |
| --------- | ----- | ----------------: | -----------: | ------------: |
| **raw_200D** | **RF** | **0.770 ± 0.054** | **57.3 ± 4.3** | **93.5 ± 10.8** |
| pca_64 | LGBM | 0.753 ± 0.061 | 58.3 ± 3.4 | 96.9 ± 9.7 |
| raw_200D | LGBM | 0.751 ± 0.056 | 59.7 ± 3.3 | 97.4 ± 10.2 |
| pca_32 | LGBM | 0.750 ± 0.061 | 58.8 ± 3.8 | 97.6 ± 10.2 |
| pca_32 | RF | 0.739 ± 0.057 | 62.0 ± 3.9 | 99.8 ± 9.8 |
| pca_16 | RF | 0.738 ± 0.063 | 61.1 ± 4.3 | 99.7 ± 10.5 |
| pca_16 | LGBM | 0.736 ± 0.065 | 60.6 ± 4.6 | 100.2 ± 10.4 |
| pca_64 | RF | 0.717 ± 0.053 | 64.8 ± 2.9 | 104.2 ± 8.4 |
| pca_8 | LGBM | 0.712 ± 0.059 | 64.8 ± 3.4 | 104.9 ± 10.2 |
| pca_8 | RF | 0.709 ± 0.067 | 63.9 ± 4.4 | 105.4 ± 11.5 |

On RE the two families are close: Random Forest raw_200D has the highest R², the lowest MAE
and the lowest RMSE, while LightGBM is slightly better than Random Forest on the PCA-32 and
PCA-64 variants; all differences are well within one standard deviation.

---

### RE-Free — all models × embeddings (ensemble mean ± std, with RE features)

Latest run: 2 families (Random Forest, LightGBM), `re_features: true`, N = 10 members. Sorted by R². (RE features are all-zero for RE-free compounds.)

| Embedding | Model |   R² (mean ± std) |      MAE (K) |      RMSE (K) |
| --------- | ----- | ----------------: | -----------: | ------------: |
| **raw_200D** | **RF** | **0.376 ± 0.161** | **184.3 ± 13.1** | **259.1 ± 43.0** |
| pca_32 | LGBM | 0.367 ± 0.172 | 194.5 ± 20.0 | 260.7 ± 44.5 |
| pca_64 | LGBM | 0.356 ± 0.181 | 193.9 ± 17.2 | 263.6 ± 49.6 |
| pca_64 | RF | 0.352 ± 0.159 | 193.3 ± 17.2 | 265.5 ± 48.0 |
| pca_32 | RF | 0.351 ± 0.161 | 194.3 ± 14.1 | 264.0 ± 38.6 |
| raw_200D | LGBM | 0.350 ± 0.195 | 182.5 ± 16.2 | 263.8 ± 46.7 |
| pca_16 | RF | 0.314 ± 0.136 | 200.1 ± 13.1 | 272.9 ± 39.8 |
| pca_16 | LGBM | 0.310 ± 0.161 | 197.4 ± 11.5 | 272.8 ± 42.1 |
| pca_8 | RF | 0.305 ± 0.124 | 204.0 ± 17.2 | 275.6 ± 42.4 |
| pca_8 | LGBM | 0.244 ± 0.171 | 213.0 ± 20.6 | 286.2 ± 44.9 |

On the curated RE-Free dataset Random Forest raw_200D is best, but the two families are
within one standard deviation of each other on every embedding variant. With only 383
compounds, RE-Free is the hardest task: R² stays below 0.4 and the RMSE is about 260 K.
