python3
# ML model for systematic errors between simulations and experimental measurements of the Curie temperature

This codebase implements various machine learning models to predict experimental Curie temperatures from simulated values. Additionally, chemical property information is incorporated via an embedding representation. 

## Current version of model
v0.3 — curated re-build (November 2026, re-run on 2026-12-15 as SLURM job 34068382 with ONNX export of the deployed no-embedding models and the Random Forest small-sample fix); deployed models are the non-augmented delta-learning models (see *Model Performance Comparison*). Previous: v0.2.


## 0. Installation
Use requirements.txt. In addition pytorch, compatible with your system, must be installed
- PyTorch (version matching your hardware, see: https://pytorch.org/get-started/locally/)

### ONNX export/prediction (optional)
The ONNX export (during training) and `src/predict_tc.py` need three extra packages. They are
**included in `requirements.txt`** (pinned), so `pip install -r requirements.txt` covers them;
to add them to an existing environment:

```
pip install skl2onnx onnxmltools onnxruntime
```

- `skl2onnx` — export the Linear / Random Forest models (and, with `onnxmltools` registered,
  LightGBM) to ONNX.
- `onnxmltools` — provides the LightGBM→ONNX converter. If missing, **LightGBM** export is
  skipped (other families still export).
- `onnxruntime` — load and run the `.onnx` models in `src/predict_tc.py`.

If none of these are installed, training still completes — ONNX export is simply skipped with a
message (see §5). MLP export additionally uses `torch.onnx` (already covered by PyTorch above).
Verified with `skl2onnx` 1.20, `onnxmltools` 1.16, `onnxruntime` 1.26.

## Running the full pipeline

End-to-end, in order, from the project root (each stage is documented in its own section below):

```
# Stage 0–3 : data preparation
python3 -m src.build_merged_tc          # §0 -> data/merged_curie_temp.csv (reduced-formula dedup, curated exp/sim split)
python3 -m src.augment_data             # §1 -> outputs/Pairs_*, Augm_*
python3 -m src.create_embeddings        # §2 -> outputs/*_w_embeddings.pkl
python3 -m src.compress_embedding_PCA   # §3 -> outputs/*_w_embeddings_PCA.pkl

# Stage 4 : training (config-driven, see §4.0; also exports ONNX, see §5.1)
python3 -m src.training_original
python3 -m src.training_original_emb
python3 -m src.training_augmented
python3 -m src.training_augmented_emb

# Stage 5 : prediction (see §5.2)
python3 -m src.predict_tc --compound Nd2Fe14B --tc-sim 550
```

On the cluster, the SLURM scripts run the whole chain (stages 0–4) in one job:
- **`run_1node-RE.sh`** — uses the default `training_config.yaml`.
- **`run_1node-RE-delta-learning.sh`** — the delta-learning experiment (`--config training_config.delta.yaml`).

Both start from `build_merged_tc` and use `set -e`, so a failing stage aborts the job instead of
silently training on stale intermediates. Model selection and the `delta_learning` / `re_features`
/ `cv` options are read from the config file (§4.0) — no CLI flags needed.

### Cleaning up before a fresh run — `clean.sh`

Old artifacts of earlier runs are not overwritten when a later run produces fewer or differently
named files (e.g. stale per-model files, PySR run directories, ONNX models), so start a fresh run
from a clean tree:

```
./clean.sh -n        # dry run: list what would be removed, delete nothing
./clean.sh           # list, then ask for confirmation
./clean.sh -y        # delete without asking
```

**Deletes** everything the pipeline regenerates: `data/merged_curie_temp.csv`,
`data/merged_curie_temp_RE.csv`, `data/merged_curie_temp_RE-free.csv` (stage 0), the contents of
`outputs/`, `results/` (incl. `results/onnx_models/`) and `figures/` (deliverable figures 1, 3, 4),
and `logs/*.txt`.

**Preserves** the SLURM output (`RE*.out.*` / `RE*.err.*`), `data/raw/`, `data/curated/`,
`data/embeddings/`, `data/*_with_srcs_references.csv` (written by
`src.build_merged_tc_with_srcs_references`, not part of the SLURM pipeline), data backups, the
README files, `src/`, scripts, configs and `demonstrator_notebook/`.

After the new run, regenerate the deliverable figures with `python3 plot_figure1_delta_tc_hist.py`
and `python3 make_figures_3_4_best_model_parity.py`.

# Data Processing


```mermaid
flowchart TB

%% =========================
%% Styles
%% =========================
classDef input fill:#D6EAF8,stroke:#2E86C1,stroke-width:2px,color:#000;
classDef process fill:#D5F5E3,stroke:#27AE60,stroke-width:2px,color:#000;
classDef output fill:#FDEBD0,stroke:#E67E22,stroke-width:2px,color:#000;

%% =========================
%% 0. Build merged dataset (run first if the merged CSV is missing)
%% =========================
subgraph cluster_build["0. Build merged dataset"]
    direction TB

    R0["data/raw/ sources:\nm-tcsum_nur_new.csv, sd_tc_data.csv, DS1+DS2.csv,\nliterature_values_prepared.csv, combinded_tables.csv/.xlsx, MagneticMaterials_All.csv\n+ data/curated/ (UU audit)"]
    Bb["python3 -m src.build_merged_tc"]

    R0 --> Bb
    Bb --> A0
end

%% =========================
%% 1. Data Augmentation
%% =========================
subgraph cluster_0["1. Data Augmentation (Bootstrap Sampling)"]
    direction TB

    A0["./data/merged_curie_temp.csv"]
    B0["python3 -m src.augment_data"]

    A0 --> B0

    B0 --> O1["./outputs/Pairs_*.csv"]
    B0 --> O2["./outputs/Augm_sim_*.csv"]
    B0 --> O3["./outputs/Augm_exp_*.csv"]
    B0 --> O4["./outputs/Augm_combined_*.csv"]
    B0 --> O5["./outputs/distributions_plots/*.png"]
end

%% =========================
%% 2. Create Embeddings
%% =========================
subgraph cluster_1["2. Create Embeddings"]
    direction TB

    A1["./data/embeddings/element/matscholar200.json"]
    A2["./outputs/Pairs_all_emb.csv"]
    A3["./outputs/Augm_combined_all_emb.csv"]

    B1["python3 -m src.create_embeddings"]

    A1 --> B1
    A2 --> B1
    A3 --> B1

    B1 --> O7["./outputs/embeddings_tsne_plots/*.png"]
    B1 --> O8["./outputs/*embeddings.pkl"]
end

%% =========================
%% 3. PCA Compression
%% =========================
subgraph cluster_2["3. PCA Compression of Embeddings"]
    direction TB

    A4["./outputs/*embeddings.pkl"]
    B2["python3 -m src.compress_embedding_PCA"]

    A4 --> B2

    B2 --> O10["./outputs/*embeddings_PCA.pkl"]
end

%% =========================
%% Pipeline Flow
%% =========================
O5 --> A2
O4 --> A3
O8 --> A4

%% =========================
%% Apply Classes
%% =========================
class A0,A1,A2,A3,A4,R0 input;
class B0,B1,B2,Bb process;
class O1,O2,O3,O4,O5,O7,O8,O10 output;

%% =========================
%% Subgraph Styling
%% =========================
style cluster_build fill:#F4F6F7,stroke:#5D6D7E,stroke-width:2px
style cluster_0 fill:#F8F9FA,stroke:#5D6D7E,stroke-width:2px
style cluster_1 fill:#F4F6F7,stroke:#5D6D7E,stroke-width:2px
style cluster_2 fill:#F8F9FA,stroke:#5D6D7E,stroke-width:2px
```

## 0. Build merged dataset

Aggregates the experimental and simulated Curie temperatures from the raw sources into a
single lean training table, `./data/merged_curie_temp.csv`. **Run this first if that file
does not exist** (or when the raw sources change); every later stage depends on it.

For each composition, all simulated (resp. experimental) Tc values from every source are
pooled and reduced with a **single median** (one median, every source included — not a
per-source pre-average and not a median-of-medians). Compositions are first
canonicalised to their pymatgen reduced formula, so spelling variants of one compound
pool into a single row.

The experimental/simulated classification is curated:
- **NEMAD rows of unknown provenance** (`Experimental` empty) are dropped; only
  `Experimental == True` counts as experimental and `== False` as simulated.
- **RE-free compounds** use the UU provenance audit in `./data/curated/`, applied per
  value: a value from a measurement source is always experimental; a value from a theory
  source stays simulated unless the audit says it is really a measurement (then it is
  moved to experimental), and it is dropped if the audit flags the compound as wrong
  (`_dropped_flagged_wrong.csv`). RE compounds keep their source flags.

With the current data this gives 17,045 compounds and 787 pairs (662 RE / 125 RE-free).

Run:

```
python3 -m src.build_merged_tc
```

NEEDS:
- raw sources in `./data/raw/` (fallback `./data/`): m-tcsum_nur_new.csv, sd_tc_data.csv,
  DS1+DS2.csv, literature_values_prepared.csv, combinded_tables.csv (or .xlsx, needs
  `openpyxl`), MagneticMaterials_All.csv
- the curated split files in `./data/curated/` (`*_experimental.csv`, `*_simulated.csv`,
  `_dropped_flagged_wrong.csv`)

Options: `--raw-dir`, `--curated-dir`, `--out`.

OUTPUT — `./data/merged_curie_temp.csv` (plus the subsets `merged_curie_temp_RE.csv` and
`merged_curie_temp_RE-free.csv`), a plain CSV with columns:
```
composition, Tc_sim, Tc_exp, contains_rare_earth, use_for_emb
```
(`Tc_delta = Tc_exp − Tc_sim` and `pair_exists = both present` are derived downstream.)

## 1. Data augmentation

Executing the code below performs data augmentation on missing experimental values using bootstrap sampling.

Run:

```
python3 -m src.augment_data
```

NEEDS:

- ./data/merged_curie_temp.csv


OUTPUT:
```
- stdout
- ./outputs/Pairs_all.csv
- ./outputs/Pairs_RE.csv
- ./outputs/Pairs_RE_Free.csv
- ./outputs/Pairs_all_emb.csv
- ./outputs/Pairs_RE_emb.csv
- ./outputs/Pairs_RE_Free_emb.csv
- ./outputs/Augm_sim_all.csv          # Phase 1: paired + Tc_sim-only (mock Tc_exp)
- ./outputs/Augm_sim_RE.csv
- ./outputs/Augm_sim_RE_Free.csv
- ./outputs/Augm_sim_all_emb.csv
- ./outputs/Augm_sim_RE_emb.csv
- ./outputs/Augm_sim_RE_Free_emb.csv
- ./outputs/Augm_exp_all.csv          # Phase 2: paired + Tc_exp-only (mock Tc_sim)
- ./outputs/Augm_exp_RE.csv
- ./outputs/Augm_exp_RE_Free.csv
- ./outputs/Augm_exp_all_emb.csv
- ./outputs/Augm_exp_RE_emb.csv
- ./outputs/Augm_exp_RE_Free_emb.csv
- ./outputs/Augm_combined_all.csv     # Phase 3: Phase 1 + Phase 2 (used for training)
- ./outputs/Augm_combined_RE.csv
- ./outputs/Augm_combined_RE_Free.csv
- ./outputs/Augm_combined_all_emb.csv
- ./outputs/Augm_combined_RE_emb.csv
- ./outputs/Augm_combined_RE_Free_emb.csv
- ./outputs/distributions_plots/*.png
```

## 2. Creation of embeddings

Stoichiometric embeddings are created from the Matscholar200 embeddings
using an element-abundance weighted sum approach. For example:
    H2O embedding = 2 × [H embedding] + 1 × [O embedding]

Run:

```
python3 -m src.create_embeddings
```

NEEDS:
- ./data/embeddings/element/matscholar200.json
- ./outputs/Pairs_all_emb.csv
- ./outputs/Pairs_RE_emb.csv
- ./outputs/Pairs_RE_Free_emb.csv
- ./outputs/Augm_combined_all_emb.csv  (required)
- ./outputs/Augm_combined_RE_emb.csv   (required)
- ./outputs/Augm_combined_RE_Free_emb.csv  (required)
- ./outputs/Augm_exp_all_emb.csv       (optional, processed when present)
- ./outputs/Augm_exp_RE_emb.csv        (optional)
- ./outputs/Augm_exp_RE_Free_emb.csv   (optional)
- ./outputs/Augm_sim_all_emb.csv       (optional)
- ./outputs/Augm_sim_RE_emb.csv        (optional)
- ./outputs/Augm_sim_RE_Free_emb.csv   (optional)

OUTPUT:
```
- stdout
- ./outputs/embeddings_tsne_plots/*.png
- ./outputs/*embeddings.pkl
```

## 3. Compress embeddings with PCA
Create PCA-compressed embeddings for the paired Curie temperature dataset.
It computes PCA components of sizes 8, 16, 32, and 64 to ensure they are available
for the training scripts.

Run:

```
python3 -m src.compress_embedding_PCA
```

NEEDS:
- ./outputs/*embeddings.pkl

OUTPUT:
```
- stdout
- ./outputs/*embeddings_PCA.pkl
```
# Modeling

## 4. Model Training

Train baseline models on original (non-augmented, non-embedding) data. Namely, 

· Symbolic regression: stoichiometry was disregarded
· LASSO regression,
· RIDGE regression,
· Random Forest,
· LightGBM (gradient-boosted trees),
· FCNN.

The materials dataset is evaluated separately for RE and RE-free samples to account
for potential differences in data distribution and model behavior. Experiments on the
combined (“All”) dataset are included as a global baseline to assess generalization.

## 4.0 Training configuration (`training_config.yaml`)

All four training scripts (`training_original[_emb].py`, `training_augmented[_emb].py`)
read a single config file at the project root, so a run is fully reproducible from one
file and the SLURM scripts need no arguments. It controls the three options that used to
be CLI flags **and** which model families are trained:

```yaml
delta_learning: false   # train on the correction (Tc_exp - Tc_sim); was --delta-learning
re_features:    false   # append 7 rare-earth physics features;        was --re-features
cv:             0        # K-fold CV for headline metrics (0 = single split); was --cv N

models:                 # switch individual families on/off (faster turnaround)
  sr:     {enabled: true}    # Symbolic Regression (PySR) — slowest; needs pysr + Julia backend
  linear: {enabled: true}    # LASSO / Ridge / LinearRegression
  rf:     {enabled: true}    # Random Forest
  lgbm:   {enabled: true}    # LightGBM
  mlp:    {enabled: true}    # FCNN / PyTorch MLP — slow
```

**Shipped default** enables all five families (`sr`, `linear`, `rf`, `lgbm`, `mlp`) so a run
produces the full comparison. On the curated delta-learning run the families are close — all
within ~0.01 R² of each other — and the **best family depends on the split**: Random Forest for
All-Pairs, Ridge for RE-Pairs and LightGBM for RE-Free-Pairs (see *Model Performance Comparison*).
For faster turnaround you can disable the two slow families (`sr`, `mlp`) and keep the three fast
ones (`linear`, `rf`, `lgbm`), at a negligible accuracy cost. Flip any family with
`enabled: false` (a missing key defaults to enabled).

Overrides:
- A CLI flag still wins if explicitly passed, e.g. `python3 -m src.training_original --delta-learning`.
- `--config PATH` selects a different YAML. The delta-learning experiment lives in
  `training_config.delta.yaml` (`delta_learning: true`, `re_features: true`, `cv: 5`) and is
  launched by `run_1node-RE-delta-learning.sh` via `--config training_config.delta.yaml`.

## 4.1 Orginal dataset

Run:

```
python3 -m src.training_original
```

NEEDS:
- ./outputs/Pairs_all.csv
- ./outputs/Pairs_RE.csv
- ./outputs/Pairs_RE_Free.csv

OUTPUT:
```
- stdout
- ./results/figures/All-Pairs_*_no_emb.png
- ./results/figures/RE-Pairs_*_no_emb.png
- ./results/figures/RE-Free-Pairs_*_no_emb.png
- ./results/original_[model]
- ./results/original_comparison/*.csv
```

## 4.2 Orginal dataset with stoichiometric embedding
Train models on original data with stoichiometric embeddings as additional input to the simulate value.

Run:

```
python3 -m src.training_original_emb
```

NEEDS:
- ./outputs/Pairs_RE_Free_emb.csv
- ./outputs/Pairs_RE_emb.csv
- ./outputs/Pairs_all_emb.csv
- ./outputs/Pairs_RE_Free_emb_w_embeddings.pkl
- ./outputs/Pairs_RE_Free_emb_w_embeddings_PCA.pkl
- ./outputs/Pairs_RE_emb_w_embeddings.pkl
- ./outputs/Pairs_RE_emb_w_embeddings_PCA.pkl
- ./outputs/Pairs_all_emb_w_embeddings.pkl
- ./outputs/Pairs_all_emb_w_embeddings_PCA.pkl


OUTPUT:
```
- stdout
- ./results/original_emb_[model]
- ./results/original_emb_comparison/*.csv
- ./results/figures/All-Pairs_[model]_[None|pca_*].png
- ./results/figures/RE_Pairs_[model]_[None|pca_*].png
```

## 4.3 Augmented dataset

Train baseline models on augmented data (no embeddings).

Run:

```
python3 -m src.training_augmented
```

NEEDS:
- ./outputs/Augm_exp_all.csv
- ./outputs/Augm_exp_RE.csv
- ./outputs/Augm_exp_RE_Free.csv
- ./outputs/Augm_sim_all.csv
- ./outputs/Augm_sim_RE.csv
- ./outputs/Augm_sim_RE_Free.csv
- ./outputs/Augm_combined_all.csv
- ./outputs/Augm_combined_RE.csv
- ./outputs/Augm_combined_RE_Free.csv

OUTPUT:
```
- stdout
- ./results/augmented_[model]/{variant}/      (variant: exp_augmented, sim_augmented, combined_augmented)
- ./results/figures/{variant}/[All|RE|RE-Free]-Augm_*_no_emb.png
- ./results/figures/{variant}/[All|RE|RE-Free]-Augm_SR.png
- ./results/augmented_comparison/{variant}/augmented_models_comparison.csv
- ./results/augmented_comparison/{variant}/augmented_best_by_dataset.csv
- ./results/augmented_comparison/{variant}/augmented_comparison_pivot.csv
- ./results/augmented_comparison/augmented_all_variants_comparison.csv
- ./results/augmented_comparison/augmented_all_variants_best.csv
- ./results/augmented_comparison/augmented_cross_variant_pivot.csv
```



## 4.4 Augmented dataset with stoichiometry embedding
Train models on augmented data WITH EMBEDDINGS.

Run:

```
python3 -m src.training_augmented_emb
```

NEEDS:
- ./outputs/Augm_exp_all_emb_w_embeddings[_PCA].pkl
- ./outputs/Augm_exp_RE_emb_w_embeddings[_PCA].pkl
- ./outputs/Augm_exp_RE_Free_emb_w_embeddings[_PCA].pkl
- ./outputs/Augm_sim_all_emb_w_embeddings[_PCA].pkl
- ./outputs/Augm_sim_RE_emb_w_embeddings[_PCA].pkl
- ./outputs/Augm_sim_RE_Free_emb_w_embeddings[_PCA].pkl
- ./outputs/Augm_combined_all_emb_w_embeddings[_PCA].pkl
- ./outputs/Augm_combined_RE_emb_w_embeddings[_PCA].pkl
- ./outputs/Augm_combined_RE_Free_emb_w_embeddings[_PCA].pkl

(For each file the _PCA.pkl variant is preferred; plain .pkl is used as fallback.)

OUTPUT:
```
- stdout
- ./results/augmented_emb_[model]/{variant}/      (variant: exp_augmented, sim_augmented, combined_augmented)
- ./results/figures/{variant}/[All|RE|RE-Free]-Augm_[model]_[None|pca_*].png
- ./results/augmented_emb_comparison/{variant}/augmented_emb_models_comparison.csv
- ./results/augmented_emb_comparison/{variant}/augmented_emb_best_by_dataset.csv
- ./results/augmented_emb_comparison/{variant}/augmented_emb_comparison_pivot.csv
- ./results/augmented_emb_comparison/augmented_emb_all_variants_comparison.csv
- ./results/augmented_emb_comparison/augmented_emb_all_variants_best.csv
- ./results/augmented_emb_comparison/augmented_emb_cross_variant_pivot.csv
```
## 5. ONNX export & prediction

### 5.1 ONNX export (automatic during training)

While the training scripts run, each trained model of a **servable** variant is exported to ONNX
under `results/onnx_models/`. This happens automatically — no extra step — and never breaks
training (export failures are caught and reported).

- **Families exported:** Linear, Random Forest, LightGBM, MLP. **Symbolic Regression is not
  exported** (a symbolic expression is not a tensor graph).
- **No-embedding variant (the deployed models)** — written by `training_original.py` /
  `training_augmented.py`, marker `_noemb`, input `X = [RE-features(7)? | Tc_sim(1)]`. These are
  the models of the *Model Performance Comparison*; the deployed one per split is the best family
  in `results/original_comparison/original_best_by_dataset.csv` (`predict_tc --deployed`, §5.2).
  *(Added 2026-12-15; first produced by job 34068382: 12 Pairs + 36 augmented `_noemb` files.)*
- **Raw-200D embedding variant** — written by `training_original_emb.py` /
  `training_augmented_emb.py`, no marker, input `X = [embedding(200) | RE-features(7)? | Tc_sim(1)]`.
  These are **not** the deployed models and are trained only on the embeddable pairs (All 678,
  RE 587, RE-Free 91).
- **PCA variants are not exported:** they use an *offline* PCA (`compress_embedding_PCA.py`)
  whose fitted object is not persisted, so they cannot be served from a formula.
- **Random Forest on small sets:** with fewer than 100 training samples (RE-Free-Pairs with
  embedding: 72) the RF uses `RandomizedSearchCV` (same distributions, 50 candidates) instead of
  the successive-halving search, which needs at least 100 samples and crashed in the November run
  (job 31932461). Larger sets keep the unchanged halving search. Since job 34068382
  `RE-Free-Pairs_rf_refeats_delta.onnx` is therefore exported as well (96 ONNX files in total).
- **The exported model is the single-split model** (fitted on the 80 % training split after
  hyperparameter tuning); the reported R² are 5-fold CV means of the same configuration.
- **Requires** `skl2onnx`, `onnxmltools` (for LightGBM) and `onnxruntime` in the environment;
  if absent, export is skipped with a message and training still completes.
- **Each ONNX encodes its full input** with any `StandardScaler` (Linear/MLP) bundled in.
  File names:

  ```
  <Dataset>[_<augvariant>]_<family>[_noemb][_refeats][_delta].onnx
  e.g.  All-Pairs_rf_noemb_refeats_delta.onnx      (deployed All model, no embedding)
        RE-Free-Pairs_lgbm_refeats_delta.onnx      (raw-200D embedding model)
        RE-Augm_combined_augmented_lgbm.onnx
  ```
  `_noemb` = no-embedding model (input 7+1 D with `_refeats`, else 1 D); `_refeats` = trained with
  `re_features:true`; `_delta` = trained with `delta_learning:true` (the model outputs the
  correction `Tc_exp - Tc_sim`, so the predictor adds `Tc_sim` back).

### 5.2 Prediction — `src/predict_tc.py`

Predicts the (corrected) **experimental** Curie temperature `Tc_exp` for a compound from the
ONNX models in `results/onnx_models/`. Because this is the sim→exp **correction** model — not a
direct compound→Tc predictor — you must supply **both** the chemical formula **and its simulated
Curie temperature** `Tc_sim` (the models take `Tc_sim` as their last input feature). There is no
way to correct a simulated value you don't provide.

**Run:**

```
# Run only the deployed models (best no-embedding Pairs model per matching split):
python -m src.predict_tc --compound Nd2Fe14B --tc-sim 550 --deployed

# Run every model matching the compound's chemistry and tabulate the results:
python -m src.predict_tc --compound Nd2Fe14B --tc-sim 550

# Or run one specific model:
python -m src.predict_tc --compound Fe3Pt --tc-sim 420 \
    --model results/onnx_models/RE-Free-Pairs_lgbm_noemb_refeats_delta.onnx
```

**Arguments:**

| Flag | Required | Description |
|------|----------|-------------|
| `--compound` | yes | Chemical formula, e.g. `Nd2Fe14B`. |
| `--tc-sim`   | yes | Simulated Curie temperature `Tc_sim` [K] for this compound (the model input). |
| `--model`    | no  | Path to a single `.onnx` model. Omit to run **all** chemistry-matching models. |
| `--deployed` | no  | Run only the deployed models: for `All-Pairs` and the matching `RE-Pairs`/`RE-Free-Pairs` split, the `_noemb` model of the best family in `results/original_comparison/original_best_by_dataset.csv`. |

**How it works:** for embedding models it computes the 200-D matscholar200 embedding (skipped for
`_noemb` models), appends the 7 RE features **iff** the model file is `_refeats`, appends `Tc_sim`
**last**, runs the ONNX, and — for `_delta` models — adds `Tc_sim` back to turn the predicted
correction into `Tc_exp`. If the formula cannot be embedded (e.g. doping notation such as
`(Ba,F)2Mn2Se2O`), the embedding models report an error while the `_noemb` models still run. With no `--model`, it routes by
chemistry: **RE** compounds → `RE-*` models, **RE-free** → `RE-Free-*`; `All-*` models always apply.

**NEEDS:**
- `data/embeddings/element/matscholar200.json` (element embeddings)
- `src/re_features.py` (the same RE-feature module the trainer used)
- `results/onnx_models/*.onnx` (produced by the training scripts, §5.1)
- `results/original_comparison/original_best_by_dataset.csv` (for `--deployed`)
- `onnxruntime` + `pymatgen` installed (see §0)

**OUTPUT:** a table on stdout, one row per model, e.g. (`--deployed`, models of job 34068382):

```
Compound : Nd2Fe14B   (RE)
Tc_sim   : 550.0 K   ->  predicted Tc_exp:
------------------------------------------------------------------------
model (onnx)                                               Tc_exp [K]
------------------------------------------------------------------------
All-Pairs_rf_noemb_refeats_delta.onnx                           532.7
RE-Pairs_linear_noemb_refeats_delta.onnx                        525.0
------------------------------------------------------------------------
```

## 📈 Model Performance Comparison

**Best (deployed) model per dataset** — curated re-build (November 2026), delta-learning
experiment (`training_config.delta.yaml`: `delta_learning:true`, `re_features:true`, `cv:5`),
all five families (Linear, Random Forest, LightGBM, MLP, symbolic regression/PySR). Numbers are
from the re-run of 2026-12-15 (SLURM job 34068382); the deterministic families (Linear, Random
Forest, LightGBM) reproduce the November run (job 31932461) exactly, while MLP and PySR differ by
up to ~0.01 in R² from run to run. R², RMSE and MAE are **5-fold
cross-validated means** on the reduced-formula-deduplicated **paired** data. The deployed
models use **no augmentation** and **no embedding** (see the note below).

| Dataset       | Best model     | Embedding | R²    | RMSE [K] | MAE [K] |
|---------------|----------------|-----------|-------|----------|---------|
| All-Pairs     | Random Forest  | none      | 0.847 | 91.7     | 35.3    |
| RE-Pairs      | Ridge (Linear) | none      | 0.894 | 51.1     | 19.6    |
| RE-Free-Pairs | LightGBM       | none      | 0.599 | 182.8    | 118.5   |

> **RE-free is the hard case** (R² ≈ 0.60): after the UU provenance re-curation the RE-free
> pairs shrink to 125 genuine simulation–experiment pairs whose correction ΔTc = Tc_exp − Tc_sim
> carries a real, significant bias (median −50 K; simulation overestimates Tc). RE pairs sit near
> the identity (ΔTc median 0, R² ≈ 0.89).
>
> **The bootstrap augmentation does not improve held-out accuracy.** A naive cross-validation over
> the pre-made mock-filled matrix inflates the augmented scores (synthetic rows leak into the test
> folds, and every mock value is bootstrapped from all real pairs, held-out ones included). The
> augmented models' CV is therefore computed **leakage-free inside the pipeline**
> (`base_trainer.leakage_free_cv`, used automatically by `training_augmented[_emb].py`): it folds
> over the real pairs, regenerates the mock data inside each fold from the training pairs only, and
> scores on held-out real pairs. Under that honest protocol augmentation leaves R² flat or slightly
> lower on every split (e.g. RE-free **0.599 → ~0.56**), so the deployed models are the
> non-augmented ("Pairs") models above. The embedding alone (without augmentation) does not win on
> All and RE; on RE-Free the Random Forest with a PCA-16 embedding reaches 0.610 vs 0.599, but on
> the smaller set of embeddable pairs (see the caveat below), so this is within noise. MLP and
> SR/PySR were trained in the same run but rank below the best of Linear / Random Forest /
> LightGBM on every split (and SR is not ONNX-exportable).
>
> **Exception — augmentation together with the embedding.** Under the same leakage-free protocol,
> augmented data *with* the compound embedding does improve all three splits: RE-Free
> **0.599 → 0.677** (Tc_exp-augmented, MLP, raw 200-D; 0.658 with combined augmentation, LightGBM,
> PCA-32), All **0.847 → 0.857** (Tc_exp-augmented, MLP, PCA-32) and RE **0.894 → 0.904**
> (Tc_exp-augmented, MLP, PCA-32). The best results come from the MLP, whose scores vary by about
> ±0.01 between runs (November run: RE-Free 0.671 with PCA-64, RE 0.892), so the RE gain is within
> run-to-run noise; the deterministic LightGBM result (RE-Free 0.658) is identical in both runs.
> A check confirmed the RE-Free gain is genuine (no composition overlap between the real pairs and
> the mock pools; a target-shuffle control collapses R² to strongly negative values; the gain holds
> in 5 of 5 folds). It is plausibly the embedding letting the model exploit the Tc of the ~5–6 k
> real experiment-only compositions. **Caveat on the comparison:** every embedding run (paired and
> augmented) is cross-validated only on the real pairs whose stoichiometry could be embedded —
> All 678 of 787, RE 587 of 662, RE-Free **91 of 125** — so the no-embedding baselines above
> (0.599, 0.847, 0.894) were scored on a larger set of pairs and the arrows are not strictly
> like-for-like. The like-for-like comparison on the same 91 RE-Free pairs is paired + embedding
> **0.610** (Random Forest, PCA-16) → augmented + embedding **0.677**; a no-embedding score on
> exactly these 91 pairs was not computed.
> These models are nevertheless **not deployed**: the gain is modest, the embedding
> needs a parseable stoichiometry (RE-Free pairs 125 → 91, so compounds with doping notation such
> as `(Ba,F)2Mn2Se2O` cannot be served — often exactly the hard cases), and it would make the
> RE-Free model differ in inputs from the All/RE models and the Ms sister model. See
> `results/augmented_emb_comparison/augmented_emb_all_variants_best.csv`.

## Pairs Dataset

| Model Family | Model  | Dataset       |    R² |   RMSE |    MAE |
| ------------ | ------ | ------------- | ----: | -----: | -----: |
| RandomForest | RF     | All-Pairs     | 0.847 |  91.70 |  35.30 |
| MLP          | FCNN   | All-Pairs     | 0.844 |  92.48 |  36.28 |
| LightGBM     | LGBM   | All-Pairs     | 0.844 |  92.67 |  39.29 |
| Linear       | RIDGE  | All-Pairs     | 0.841 |  93.50 |  42.67 |
| SymbolicRegression | PySR | All-Pairs | 0.835 |  95.21 |  43.40 |
| Linear       | RIDGE  | RE-Pairs      | 0.894 |  51.14 |  19.63 |
| RandomForest | RF     | RE-Pairs      | 0.892 |  51.63 |  17.73 |
| LightGBM     | LGBM   | RE-Pairs      | 0.892 |  51.52 |  18.38 |
| MLP          | FCNN   | RE-Pairs      | 0.890 |  52.97 |  19.04 |
| SymbolicRegression | PySR | RE-Pairs  | 0.889 |  53.15 |  19.14 |
| LightGBM     | LGBM   | RE-Free-Pairs | 0.599 | 182.78 | 118.51 |
| RandomForest | RF     | RE-Free-Pairs | 0.585 | 185.91 | 127.03 |
| MLP          | FCNN   | RE-Free-Pairs | 0.570 | 188.90 | 123.76 |
| Linear       | LINEAR | RE-Free-Pairs | 0.569 | 188.61 | 126.04 |
| SymbolicRegression | PySR | RE-Free-Pairs | 0.562 | 189.94 | 125.26 |


## Pairs Dataset — with Embedding

Adding the Matscholar-200 compound embedding (raw 200-D, or PCA-compressed to 8/16/32/64) does
**not** clearly improve the paired models: on All and RE the best embedding variant is below the
no-embedding model; on RE-Free it is 0.011 higher, but on fewer pairs (see the notes). The
deployed models therefore use no embedding.

| Dataset       | Best with embedding | R² (emb) | R² (no emb) |
| ------------- | ------------------- | -------: | ----------: |
| All-Pairs     | LightGBM, raw 200-D |    0.844 |   **0.847** |
| RE-Pairs      | MLP, PCA-8          |    0.878 |   **0.894** |
| RE-Free-Pairs | Random Forest, PCA-16 | **0.610** |     0.599 |

Notes on this table:
- **Different pair counts.** The embedding models are trained and cross-validated only on the
  pairs whose stoichiometry can be embedded: All-Pairs 678 (vs 787 without embedding), RE-Pairs
  587 (vs 662), RE-Free-Pairs 91 (vs 125). The "R² (emb)" and "R² (no emb)" columns therefore
  refer to different sets of pairs.
- **RE-Pairs:** Ridge with PCA-8 is practically tied with the MLP (0.878).
- **Random Forest for RE-Free-Pairs with embedding.** In the November run (job 31932461) the
  Random Forest failed for all five embedding variants of RE-Free-Pairs (`min_resources_=100 is
  greater than max_resources_=72`: the successive-halving search needs at least 100 samples, but
  the 91 pairs leave only 72 for training), so the best was LightGBM, PCA-8, 0.590. With the
  small-sample fallback (`RandomizedSearchCV`, §5.1) all five RF variants now run (job 34068382):
  PCA-16 0.610, PCA-8 0.608, PCA-64 0.582, PCA-32 0.579, raw 200-D 0.535. Symbolic regression is
  not run with embeddings.

The full per-model / per-embedding comparison CSVs are written to
`results/original_emb_comparison/` and `results/augmented[_emb]_comparison/`. The augmented
variants are **not** tabulated as headline results here because they are not deployed: without
the embedding, augmentation does not improve the leakage-free scores; with the embedding it does
improve RE-Free and All (RE only within MLP run-to-run noise), but those models are not deployed for the reasons given in the note under
*Model Performance Comparison*.
