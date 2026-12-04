# compound-to-experimental-ms

Predict the **experimental saturation magnetisation Ms** (in A/m) of a magnetic compound
directly from its chemical formula, via a matscholar200 compound embedding.

This is a sibling of `compound-to-experimental-tc` (same pipeline and code structure) but
targets Ms instead of Tc, and is fed by the raw Ms sources used by `my_ms`. The companion
project `compound-to-simulated-ms` is identical but targets the *simulated* (DFT) Ms.

> **Trained in log-space.** Ms spans ~6 orders of magnitude, so models are trained on
> `log1p(Ms)`; `predict_ms.py` applies `expm1` so predictions come back in physical A/m.

> **What the target is (important).** The model is trained on **genuinely measured**
> saturation magnetisation, pooled from literature compilations, the Bhandari tables and the
> NEMAD magnetic-materials database (`Experimental == True` rows only). **Materials Project is
> deliberately excluded**: its `total_magnetization` is a DFT value — the *collinear /
> uncompensated* sublattice moment, not a measurement — which over-estimates ferrimagnets
> several-fold. Because the labels are now real *net* Ms, the model reproduces the physical
> saturation magnetisation, **including for ferrimagnets**: on the held-out reference set it now
> predicts Fe₃O₄ ≈ 0.39 (real ≈ 0.48), YIG ≈ 0.21 (real ≈ 0.14) and MnFe₂O₄ ≈ 0.29 (real ≈ 0.40)
> MA/m — versus the old MP-DFT model's +252 %…+554 % over-predictions. The residual bias is now a
> mild *under*-prediction of the strongest ferromagnets (e.g. pure Fe), a consequence of the
> smaller, noisier genuinely-measured dataset (4,557 compounds vs the old 9,939 MP-DFT ones).
> (Deduplication uses the pymatgen *reduced formula*, so spellings like CoFe₂O₄ / Fe₂CoO₄ are
> pooled.) See `first_model_analysis.txt` and `further_improvements.txt`.

## Pipeline overview

```
data/raw/<sources>                         (literature + Bhandari I/XIII + NEMAD; no Materials Project)
  └─ src/preprocess_ms_data.py   ──► preprocessed_data/Experimental_Ms{,_all,_RE,_RE-Free}.csv
       └─ src/create_embeddings.py        ──► outputs/*_w_embeddings.pkl        (200-D)
            └─ src/compress_embeddings_pca.py ──► outputs/*_w_embeddings_PCA.pkl (+PCA 8/16/32/64)
                 └─ src/train_ms.py (+ _all/_re/_re_free) ──► results/onnx_models/*.onnx,
                                                              results/exp_ms_best_by_dataset.csv
                      └─ src/predict_ms.py   ──► Ms (A/m) for any formula
```

```mermaid
flowchart LR
    A["Raw data<br/>(7 source files)"]
    B["Preprocess<br/><code>preprocess_ms_data.py</code><br/>↓<br/>Experimental_Ms*.csv"]
    C["Embeddings<br/><code>create_embeddings.py</code><br/>↓<br/>200-D *.pkl"]
    D["PCA Compression<br/><code>compress_embeddings_pca.py</code><br/>↓<br/>8/16/32/64-D *.pkl"]
    E["Train Models<br/><code>train_ms*.py</code><br/>↓<br/>ONNX models + metrics"]
    F["Predict<br/><code>predict_ms.py</code><br/>↓<br/>Ms (A/m)"]

    A --> B --> C --> D --> E --> F
```

## 0. Installation

Python ≥ 3.12. Create a venv and install `requirements.txt`:
```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```
(On the cluster the SLURM scripts load `python-waterboa/2025.06` + `cuda/13.0` and `source` the
shared `BSW` venv — adjust the `source` line if your environment differs. `clean.sh` wipes all
generated outputs to force a fresh run.)

## 1. Pre-process the raw data

`src/preprocess_ms_data.py` reads the raw **experimental** Ms sources from `data/raw/`, converts
each to A/m, pools all values per composition into a **single median** (no mean, no
median-of-medians), flags rare-earth membership (pymatgen), drops unparsable formulae,
**drops low-Ms compounds** (`--ms-threshold`, default 50000 A/m, as in `my_ms`), and by
default **drops known ferrimagnets** (see below).

```bash
python src/preprocess_ms_data.py                    # default: drop known ferrimagnets, --ms-threshold 50000
python src/preprocess_ms_data.py --include-ferrimagnets   # keep known ferrimagnets
python src/preprocess_ms_data.py --ms-threshold 0   # keep all Ms magnitudes
```

**Held-out validation compounds (since 2026-12-02).** By default every ferro-/ferrimagnetic
compound (`is_ferro_or_ferri = yes`) of `data/validation_reference.csv` and
`data/validation_ferrimagnetic_compounds_reference.csv` is
removed from the training data (reduced-formula match), so that the external validation is
genuinely out-of-sample; the removed rows are listed in
`preprocessed_data/excluded_validation_compounds.csv`. The non-magnetic controls stay.
With the regenerated NEMAD data (2026-12-02, `extract_ms.py … --z-anchor`; a first regeneration without `--z-anchor` was wrong and has been discarded) this removes **14** compounds (Co, CrO2, Fe, FeCo, Gd, LiFe5O8, Cu2MnAl, MnAs, MnBi, Co2MnSi, Nd2Fe14B, Ni, Sm2Co17, SmCo5): 4,571 -> **4,557** compositions (RE 3,056 / RE-free 1,501). `--keep-validation` restores the previous behaviour (byte-identical files); it is used to
build the copies in `experimental-simulation-relations/experimental-simulation-ms/preprocessed_data/`,
whose pair data keep all compounds. `src/validate_reference_data.py` writes an `in_training`
column (all ferro-/ferrimagnetic rows should be `no`) and reports the errors separately for
compounds in and not in the training data.

The validation is run by `run_1node-predict.sh` (since 2026-12-02): `table_validate_reference.csv` and `table_validate_ferri_reference.csv`.

**`--include-ferrimagnets`** (default: off → ferrimagnets dropped). This default is inherited
from the earlier Materials-Project-based version of this project and from the sibling project
`compound-to-simulated-ms`, where the Ms of a ferrimagnet is the *collinear / uncompensated*
DFT moment rather than the net magnetisation. With the genuinely measured data used now (see
the "What the target is" note above) that reason no longer applies — the measured values of
ferrimagnets are their real net Ms — and the default is kept only so that both Ms projects
treat the same compounds alike. By default the script therefore still removes the
compounds it can confidently identify as ferrimagnetic — magnetite (Fe₃O₄), classic spinel
ferrites (MFe₂O₄), iron garnets (R₃Fe₅O₁₂) and hexaferrites (MFe₁₂O₁₉) — a **curated,
high-confidence subset** (**5** compounds in the current data: BaFe₁₂O₁₉, SrFe₁₂O₁₉, CoFe₂O₄,
Sr₀.₇La₀.₃Fe₁₂O₁₉ and Sr₀.₇Pr₀.₃Fe₁₂O₁₉; the rule is to be extended). The script prints a warning
either way:
- default → `CAREFUL: the dataset MAY STILL CONTAIN UNKNOWN ferrimagnets` (composition cannot
  identify ferrimagnetism in general);
- with the flag → `CAREFUL: N KNOWN ferrimagnets ARE INCLUDED`.

Raw sources (in `data/raw/`) and their conversion to A/m:

| source | sep | composition col | value col | → A/m |
|---|---|---|---|---|
| `literature_values.csv` | `;` | `Compound` | `mu0Ms (T)` | `/ µ0` |
| `Bhandari_I_exp.csv` | `\|` | `Material` | `Ms_exp (MA/m)` | `× 1e6` |
| `Bhandari_XIII_exp.csv` | `\|` | `Material` | `Ms (MA/m)` | `× 1e6` |
| `Nemad_extracted_Ms.csv` | `,` (`#`-headers) | `composition` | `Ms` | already A/m |

**Materials Project is intentionally NOT a source** — its `total_magnetization` is a DFT value
(the collinear/uncompensated moment), not a measurement, so the `load_mp_exp` loader is kept in
the code for reference but deliberately left out of `EXP_LOADERS`.

Outputs (`preprocessed_data/`): `Experimental_Ms.csv` (composition, Ms, contains_re),
`Experimental_Ms_all.csv`, `Experimental_Ms_RE.csv`, `Experimental_Ms_RE-Free.csv`.

## 2–3. Embeddings + PCA

```bash
python src/create_embeddings.py        # → outputs/*_w_embeddings.pkl (200-D matscholar200)
python src/compress_embeddings_pca.py  # → adds comp_emb_pca_8/16/32/64
```

## 4. Train

**NEEDS** (from steps 1–3): the preprocessed CSVs (`preprocessed_data/*.csv`) and the PCA
embeddings (`outputs/*_w_embeddings_PCA.pkl`). Run steps 1–3 first.

```bash
python src/train_ms.py            # all three datasets (RE-Free, RE, All)
# or one at a time (SLURM-friendly):
python src/train_ms_all.py
python src/train_ms_re.py
python src/train_ms_re_free.py
```

Which model families run is set in **`training_config.yaml`** (currently **all four** — Linear,
Random Forest, LightGBM, MLP — with `re_features: true`). Training is in `log1p(Ms)` space; metrics/plots are reported in log1p
units. Outputs: `results/onnx_models/<Dataset>_<emb>_<model>[_refeats]_e<N>.onnx`,
per-dataset `*_results[_agg].csv`, and `results/exp_ms_best_by_dataset.csv`.

### Configuration (`training_config.yaml`)
- `re_features: true` — append 7 rare-earth physics features → 207-D input; the ONNX file gets a
  `_refeats` suffix. **All embedding variants (raw_200D + PCA 8/16/32/64) are ONNX-exportable**: a
  `_pca_passthrough` helper folds the embedding-only PCA and the feature pass-through into one
  equivalent PCA over the full 207-D input, so PCA + scaler are baked into the graph and the ONNX
  consumes the raw `[embedding | RE features]` vector. `predict_ms` computes & appends the RE
  features automatically.
- `models:` — per-family `enabled` / `ensemble`. All four families are enabled; **RF and LightGBM
  dominate** (they take every per-dataset best), Linear is well behind, and the **MLP is numerically
  unstable** on this small dataset (a few ensemble members produce extreme A/m outliers via
  `expm1`). The deployed best models are therefore all RF or LGBM.

## 5. Predict

`src/predict_ms.py` predicts Ms (A/m) for any formula using the exported ONNX models — it
does all preprocessing internally (embedding, PCA/scaler baked into the graph, RE features,
and `expm1` back to A/m).

**NEEDS**: the ONNX models from step 4 (`results/onnx_models/*.onnx`) — run training first;
`python src/predict_ms.py --list` shows what's available.

```bash
python src/predict_ms.py --compound Nd2Fe14B --best      # best model for the compound type
python src/predict_ms.py --compound Fe --all             # all applicable models, mean ± std
python src/predict_ms.py --compounds-file new_materials.txt --best
python src/predict_ms.py --list
python src/predict_ms.py --compound Fe --best --no-disclaimer   # suppress the disclaimer
```

> **Are these compounds actually new?** `python -m src.check_new_materials` cross-checks every
> formula in `new_materials.txt` against the raw sources, the training set, and the validation
> references (matched by reduced formula) and writes `new_materials_known.txt`. Re-run it after any
> data change — whether the shipped formulas are in-sample or genuinely new depends on the current
> training set.

**Reliability disclaimer.** By default `predict_ms.py` prints a disclaimer to **stderr** before
predicting (except for `--list`); it goes to stderr so it never pollutes the machine-readable table
on stdout. Pass **`--no-disclaimer`** to suppress it (e.g. for scripted/batch use). Note: the
disclaimer text baked into `predict_ms.py` still describes the old MP-DFT behaviour (ferrimagnet
over-prediction) and is **outdated** for this genuinely-measured model — it should be revised.
Predictions remain a model estimate and antiferromagnet/compensated cases should still be sanity-checked.

`--best`/`--all` auto-detect rare-earth content and pick the right dataset's model(s). The
RE and RE-Free models do not extrapolate across the RE boundary, so `predict_ms` **refuses**
a mismatched `--model` (use an `All_*` model, which is valid for both).

## 6. Results

All models trained with the default options (known ferrimagnets dropped, `--ms-threshold 50000`,
validation compounds held out). Current run (2026-12-02): prep job 33210697, training jobs 33210786 (RE),
33210788 (RE-free), 33210789 (ALL), predict/validation job 33211950.
Training set after reduced-formula dedup, the threshold, ferrimagnet removal and the hold-out of the
14 validation compounds: **4,557 compounds** (RE 3,056 / RE-free 1,501; 3,054 / 1,499 / 4,553 after
dropping un-embeddable formulas), from the genuinely-measured sources only — **no Materials Project**.
Metrics are the ensemble mean ± std over ten random 80/20 splits in `log1p(Ms)` space; `MAE_Am` is
the mean absolute error back in A/m and `MedRelErr` the median relative error.

### Best model per dataset

| Dataset | Embedding | Model |  N |    R² | R² Std |   MAE | MAE Std |  RMSE | RMSE Std |    MAE_Am | MedRelErr |
| ------- | --------- | ----- | -: | ----: | -----: | ----: | ------: | ----: | -------: | --------: | --------: |
| All     | raw_200D  | LGBM  | 10 | 0.620 |  0.024 | 0.330 |   0.013 | 0.497 |    0.019 | 153967 |     0.190 |
| RE      | pca_8     | RF    | 10 | 0.614 |  0.030 | 0.335 |   0.017 | 0.502 |    0.030 | 163525 |     0.204 |
| RE-Free | raw_200D  | LGBM  | 10 | 0.609 |  0.037 | 0.350 |   0.017 | 0.506 |    0.028 | 143649 |     0.221 |

> **Compared with the run before the validation hold-out** (2026-11-06; 4,464 compounds, old NEMAD
> file) the scores are within about one standard deviation for RE (0.621→0.614) and slightly higher
> for All (0.603→0.620) and RE-free (0.552→0.609); the best model per dataset changed (RE: LGBM
> PCA-16 → RF PCA-8; All: RF PCA-16 → LGBM raw-200D; RE-free: RF raw-200D → LGBM raw-200D), but
> the top models of every dataset lie within one standard deviation of each other.
>
> **Compared with the earlier (MP-dominated) run** the headline R² is lower (RE 0.89→0.61,
> All 0.81→0.62, RE-free 0.74→0.61): the old numbers were obtained on self-consistent DFT values,
> whereas this model learns genuinely measured — noisier and scarcer — Ms. In exchange it fixes the
> ferrimagnet over-prediction (see the target note at the top: Fe₃O₄ +252%→−17%, YIG +554%→+48%).
> **RF and LGBM take every per-dataset best**; Linear is far behind and the MLP is numerically
> unstable on this small dataset, so the detailed tables below report the robust `MedRelErr` rather
> than `MAE_Am`.

### Results All-Materials

Metrics in `log1p(Ms)` space (the training space); MedRelErr is the median relative error in A/m.

| Dataset | Embedding | Model | N | R² (mean ± std) | MAE (mean ± std) | RMSE (mean ± std) | MedRelErr |
|---|---|---|---:|---|---|---|---|
| All | raw_200D | LGBM | 10 | 0.620 ± 0.024 | 0.330 ± 0.013 | 0.497 ± 0.019 | 0.190 |
| All | pca_16 | RF | 10 | 0.618 ± 0.020 | 0.337 ± 0.011 | 0.499 ± 0.016 | 0.207 |
| All | pca_8 | RF | 10 | 0.616 ± 0.017 | 0.341 ± 0.010 | 0.500 ± 0.014 | 0.214 |
| All | raw_200D | RF | 10 | 0.614 ± 0.021 | 0.335 ± 0.012 | 0.501 ± 0.018 | 0.200 |
| All | pca_16 | LGBM | 10 | 0.611 ± 0.017 | 0.345 ± 0.011 | 0.503 ± 0.014 | 0.216 |
| All | pca_32 | RF | 10 | 0.611 ± 0.022 | 0.340 ± 0.012 | 0.503 ± 0.017 | 0.208 |
| All | pca_64 | LGBM | 10 | 0.607 ± 0.024 | 0.338 ± 0.013 | 0.506 ± 0.018 | 0.198 |
| All | pca_32 | LGBM | 10 | 0.606 ± 0.020 | 0.350 ± 0.011 | 0.507 ± 0.016 | 0.222 |
| All | pca_8 | LGBM | 10 | 0.602 ± 0.024 | 0.347 ± 0.013 | 0.510 ± 0.016 | 0.216 |
| All | pca_64 | RF | 10 | 0.590 ± 0.024 | 0.350 ± 0.013 | 0.517 ± 0.019 | 0.210 |
| All | pca_32 | MLP | 10 | 0.362 ± 0.038 | 0.491 ± 0.023 | 0.645 ± 0.024 | 0.349 |
| All | pca_16 | MLP | 10 | 0.354 ± 0.044 | 0.498 ± 0.018 | 0.649 ± 0.019 | 0.355 |
| All | pca_8 | MLP | 10 | 0.340 ± 0.049 | 0.501 ± 0.026 | 0.656 ± 0.025 | 0.357 |
| All | raw_200D | Linear | 10 | 0.238 ± 0.024 | 0.552 ± 0.013 | 0.705 ± 0.016 | 0.407 |
| All | pca_64 | Linear | 10 | 0.233 ± 0.021 | 0.556 ± 0.011 | 0.707 ± 0.015 | 0.416 |
| All | pca_32 | Linear | 10 | 0.216 ± 0.025 | 0.563 ± 0.012 | 0.715 ± 0.016 | 0.417 |
| All | pca_8 | Linear | 10 | 0.202 ± 0.023 | 0.572 ± 0.011 | 0.721 ± 0.015 | 0.424 |
| All | pca_16 | Linear | 10 | 0.201 ± 0.027 | 0.571 ± 0.012 | 0.722 ± 0.017 | 0.422 |
| All | raw_200D | MLP | 10 | 0.181 ± 0.053 | 0.543 ± 0.013 | 0.730 ± 0.026 | 0.381 |
| All | pca_64 | MLP | 10 | 0.074 ± 0.482 | 0.510 ± 0.039 | 0.758 ± 0.178 | 0.356 |

### Results RE-Materials

Metrics in `log1p(Ms)` space (the training space); MedRelErr is the median relative error in A/m.

| Dataset | Embedding | Model | N | R² (mean ± std) | MAE (mean ± std) | RMSE (mean ± std) | MedRelErr |
|---|---|---|---:|---|---|---|---|
| RE | pca_8 | RF | 10 | 0.614 ± 0.030 | 0.335 ± 0.017 | 0.502 ± 0.030 | 0.204 |
| RE | pca_16 | RF | 10 | 0.612 ± 0.026 | 0.334 ± 0.015 | 0.503 ± 0.029 | 0.201 |
| RE | raw_200D | LGBM | 10 | 0.608 ± 0.025 | 0.324 ± 0.015 | 0.506 ± 0.027 | 0.179 |
| RE | pca_16 | LGBM | 10 | 0.606 ± 0.026 | 0.336 ± 0.015 | 0.507 ± 0.029 | 0.196 |
| RE | pca_32 | LGBM | 10 | 0.605 ± 0.028 | 0.333 ± 0.013 | 0.508 ± 0.030 | 0.192 |
| RE | pca_32 | RF | 10 | 0.601 ± 0.023 | 0.338 ± 0.013 | 0.510 ± 0.026 | 0.200 |
| RE | pca_64 | LGBM | 10 | 0.599 ± 0.027 | 0.332 ± 0.014 | 0.512 ± 0.028 | 0.186 |
| RE | raw_200D | RF | 10 | 0.597 ± 0.023 | 0.335 ± 0.014 | 0.513 ± 0.024 | 0.191 |
| RE | pca_8 | LGBM | 10 | 0.597 ± 0.027 | 0.344 ± 0.016 | 0.513 ± 0.029 | 0.213 |
| RE | pca_64 | RF | 10 | 0.593 ± 0.024 | 0.341 ± 0.014 | 0.516 ± 0.025 | 0.197 |
| RE | pca_8 | MLP | 10 | 0.303 ± 0.058 | 0.507 ± 0.028 | 0.674 ± 0.033 | 0.343 |
| RE | pca_16 | MLP | 10 | 0.286 ± 0.117 | 0.509 ± 0.047 | 0.681 ± 0.057 | 0.350 |
| RE | raw_200D | Linear | 10 | 0.187 ± 0.053 | 0.558 ± 0.016 | 0.728 ± 0.028 | 0.407 |
| RE | pca_64 | Linear | 10 | 0.183 ± 0.040 | 0.559 ± 0.015 | 0.730 ± 0.026 | 0.407 |
| RE | pca_16 | Linear | 10 | 0.183 ± 0.036 | 0.566 ± 0.013 | 0.730 ± 0.021 | 0.413 |
| RE | pca_8 | Linear | 10 | 0.180 ± 0.037 | 0.568 ± 0.014 | 0.731 ± 0.021 | 0.419 |
| RE | pca_32 | Linear | 10 | 0.177 ± 0.036 | 0.565 ± 0.015 | 0.733 ± 0.023 | 0.411 |
| RE | pca_32 | MLP | 10 | 0.151 ± 0.176 | 0.545 ± 0.051 | 0.741 ± 0.075 | 0.363 |
| RE | raw_200D | MLP | 10 | 0.109 ± 0.086 | 0.571 ± 0.022 | 0.761 ± 0.036 | 0.396 |
| RE | pca_64 | MLP | 10 | -0.767 ± 0.987 | 0.605 ± 0.060 | 1.039 ± 0.268 | 0.385 |

### Results RE-Free Materials

Metrics in `log1p(Ms)` space (the training space); MedRelErr is the median relative error in A/m.

| Dataset | Embedding | Model | N | R² (mean ± std) | MAE (mean ± std) | RMSE (mean ± std) | MedRelErr |
|---|---|---|---:|---|---|---|---|
| RE-Free | raw_200D | LGBM | 10 | 0.609 ± 0.037 | 0.350 ± 0.017 | 0.506 ± 0.028 | 0.221 |
| RE-Free | raw_200D | RF | 10 | 0.601 ± 0.036 | 0.359 ± 0.015 | 0.511 ± 0.028 | 0.232 |
| RE-Free | pca_16 | RF | 10 | 0.596 ± 0.043 | 0.352 ± 0.020 | 0.515 ± 0.034 | 0.223 |
| RE-Free | pca_32 | RF | 10 | 0.584 ± 0.038 | 0.363 ± 0.014 | 0.522 ± 0.029 | 0.235 |
| RE-Free | pca_8 | RF | 10 | 0.578 ± 0.037 | 0.375 ± 0.016 | 0.526 ± 0.027 | 0.251 |
| RE-Free | pca_64 | RF | 10 | 0.577 ± 0.044 | 0.367 ± 0.017 | 0.527 ± 0.033 | 0.239 |
| RE-Free | pca_32 | LGBM | 10 | 0.571 ± 0.050 | 0.353 ± 0.022 | 0.530 ± 0.038 | 0.210 |
| RE-Free | pca_64 | LGBM | 10 | 0.564 ± 0.046 | 0.364 ± 0.020 | 0.534 ± 0.034 | 0.227 |
| RE-Free | pca_16 | LGBM | 10 | 0.562 ± 0.052 | 0.373 ± 0.022 | 0.536 ± 0.037 | 0.241 |
| RE-Free | pca_8 | LGBM | 10 | 0.556 ± 0.048 | 0.382 ± 0.020 | 0.539 ± 0.033 | 0.255 |
| RE-Free | pca_64 | Linear | 10 | 0.360 ± 0.042 | 0.506 ± 0.017 | 0.648 ± 0.022 | 0.370 |
| RE-Free | raw_200D | Linear | 10 | 0.349 ± 0.037 | 0.508 ± 0.017 | 0.653 ± 0.021 | 0.367 |
| RE-Free | pca_32 | Linear | 10 | 0.336 ± 0.032 | 0.516 ± 0.017 | 0.660 ± 0.021 | 0.377 |
| RE-Free | pca_16 | Linear | 10 | 0.313 ± 0.032 | 0.525 ± 0.016 | 0.671 ± 0.021 | 0.385 |
| RE-Free | pca_8 | Linear | 10 | 0.301 ± 0.035 | 0.531 ± 0.015 | 0.677 ± 0.019 | 0.392 |
| RE-Free | pca_8 | MLP | 10 | 0.100 ± 0.158 | 0.594 ± 0.036 | 0.765 ± 0.050 | 0.422 |
| RE-Free | pca_16 | MLP | 10 | -0.204 ± 0.299 | 0.627 ± 0.032 | 0.881 ± 0.100 | 0.430 |
| RE-Free | raw_200D | MLP | 10 | -0.437 ± 0.265 | 0.669 ± 0.056 | 0.967 ± 0.072 | 0.434 |
| RE-Free | pca_32 | MLP | 10 | -1.168 ± 0.982 | 0.752 ± 0.070 | 1.163 ± 0.243 | 0.472 |
| RE-Free | pca_64 | MLP | 10 | -30.129 ± 38.509 | 2.192 ± 2.214 | 3.881 ± 2.427 | 0.691 |

### Validation results (job 33211950)

`table_validate_reference.csv` (28 ferro-/ferrimagnetic references) and
`table_validate_ferri_reference.csv` (13 ferrimagnets). **None** of the references is in the training
data (`in_training = no` for all), so this is a genuine out-of-sample check. Median |rel. error|
**27.5 %** over the 28 references (ferrimagnet table: 17.4 %); before the hold-out the same
models had seen 14 of the 28 compounds and reached 26 %. Rare-earth magnets are reproduced well
(Nd₂Fe₁₄B −4 %, Sm₂Co₁₇ −12 %, SmCo₅ −34 %, Gd −21 %); the strongest 3d ferromagnets are
under-predicted by 40–55 % (Fe −45 %, Co −54 %, FeCo −40 %, Ni₈₀Fe₂₀ −52 %, Co₂MnSi −48 %), Ni is
reproduced (−4 %). Most ferrimagnetic oxides are within ±30 % (Fe₃O₄ −17 %, NiFe₂O₄ +2 %,
SrFe₁₂O₁₉ −5 %, LiFe₅O₈ −7 %, Fe₂O₃ +8 %); the weak spinels CuFe₂O₄ / MgFe₂O₄ are over-predicted
by +140 % / +148 %, YIG by +48 % and the near-compensated Gd₃Fe₅O₁₂ (0.013 MA/m, below the
50,000 A/m training floor) by +2,523 %.
