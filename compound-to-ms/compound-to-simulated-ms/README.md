# compound-to-simulated-ms

Predict the **simulated (DFT) saturation magnetisation Ms** (in A/m) of a magnetic compound
directly from its chemical formula, via a matscholar200 compound embedding.

This is a sibling of `compound-to-simulated-tc` (same pipeline and code structure) but
targets Ms instead of Tc, and is fed by the raw Ms sources used by `my_ms`. The companion
project `compound-to-experimental-ms` is identical but targets the *experimental* Ms.

> **Trained in log-space.** Ms spans ~6 orders of magnitude, so models are trained on
> `log1p(Ms)`; `predict_ms.py` applies `expm1` so predictions come back in physical A/m.

> **What the target actually is (important).** The source databases report the *collinear /
> fully-aligned* (DFT) magnetic moment per cell. For **ferromagnets** this equals the
> physical saturation magnetisation, so metals/intermetallics predict well (~±10–20%). For
> **ferrimagnets** (spinel ferrites, garnets like YIG, magnetite Fe₃O₄) it is the
> *uncompensated* moment — the antiparallel sublattices are **not** cancelled — so the
> training Ms, and hence the model, is several-fold **larger** than the true net Ms
> (e.g. Fe₃O₄ training ≈ 1.7×10⁶ vs physical ≈ 4.8×10⁵ A/m). Read predictions for
> ferrimagnetic oxides as the collinear moment, not the net saturation magnetisation.
> (Deduplication uses the pymatgen *reduced formula*, so spellings like CoFe₂O₄ / Fe₂CoO₄
> are pooled.) See `first_model_analysis.txt` and `further_improvements.txt`.
>
> **You can verify this yourself.** `data/validation_ferrimagnetic_compounds_reference.csv` lists 13 known
> ferrimagnets with their *measured net* Ms. Run
> `python src/validate_reference_data.py --ref data/validation_ferrimagnetic_compounds_reference.csv`
> and the deployed LightGBM model (`raw_200D`) over-predicts every one — median |rel.err| ≈ +358 %,
> e.g. Fe₃O₄ +233 %, YIG (Y₃Fe₅O₁₂) +517 %, up to +7948 % for Gd₃Fe₅O₁₂ (near its compensation
> point) — confirming that the learned quantity is the collinear moment, not the net Ms. On the
> 28-compound `validation_reference.csv` (15 ferromagnets + the same 13 ferrimagnets, plus Cu/Al as
> non-magnetic checks; predictions in `table_validate_reference.csv`, written by `run_1node-predict.sh`) the
> ferromagnets are predicted well — median |rel.err| ≈ 16 % (Fe −4 %, Nd₂Fe₁₄B −13 %) — while the
> overall median |rel.err| is 31 %, driven by the ferrimagnets. Since 2026-12-02 none of these
> compounds is in the training data (see "Held-out validation compounds" below).

## Pipeline overview

```
data/<raw sources>                         (per-project copies of the raw Ms source files)
  └─ src/preprocess_ms_data.py   ──► preprocessed_data/Simulated_Ms{,_all,_RE,_RE-Free}.csv
       └─ src/create_embeddings.py        ──► outputs/*_w_embeddings.pkl        (200-D)
            └─ src/compress_embeddings_pca.py ──► outputs/*_w_embeddings_PCA.pkl (+PCA 8/16/32/64)
                 └─ src/train_ms.py (+ _all/_re/_re_free) ──► results/onnx_models/*.onnx,
                                                              results/sim_ms_best_by_dataset.csv
                      └─ src/predict_ms.py   ──► Ms (A/m) for any formula
```
```mermaid
flowchart TB

%% ===== Top row =====
subgraph top[" "]
direction LR
    A["data/<raw Ms sources>"]
    B["preprocess_ms_data.py"]
    C["preprocessed_data/<br/>Simulated_Ms*.csv"]
    D["create_embeddings.py"]
    E["outputs/<br/>*_w_embeddings.pkl"]

    A --> B --> C --> D --> E
end

%% Vertical connection
E --> F

%% ===== Bottom row =====
subgraph bottom[" "]
direction LR
    F["compress_embeddings_pca.py"]
    G["outputs/<br/>*_w_embeddings_PCA.pkl"]
    H["train_ms*.py"]
    I["results/<br/>ONNX models<br/>sim_ms_best_by_dataset.csv"]
    J["predict_ms.py"]
    K["Predicted Ms (A/m)"]

    F --> G --> H --> I --> J --> K
end

style top fill:none,stroke:none
style bottom fill:none,stroke:none
```

## 0. Installation

Python ≥ 3.12. Create a venv and install `requirements.txt`:
```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```
(The SLURM scripts `source .venv/bin/activate`; adjust if your environment differs.)

## 1. Pre-process the raw data

`src/preprocess_ms_data.py` reads the raw **simulated** Ms sources from `data/`, converts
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
`data/validation_ferrimagnetic_compounds_reference.csv` and every compound of `new_materials.txt` is
removed from the training data (reduced-formula match), so that the external validation is
genuinely out-of-sample; the removed rows are listed in
`preprocessed_data/excluded_validation_compounds.csv`. The non-magnetic controls stay.
With the current data this removes **13** compounds (CrO2, Fe, Fe2B, Fe2O3, FeCo, FeCoPt2, LiFe5O8, Cu2MnAl, MnAs, Co2MnSi, Nd2Fe14B, Sm2Co17, SmCo5): 56,748 -> **56,735** compositions. FeCoPt2 comes from `new_materials.txt`, which is also held out here so that the new-material predictions are genuinely new. `--keep-validation` restores the previous behaviour (byte-identical files); it is used to
build the copies in `experimental-simulation-relations/experimental-simulation-ms/preprocessed_data/`,
whose pair data keep all compounds. `src/validate_reference_data.py` writes an `in_training`
column (all ferro-/ferrimagnetic rows should be `no`) and reports the errors separately for
compounds in and not in the training data.

**`--include-ferrimagnets`** (default: off → ferrimagnets dropped). For ferrimagnets the
training Ms is the *collinear / uncompensated* moment, not the net saturation magnetisation
(see the "What the target actually is" note above), so by default the script removes the
compounds it can confidently identify as ferrimagnetic — magnetite (Fe₃O₄), classic spinel
ferrites (MFe₂O₄), iron garnets (R₃Fe₅O₁₂) and hexaferrites (MFe₁₂O₁₉) — a **curated,
high-confidence subset** (**27** compounds in the current data: 18 only in
`MP_energy_filtered.csv` — the iron-garnet and hexaferrite families — 7 only in
`oqmd_stable.csv` — the classic spinel ferrites — and 2 in both, Fe₃O₄ and SrFe₁₂O₁₉).
The script prints a warning either way:
- default → `CAREFUL: the dataset MAY STILL CONTAIN UNKNOWN ferrimagnets` (composition cannot
  identify ferrimagnetism in general);
- with the flag → `CAREFUL: N KNOWN ferrimagnets ARE INCLUDED`.

> The simulated set has a large near-zero / non-magnetic population (many entries with
> Ms = 0). The default 50000 A/m threshold removes it; lower/disable via `--ms-threshold`.

Raw sources (in `data/`) and their conversion to A/m:

| source | sep | composition col | value col | → A/m |
|---|---|---|---|---|
| `oqmd_stable.csv` | `,` | `composition` | `Ms` (Tesla) | `/ µ0` |
| `Bhandari_XII_sim.csv` | `;` | `material` | `Ms (A/m)` | (already A/m) |
| `MP_energy_filtered.csv` | `,` | `formula_pretty` | `total_magnetization_normalized_vol` (all FM rows) | `× µ_B/Å³` |

`MP_energy_filtered.csv` replaces the former `mp_fm_dedup_sim_data.csv`. It is produced by
the energy filter (`new_data_filter.py --mode all-fm`, kept outside this project): a compound is
in the file only if its lowest-formation-energy entry is ferromagnetic, and then **all** its FM
entries are listed, also those at a higher formation energy. The loader keeps all of these rows;
the per-composition median pooling then takes the median over them.

> **Changed 2026-11-10.** Until then the loader kept only the row(s) at the minimum formation
> energy. All results in this README come from the run with the new rule
> (2026-11-30, SLURM jobs 33149057 / 33149095 / 33149096). Compared with the earlier rule the
> dataset grows from 56,628 to 56,748 compositions, 4,964 compositions get a different Ms
> (1,069 by more than 10 %), and the test R² of the Random Forest and LightGBM models changes by
> less than 0.01. The earlier results are kept in `results-before-allFM/`.

Outputs (`preprocessed_data/`): `Simulated_Ms.csv` (composition, Ms, contains_re),
`Simulated_Ms_all.csv`, `Simulated_Ms_RE.csv`, `Simulated_Ms_RE-Free.csv`.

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

Which model families run is set in **`training_config.yaml`** (currently **Linear + RF + LightGBM**,
`re_features: true`). Training is in `log1p(Ms)` space; metrics/plots are reported in log1p
units. Outputs: `results/onnx_models/<Dataset>_<emb>_<model>[_refeats]_e<N>.onnx`,
per-dataset `*_results[_agg].csv`, and `results/sim_ms_best_by_dataset.csv`.

### Configuration (`training_config.yaml`)
- `re_features: true` — append 7 rare-earth physics features → 207-D input; ONNX gets a
  `_refeats` suffix. **All embeddings are exportable** (`raw_200D` and every PCA variant): for
  the PCA variants the embedding-only PCA and the RE-feature pass-through are folded into a
  single in-graph PCA (`_pca_passthrough`), so the deployed graph consumes the raw
  `[embedding | 7 feats]` vector and `predict_ms` feeds it unchanged.
- `models:` — per-family `enabled` / `ensemble`. **Linear, Random Forest and LightGBM are enabled**
  (10-member ensembles each). The **deployed** model is LightGBM (see Results).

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
> references (matched by reduced formula) and writes `new_materials_known.txt`. For the shipped
> list of 33 compounds, 32 are not present in any of our data (raw sources, training set or
> validation references), so their predictions are genuine out-of-sample predictions; only
> FeCoPt₂ is already in the training set (from `MP_energy_filtered.csv`).

**Reliability disclaimer.** By default `predict_ms.py` prints a disclaimer to **stderr**
before predicting (except for `--list`), warning that the learned target is the DFT
collinear moment — correct for ferromagnets but an over-estimate for ferri-/antiferromagnets
(ferrites, garnets, oxides), so predictions must be checked and used with care. It goes to
stderr, so it never pollutes the machine-readable table on stdout. Pass **`--no-disclaimer`**
to suppress it (e.g. for scripted/batch use).

`--best`/`--all` auto-detect rare-earth content and pick the right dataset's model(s). The
RE and RE-Free models do not extrapolate across the RE boundary, so `predict_ms` **refuses**
a mismatched `--model` (use an `All_*` model, which is valid for both).

## 6. Results

All models were trained with the default option, where known ferrimagnets are dropped and the
Ms threshold is 50000 A/m.

**Dataset sizes** (`MP_energy_filtered.csv` with all FM rows, see above, + `oqmd_stable.csv` +
`Bhandari_XII_sim.csv`, after per-composition median pooling, the 50000 A/m cut and dropping 27
known ferrimagnets) and the hold-out of the 13 validation / new-material compounds (see
"Held-out validation compounds" in section 1): **All 56,735**, **RE 19,971**, **RE-Free 36,764**
compositions (before the hold-out: 56,748 / 19,974 / 36,774); Ms range
5.0×10⁴ – 2.1×10⁶ A/m (median 2.5×10⁵). All three datasets (RE, RE-Free, All) were (re)trained
together on this data with the current config **{Linear, RF, LightGBM}**, 10-member ensembles,
`re_features: true` (SLURM jobs 33208951 RE incl. preprocessing, 33210528 RE-Free, 33210531 All;
predict/validation 33217057; 2026-12-02). Compared with the previous run (2026-11-30, jobs
33149057/33149095/33149096, validation compounds still in the data) the scores change by at most
one standard deviation (RE 0.758→0.761, RE-Free 0.758→0.754, All 0.748→0.745).

### Best model per dataset

Deployed model per dataset (from `results/sim_ms_best_by_dataset.csv`, which `predict_ms.py --best`
and `validate_reference_data.py` read; ensemble mean ± std over N = 10 splits):

| Dataset | Embedding | Model | N | R² (mean ± std) | MAE (mean ± std) | RMSE (mean ± std) | MAE_Am | MedRelErr |
|---|---|---|---|---|---|---|---|---|
| All | raw_200D | LGBM | 10 | 0.745 ± 0.006 | 0.298 ± 0.002 | 0.402 ± 0.003 | 76,834 | 0.216 |
| RE | raw_200D | LGBM | 10 | 0.761 ± 0.005 | 0.282 ± 0.003 | 0.390 ± 0.004 | 69,732 | 0.197 |
| RE-Free | raw_200D | LGBM | 10 | 0.754 ± 0.007 | 0.289 ± 0.003 | 0.392 ± 0.004 | 76,283 | 0.206 |

> **LightGBM `raw_200D` is the best model on every dataset** (highest test R² and lowest
> MAE), ahead of Random Forest (`raw_200D`: All 0.711, RE 0.699, RE-Free 0.726); the linear models
> are far behind (best R² 0.48–0.50). Training writes it into `results/sim_ms_best_by_dataset.csv`,
> so `predict_ms.py --best` and `validate_reference_data.py` serve LightGBM. Every embedding ×
> family is exported: **450 ONNX files** = 3 datasets × 5 embeddings (`raw_200D`, `pca_8/16/32/64`)
> × 3 families (LightGBM/RF/Linear) × 10 ensemble members — for the PCA variants the projection is
> folded into the graph (see `_pca_passthrough`) — so every other model stays reachable via
> `predict_ms.py --all` or `--model`.

### Results — All materials

| Embedding | Model | N | R² (mean ± std) | MAE (mean ± std) | RMSE (mean ± std) | MAE_Am | MedRelErr |
|---|---|---|---|---|---|---|---|
| raw_200D | LGBM | 10 | 0.745 ± 0.006 | 0.298 ± 0.002 | 0.402 ± 0.003 | 76,834 | 0.216 |
| pca_64 | LGBM | 10 | 0.716 ± 0.007 | 0.322 ± 0.003 | 0.424 ± 0.004 | 84,771 | 0.240 |
| pca_32 | LGBM | 10 | 0.714 ± 0.008 | 0.324 ± 0.003 | 0.426 ± 0.004 | 85,003 | 0.241 |
| raw_200D | RF | 10 | 0.711 ± 0.007 | 0.322 ± 0.003 | 0.429 ± 0.004 | 83,372 | 0.234 |
| pca_16 | LGBM | 10 | 0.691 ± 0.007 | 0.338 ± 0.003 | 0.442 ± 0.004 | 88,996 | 0.255 |
| pca_32 | RF | 10 | 0.685 ± 0.006 | 0.345 ± 0.003 | 0.447 ± 0.003 | 92,620 | 0.258 |
| pca_16 | RF | 10 | 0.681 ± 0.006 | 0.347 ± 0.003 | 0.450 ± 0.003 | 92,876 | 0.261 |
| pca_64 | RF | 10 | 0.664 ± 0.006 | 0.353 ± 0.003 | 0.461 ± 0.004 | 93,709 | 0.263 |
| pca_8 | RF | 10 | 0.605 ± 0.007 | 0.384 ± 0.003 | 0.501 ± 0.004 | 104,198 | 0.287 |
| pca_8 | LGBM | 10 | 0.562 ± 0.007 | 0.415 ± 0.003 | 0.527 ± 0.004 | 113,261 | 0.322 |
| raw_200D | Linear | 10 | 0.475 ± 0.008 | 0.461 ± 0.001 | 0.577 ± 0.002 | 137,218 | 0.355 |
| pca_64 | Linear | 10 | 0.474 ± 0.008 | 0.462 ± 0.001 | 0.578 ± 0.002 | 137,097 | 0.356 |
| pca_32 | Linear | 10 | 0.439 ± 0.008 | 0.481 ± 0.001 | 0.596 ± 0.002 | 138,775 | 0.375 |
| pca_16 | Linear | 10 | 0.398 ± 0.010 | 0.502 ± 0.002 | 0.618 ± 0.002 | 143,897 | 0.398 |
| pca_8 | Linear | 10 | 0.111 ± 0.005 | 0.624 ± 0.005 | 0.751 ± 0.005 | 178,381 | 0.502 |

### Results — RE materials

| Embedding | Model | N | R² (mean ± std) | MAE (mean ± std) | RMSE (mean ± std) | MAE_Am | MedRelErr |
|---|---|---|---|---|---|---|---|
| raw_200D | LGBM | 10 | 0.761 ± 0.005 | 0.282 ± 0.003 | 0.390 ± 0.004 | 69,732 | 0.197 |
| pca_64 | LGBM | 10 | 0.738 ± 0.008 | 0.303 ± 0.005 | 0.408 ± 0.006 | 75,729 | 0.220 |
| pca_32 | LGBM | 10 | 0.725 ± 0.006 | 0.314 ± 0.004 | 0.418 ± 0.005 | 78,388 | 0.232 |
| raw_200D | RF | 10 | 0.699 ± 0.007 | 0.328 ± 0.004 | 0.438 ± 0.006 | 81,424 | 0.241 |
| pca_16 | LGBM | 10 | 0.681 ± 0.008 | 0.344 ± 0.004 | 0.451 ± 0.005 | 85,690 | 0.259 |
| pca_32 | RF | 10 | 0.673 ± 0.007 | 0.355 ± 0.004 | 0.456 ± 0.005 | 89,817 | 0.271 |
| pca_64 | RF | 10 | 0.662 ± 0.008 | 0.354 ± 0.006 | 0.463 ± 0.007 | 88,696 | 0.265 |
| pca_16 | RF | 10 | 0.660 ± 0.008 | 0.360 ± 0.004 | 0.465 ± 0.005 | 90,179 | 0.273 |
| pca_8 | LGBM | 10 | 0.572 ± 0.012 | 0.406 ± 0.004 | 0.521 ± 0.006 | 104,528 | 0.310 |
| pca_8 | RF | 10 | 0.572 ± 0.011 | 0.401 ± 0.004 | 0.522 ± 0.006 | 103,153 | 0.301 |
| raw_200D | Linear | 10 | 0.485 ± 0.011 | 0.451 ± 0.006 | 0.572 ± 0.007 | 123,785 | 0.335 |
| pca_64 | Linear | 10 | 0.483 ± 0.011 | 0.452 ± 0.006 | 0.573 ± 0.007 | 123,862 | 0.339 |
| pca_32 | Linear | 10 | 0.417 ± 0.009 | 0.494 ± 0.004 | 0.609 ± 0.005 | 130,809 | 0.396 |
| pca_16 | Linear | 10 | 0.301 ± 0.009 | 0.553 ± 0.006 | 0.667 ± 0.006 | 143,166 | 0.449 |
| pca_8 | Linear | 10 | 0.102 ± 0.006 | 0.638 ± 0.006 | 0.756 ± 0.006 | 167,625 | 0.518 |

### Results — RE-Free materials

| Embedding | Model | N | R² (mean ± std) | MAE (mean ± std) | RMSE (mean ± std) | MAE_Am | MedRelErr |
|---|---|---|---|---|---|---|---|
| raw_200D | LGBM | 10 | 0.754 ± 0.007 | 0.289 ± 0.003 | 0.392 ± 0.004 | 76,283 | 0.206 |
| raw_200D | RF | 10 | 0.726 ± 0.006 | 0.312 ± 0.002 | 0.415 ± 0.003 | 84,651 | 0.227 |
| pca_64 | LGBM | 10 | 0.722 ± 0.007 | 0.315 ± 0.003 | 0.417 ± 0.004 | 84,841 | 0.232 |
| pca_32 | LGBM | 10 | 0.722 ± 0.007 | 0.315 ± 0.002 | 0.417 ± 0.003 | 84,952 | 0.232 |
| pca_16 | LGBM | 10 | 0.695 ± 0.007 | 0.332 ± 0.002 | 0.437 ± 0.003 | 89,507 | 0.248 |
| pca_32 | RF | 10 | 0.684 ± 0.006 | 0.342 ± 0.002 | 0.445 ± 0.003 | 95,143 | 0.255 |
| pca_16 | RF | 10 | 0.676 ± 0.006 | 0.347 ± 0.001 | 0.451 ± 0.002 | 96,081 | 0.260 |
| pca_64 | RF | 10 | 0.671 ± 0.008 | 0.347 ± 0.002 | 0.454 ± 0.003 | 95,296 | 0.259 |
| pca_8 | RF | 10 | 0.592 ± 0.008 | 0.390 ± 0.002 | 0.505 ± 0.004 | 108,802 | 0.293 |
| pca_8 | LGBM | 10 | 0.583 ± 0.007 | 0.398 ± 0.002 | 0.511 ± 0.004 | 111,061 | 0.303 |
| raw_200D | Linear | 10 | 0.501 ± 0.009 | 0.444 ± 0.002 | 0.559 ± 0.003 | 139,112 | 0.343 |
| pca_64 | Linear | 10 | 0.501 ± 0.009 | 0.444 ± 0.002 | 0.559 ± 0.003 | 138,993 | 0.343 |
| pca_32 | Linear | 10 | 0.481 ± 0.010 | 0.454 ± 0.003 | 0.570 ± 0.003 | 139,758 | 0.355 |
| pca_16 | Linear | 10 | 0.424 ± 0.009 | 0.482 ± 0.003 | 0.600 ± 0.002 | 145,708 | 0.376 |
| pca_8 | Linear | 10 | 0.184 ± 0.005 | 0.586 ± 0.004 | 0.715 ± 0.004 | 175,464 | 0.462 |


### Validation results (job 33217057)

`table_validate_reference.csv` (28 ferro-/ferrimagnetic references + Cu/Al) and
`table_validate_ferri_reference.csv` (13 ferrimagnets). **None** of the references is in the training
data (`in_training = no` for all), so this is a genuine out-of-sample check. The 15 ferromagnets are
predicted with a median |rel. error| of **16 %** (e.g. Fe −4 %, Sm₂Co₁₇ −4 %, Co₂MnSi −3 %,
Nd₂Fe₁₄B −13 %; largest: Cu₂MnAl +32 %, MnAs +30 %, Ni −29 %); before the hold-out, when 10 of them
were in the training data, it was 12 %. The 13 ferrimagnets are over-predicted by +233 % (Fe₃O₄) to
+882 % (MgFe₂O₄) and +7948 % for Gd₃Fe₅O₁₂ (median +358 %), as expected for a model of the collinear
DFT moment; these values are essentially unchanged by the hold-out (none of the ferrimagnets but
Fe₂O₃ and LiFe₅O₈ was in the data). Overall median |rel. error| over the 28 references: 31 %.
