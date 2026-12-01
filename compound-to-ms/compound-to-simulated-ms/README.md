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
> and the deployed LightGBM model (`raw_200D`) over-predicts every one — median |rel.err| ≈ +356 %,
> e.g. Fe₃O₄ +235 %, YIG (Y₃Fe₅O₁₂) +507 %, up to +7999 % for Gd₃Fe₅O₁₂ (near its compensation
> point) — confirming that the learned quantity is the collinear moment, not the net Ms. On the
> 28-compound `validation_reference.csv` (15 ferromagnets + the same 13 ferrimagnets, plus Cu/Al as
> non-magnetic checks; predictions in `table_validate_reference.csv`, written by `run_1node-predict.sh`) the
> ferromagnets are predicted well — median |rel.err| ≈ 12 % (Fe +1 %, Nd₂Fe₁₄B −8 %) — while the
> overall median |rel.err| is 33 %, driven by the ferrimagnets.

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
known ferrimagnets): **All 56,748**, **RE 19,974**, **RE-Free 36,774** compositions; Ms range
5.0×10⁴ – 2.1×10⁶ A/m (median 2.5×10⁵). All three datasets (RE, RE-Free, All) were (re)trained
together on this data with the current config **{Linear, RF, LightGBM}**, 10-member ensembles,
`re_features: true` (SLURM jobs 33149057 RE, 33149095 RE-Free, 33149096 All; 2026-11-30).

### Best model per dataset

Deployed model per dataset (from `results/sim_ms_best_by_dataset.csv`, which `predict_ms.py --best`
and `validate_reference_data.py` read; ensemble mean ± std over N = 10 splits):

| Dataset | Embedding | Model | N | R² (mean ± std) | MAE (mean ± std) | RMSE (mean ± std) | MAE_Am | MedRelErr |
|---|---|---|---|---|---|---|---|---|
| All | raw_200D | LGBM | 10 | 0.748 ± 0.004 | 0.298 ± 0.003 | 0.401 ± 0.003 | 76,692 | 0.216 |
| RE-Free | raw_200D | LGBM | 10 | 0.758 ± 0.005 | 0.288 ± 0.003 | 0.390 ± 0.004 | 75,925 | 0.205 |
| RE | raw_200D | LGBM | 10 | 0.758 ± 0.008 | 0.283 ± 0.004 | 0.391 ± 0.006 | 69,876 | 0.197 |

> **LightGBM `raw_200D` is the best model on every dataset** (highest test R² and lowest
> MAE), ahead of Random Forest (`raw_200D`: All 0.712, RE 0.699, RE-Free 0.729); the linear models
> are far behind (best R² 0.48–0.51). Training writes it into `results/sim_ms_best_by_dataset.csv`,
> so `predict_ms.py --best` and `validate_reference_data.py` serve LightGBM. Every embedding ×
> family is exported: **450 ONNX files** = 3 datasets × 5 embeddings (`raw_200D`, `pca_8/16/32/64`)
> × 3 families (LightGBM/RF/Linear) × 10 ensemble members — for the PCA variants the projection is
> folded into the graph (see `_pca_passthrough`) — so every other model stays reachable via
> `predict_ms.py --all` or `--model`.

### Results — All materials

| Embedding | Model | N | R² (mean ± std) | MAE (mean ± std) | RMSE (mean ± std) | MAE_Am | MedRelErr |
|---|---|---|---|---|---|---|---|
| raw_200D | LGBM | 10 | 0.748 ± 0.004 | 0.298 ± 0.003 | 0.401 ± 0.003 | 76,692 | 0.216 |
| pca_64 | LGBM | 10 | 0.719 ± 0.005 | 0.322 ± 0.002 | 0.423 ± 0.003 | 84,665 | 0.240 |
| pca_32 | LGBM | 10 | 0.717 ± 0.005 | 0.323 ± 0.002 | 0.424 ± 0.003 | 84,811 | 0.241 |
| raw_200D | RF | 10 | 0.712 ± 0.006 | 0.321 ± 0.002 | 0.428 ± 0.003 | 83,030 | 0.232 |
| pca_16 | LGBM | 10 | 0.694 ± 0.004 | 0.338 ± 0.002 | 0.441 ± 0.003 | 88,717 | 0.254 |
| pca_32 | RF | 10 | 0.687 ± 0.004 | 0.344 ± 0.002 | 0.447 ± 0.002 | 92,326 | 0.259 |
| pca_16 | RF | 10 | 0.682 ± 0.004 | 0.347 ± 0.002 | 0.450 ± 0.003 | 92,735 | 0.261 |
| pca_64 | RF | 10 | 0.666 ± 0.005 | 0.353 ± 0.002 | 0.461 ± 0.003 | 93,533 | 0.263 |
| pca_8 | RF | 10 | 0.604 ± 0.006 | 0.385 ± 0.003 | 0.502 ± 0.003 | 104,121 | 0.287 |
| pca_8 | LGBM | 10 | 0.563 ± 0.005 | 0.415 ± 0.002 | 0.528 ± 0.002 | 113,032 | 0.322 |
| raw_200D | Linear | 10 | 0.481 ± 0.004 | 0.460 ± 0.001 | 0.575 ± 0.002 | 136,155 | 0.353 |
| pca_64 | Linear | 10 | 0.479 ± 0.004 | 0.461 ± 0.001 | 0.576 ± 0.002 | 136,133 | 0.355 |
| pca_32 | Linear | 10 | 0.444 ± 0.004 | 0.480 ± 0.001 | 0.595 ± 0.002 | 138,537 | 0.374 |
| pca_16 | Linear | 10 | 0.402 ± 0.006 | 0.502 ± 0.002 | 0.617 ± 0.003 | 144,072 | 0.398 |
| pca_8 | Linear | 10 | 0.111 ± 0.003 | 0.625 ± 0.003 | 0.753 ± 0.003 | 178,788 | 0.503 |

### Results — RE materials

| Embedding | Model | N | R² (mean ± std) | MAE (mean ± std) | RMSE (mean ± std) | MAE_Am | MedRelErr |
|---|---|---|---|---|---|---|---|
| raw_200D | LGBM | 10 | 0.758 ± 0.008 | 0.283 ± 0.004 | 0.391 ± 0.006 | 69,876 | 0.197 |
| pca_64 | LGBM | 10 | 0.735 ± 0.010 | 0.303 ± 0.006 | 0.410 ± 0.008 | 75,976 | 0.218 |
| pca_32 | LGBM | 10 | 0.724 ± 0.009 | 0.314 ± 0.005 | 0.418 ± 0.007 | 78,509 | 0.231 |
| raw_200D | RF | 10 | 0.699 ± 0.008 | 0.328 ± 0.004 | 0.437 ± 0.006 | 81,366 | 0.240 |
| pca_16 | LGBM | 10 | 0.680 ± 0.009 | 0.343 ± 0.005 | 0.450 ± 0.007 | 85,557 | 0.258 |
| pca_32 | RF | 10 | 0.673 ± 0.009 | 0.354 ± 0.005 | 0.455 ± 0.007 | 89,665 | 0.269 |
| pca_16 | RF | 10 | 0.661 ± 0.009 | 0.358 ± 0.006 | 0.463 ± 0.008 | 89,798 | 0.270 |
| pca_64 | RF | 10 | 0.659 ± 0.010 | 0.354 ± 0.006 | 0.465 ± 0.007 | 88,988 | 0.264 |
| pca_8 | RF | 10 | 0.577 ± 0.007 | 0.398 ± 0.003 | 0.518 ± 0.005 | 102,049 | 0.298 |
| pca_8 | LGBM | 10 | 0.573 ± 0.008 | 0.405 ± 0.005 | 0.520 ± 0.006 | 104,111 | 0.309 |
| raw_200D | Linear | 10 | 0.482 ± 0.011 | 0.451 ± 0.007 | 0.573 ± 0.008 | 124,424 | 0.334 |
| pca_64 | Linear | 10 | 0.480 ± 0.012 | 0.453 ± 0.006 | 0.574 ± 0.008 | 124,543 | 0.338 |
| pca_32 | Linear | 10 | 0.414 ± 0.012 | 0.494 ± 0.006 | 0.609 ± 0.007 | 130,746 | 0.396 |
| pca_16 | Linear | 10 | 0.299 ± 0.012 | 0.553 ± 0.005 | 0.667 ± 0.006 | 143,007 | 0.450 |
| pca_8 | Linear | 10 | 0.102 ± 0.010 | 0.636 ± 0.006 | 0.754 ± 0.007 | 167,238 | 0.516 |

### Results — RE-Free materials

| Embedding | Model | N | R² (mean ± std) | MAE (mean ± std) | RMSE (mean ± std) | MAE_Am | MedRelErr |
|---|---|---|---|---|---|---|---|
| raw_200D | LGBM | 10 | 0.758 ± 0.005 | 0.288 ± 0.003 | 0.390 ± 0.004 | 75,925 | 0.205 |
| raw_200D | RF | 10 | 0.729 ± 0.005 | 0.312 ± 0.003 | 0.413 ± 0.004 | 84,520 | 0.227 |
| pca_64 | LGBM | 10 | 0.726 ± 0.004 | 0.314 ± 0.003 | 0.415 ± 0.004 | 84,742 | 0.231 |
| pca_32 | LGBM | 10 | 0.725 ± 0.005 | 0.315 ± 0.003 | 0.416 ± 0.004 | 84,951 | 0.232 |
| pca_16 | LGBM | 10 | 0.698 ± 0.006 | 0.332 ± 0.003 | 0.436 ± 0.004 | 89,545 | 0.248 |
| pca_32 | RF | 10 | 0.688 ± 0.005 | 0.341 ± 0.003 | 0.443 ± 0.004 | 94,962 | 0.255 |
| pca_16 | RF | 10 | 0.680 ± 0.006 | 0.346 ± 0.004 | 0.449 ± 0.005 | 95,859 | 0.259 |
| pca_64 | RF | 10 | 0.675 ± 0.006 | 0.347 ± 0.003 | 0.452 ± 0.004 | 95,213 | 0.259 |
| pca_8 | RF | 10 | 0.594 ± 0.008 | 0.390 ± 0.003 | 0.506 ± 0.003 | 109,085 | 0.294 |
| pca_8 | LGBM | 10 | 0.586 ± 0.007 | 0.398 ± 0.003 | 0.511 ± 0.003 | 111,287 | 0.304 |
| raw_200D | Linear | 10 | 0.508 ± 0.007 | 0.444 ± 0.004 | 0.556 ± 0.005 | 138,333 | 0.347 |
| pca_64 | Linear | 10 | 0.508 ± 0.007 | 0.445 ± 0.004 | 0.556 ± 0.005 | 138,225 | 0.347 |
| pca_32 | Linear | 10 | 0.487 ± 0.007 | 0.455 ± 0.004 | 0.568 ± 0.004 | 139,478 | 0.357 |
| pca_16 | Linear | 10 | 0.430 ± 0.008 | 0.483 ± 0.005 | 0.599 ± 0.005 | 145,632 | 0.379 |
| pca_8 | Linear | 10 | 0.186 ± 0.011 | 0.587 ± 0.006 | 0.715 ± 0.008 | 175,674 | 0.463 |

