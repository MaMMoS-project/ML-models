#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Pre-process the raw sources into the EXPERIMENTAL saturation-magnetisation dataset.

Stage-1 of the compound-to-experimental-ms pipeline (analogous to
``compound-to-experimental-tc/src/process_tc_data.py``, but for Ms and specialised to the
experimental target only — this project trains a model that predicts Ms directly from a
compound formula).

It reads the raw EXPERIMENTAL Ms sources from ``data/raw/``, converts every source to a common
unit (ampere/metre, A/m), pools all values for a composition and reduces them with a SINGLE
median (matching my_ms/src/build_merged_dataset.py and the compound-to-tc projects — no
mean, no median-of-medians, no per-source pre-averaging), flags rare-earth membership with
pymatgen, drops compositions whose formula pymatgen cannot parse, and writes:

    preprocessed_data/Experimental_Ms_all.csv      composition, Ms
    preprocessed_data/Experimental_Ms_RE.csv       composition, Ms   (rare-earth only)
    preprocessed_data/Experimental_Ms_RE-Free.csv  composition, Ms   (rare-earth free)

Ms is the experimental saturation magnetisation in A/m.

Raw EXPERIMENTAL sources (in data/raw/) and their conversion to A/m:
    literature_values.csv     sep=';'  'Compound'      'mu0Ms (T)'      / MU_0
    Bhandari_I_exp.csv        sep='|'  'Material'      'Ms_exp (MA/m)'  * 1e6
    Bhandari_XIII_exp.csv     sep='|'  'Material'      'Ms (MA/m)'      * 1e6
    Nemad_extracted_Ms.csv    csv (#-comments)  'composition'  'Ms'    already A/m

EXCLUDED (Materials Project — treated as SIMULATED, not considered here):
    mp_fm_dedup_exp_data.csv  — every value is a DFT-computed `total_magnetization`, NOT a
                                measurement. The MP `source='experimental'` / `theoretical=False`
                                flag only means the *crystal structure* came from an experimental
                                database (e.g. ICSD); the magnetisation itself is always simulated.
                                All Materials Project data are therefore treated as simulated and
                                left out of this experimental dataset (the `load_mp_exp` loader
                                below is kept for reference but is NOT in EXP_LOADERS). Such data
                                belong in the compound-to-simulated-ms project instead.

Usage:
    python -m src.preprocess_ms_data
    python src/preprocess_ms_data.py --data-dir data/raw --out-dir preprocessed_data

Held-out validation compounds (added 2026-12-02):
    Every ferro-/ferrimagnetic compound (``is_ferro_or_ferri == yes``) of
    ``data/validation_reference.csv`` and ``data/validation_ferrimagnetic_compounds_reference.csv``
    is REMOVED from the training data (reduced-formula match), so that the external
    validation in ``src/validate_reference_data.py`` is genuinely out-of-sample. The removed
    rows are written to ``<out-dir>/excluded_validation_compounds.csv``. The non-magnetic
    controls are left untouched. ``--keep-validation`` restores the previous behaviour; it is
    used to build the copies of the preprocessed tables for experimental-simulation-ms, whose
    pair data must NOT lose these compounds.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from pymatgen.core import Composition

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------
MU_0 = 4e-7 * np.pi          # vacuum permeability [T*m/A]
MU_B = 9.2740100657e-24      # Bohr magneton [J/T]
ANGSTROM = 1e-10             # [m]

KEY = "composition"
MS_COL = "Ms"                # experimental saturation magnetisation [A/m]

# Rare earths: Sc, Y and the lanthanides La..Lu.
RARE_EARTHS = {
    "Sc", "Y", "La", "Ce", "Pr", "Nd", "Pm", "Sm", "Eu", "Gd",
    "Tb", "Dy", "Ho", "Er", "Tm", "Yb", "Lu",
}


def has_rare_earth(formula) -> "bool | None":
    """True/False if *formula* contains a rare-earth element, or None if pymatgen cannot
    parse it (used both to flag RE and to drop non-fixed-formula placeholder strings)."""
    try:
        elements = {str(e) for e in Composition(str(formula)).elements}
    except Exception:
        return None
    return bool(elements & RARE_EARTHS)


def reduced_formula(formula) -> "str | None":
    """Canonical reduced formula for deduplication (e.g. CoFe2O4 -> Fe2CoO4), or None if the
    string cannot be parsed. Used so different spellings of the same compound are pooled
    together instead of surviving as separate rows with conflicting Ms values."""
    try:
        return Composition(str(formula).strip()).reduced_formula
    except Exception:
        return None


# Ferrimagnet families that are essentially always ferrimagnetic and identifiable from the
# formula. Their DFT/collinear "Ms" is the UNCOMPENSATED sublattice sum, several-fold larger
# than the true net Ms, so by default they are dropped from the training set (see README /
# further_improvements.txt #2). IMPORTANT: composition CANNOT identify ferrimagnetism in
# general (it is a magnetic-structure property), so this is a high-confidence CURATED subset
# only -- to be extended later; the dataset may still contain UNKNOWN ferrimagnets.
_GARNET_A = {"Y", "La", "Ce", "Pr", "Nd", "Pm", "Sm", "Eu", "Gd", "Tb", "Dy", "Ho", "Er",
             "Tm", "Yb", "Lu", "Bi"}                 # iron-garnet A-site cations
_SPINEL_M = {"Mg", "Mn", "Co", "Ni", "Cu", "Zn", "Cd", "Li"}   # classic spinel-ferrite A-site


def is_known_ferrimagnet(formula) -> bool:
    """True for the high-confidence ferrimagnet families: magnetite Fe3O4, classic spinel
    ferrites MFe2O4, iron garnets R3Fe5O12, hexaferrites MFe12O19. Curated, NOT exhaustive."""
    try:
        d = Composition(str(formula)).get_el_amt_dict()
    except Exception:
        return False
    O = d.get("O", 0.0)
    Fe = d.get("Fe", 0.0)
    if O <= 0 or Fe <= 0:
        return False
    cats = sum(v for k, v in d.items() if k != "O")
    noFe = {k: v for k, v in d.items() if k not in ("O", "Fe")}
    # iron garnet R3Fe5O12 (Fe:O = 5:12; all non-Fe cations are garnet A-site)
    if abs(Fe / O - 5 / 12) < 1e-9 and abs(cats / O - 8 / 12) < 1e-9 \
            and noFe and all(k in _GARNET_A for k in noFe):
        return True
    # hexaferrite MFe12O19 (Fe:O = 12:19; M in Ba/Sr/Pb)
    if abs(Fe / O - 12 / 19) < 1e-9 and (set(noFe) & {"Ba", "Sr", "Pb"}):
        return True
    # spinel: magnetite Fe3O4, or classic MFe2O4 (single textbook divalent cation)
    if abs(cats / O - 3 / 4) < 1e-9:
        if abs(Fe - 3) < 1e-9 and not noFe:
            return True
        if abs(Fe - 2) < 1e-9 and len(noFe) == 1 and set(noFe) <= _SPINEL_M:
            return True
    return False


# ---------------------------------------------------------------------------
# Per-source loaders -> DataFrame[composition, Ms]
# ---------------------------------------------------------------------------
def _frame(comp, values) -> pd.DataFrame:
    out = pd.DataFrame({KEY: comp.astype(str).str.strip(),
                        MS_COL: pd.to_numeric(values, errors="coerce")})
    return out.dropna(subset=[MS_COL])


def load_literature(d: Path) -> pd.DataFrame:
    df = pd.read_csv(d / "literature_values.csv", sep=";")
    return _frame(df["Compound"], df["mu0Ms (T)"] / MU_0)


def load_bhandari_i(d: Path) -> pd.DataFrame:      # MA/m
    df = pd.read_csv(d / "Bhandari_I_exp.csv", sep="|")
    return _frame(df["Material"], df["Ms_exp (MA/m)"] * 1e6)


def load_bhandari_xiii(d: Path) -> pd.DataFrame:   # MA/m
    df = pd.read_csv(d / "Bhandari_XIII_exp.csv", sep="|")
    return _frame(df["Material"], df["Ms (MA/m)"] * 1e6)


def load_nemad(d: Path) -> pd.DataFrame:           # already A/m
    """Experimental Ms extracted from the NEMAD magnetic-materials database (Experimental==True
    rows of MagneticMaterials_All.csv; generated by extract_ms.py). The file has leading ``#``
    comment lines and two columns ``composition, Ms`` with Ms already in A/m."""
    df = pd.read_csv(d / "Nemad_extracted_Ms.csv", comment="#")
    return _frame(df["composition"], df["Ms"])


def load_mp_exp(d: Path) -> pd.DataFrame:          # mu_B / Angstrom^3 -> A/m
    """Materials Project data. DEPRECATED / NOT USED: its `total_magnetization` is a DFT value
    (simulated), not a measurement — the MP `source='experimental'` flag refers only to the
    structure provenance. Kept for reference; deliberately absent from EXP_LOADERS so no MP data
    enters the experimental dataset. Belongs in compound-to-simulated-ms."""
    df = pd.read_csv(d / "mp_fm_dedup_exp_data.csv",
                     usecols=["formula_pretty", "total_magnetization_normalized_vol"])
    ms = df["total_magnetization_normalized_vol"] * MU_B / (ANGSTROM ** 3)
    return _frame(df["formula_pretty"], ms)


# Materials Project (load_mp_exp) is intentionally EXCLUDED: all MP magnetisations are DFT
# (simulated), not measured, so they are treated as simulated and not considered here.
EXP_LOADERS = [load_literature, load_bhandari_i, load_bhandari_xiii, load_nemad]


# ---------------------------------------------------------------------------
# Aggregate, flag, split
# ---------------------------------------------------------------------------
def process(data_dir: Path, ms_threshold: float = 50_000.0,
            include_ferrimagnets: bool = False) -> pd.DataFrame:
    """Pool all experimental sources, canonicalise each formula to its reduced formula so
    variants of the same compound merge (e.g. CoFe2O4 / Fe2CoO4 -> Fe2CoO4), take a single
    median per reduced composition, drop compounds with Ms <= ms_threshold (as my_ms does;
    pass 0 to disable), and by default DROP known ferrimagnets (whose collinear DFT Ms is not
    the net Ms; pass include_ferrimagnets=True to keep them). Returns
    [composition, Ms, contains_re]."""
    pooled = pd.concat([ld(data_dir) for ld in EXP_LOADERS], ignore_index=True)

    # Canonicalise to reduced formula BEFORE deduplication, so different spellings of the
    # same compound are pooled together. Unparsable strings become NaN and are dropped.
    pooled[KEY] = pooled[KEY].map(reduced_formula)
    n_unparsable = int(pooled[KEY].isna().sum())
    pooled = pooled.dropna(subset=[KEY])

    # single pooled median per (reduced) composition
    df = pooled.groupby(KEY, as_index=False)[MS_COL].median()

    # Discard low-Ms compounds (near-zero / non-magnetic; DFT Ms unreliable there).
    if ms_threshold and ms_threshold > 0:
        n0 = len(df)
        df = df[df[MS_COL] > ms_threshold].reset_index(drop=True)
        df.attrs["thr_dropped"] = n0 - len(df)
    else:
        df.attrs["thr_dropped"] = 0

    # Known ferrimagnets: their DFT Ms is the uncompensated collinear moment, not the net Ms.
    ferri = df[KEY].map(is_known_ferrimagnet)
    df.attrs["n_ferri"] = int(ferri.sum())
    df.attrs["ferri_included"] = bool(include_ferrimagnets)
    if not include_ferrimagnets:
        df = df[~ferri].reset_index(drop=True)

    # reduced formulae are all parseable, so this is never None here.
    df["contains_re"] = df[KEY].map(has_rare_earth).astype(bool)
    df.attrs["dropped"] = n_unparsable
    return df


# ---------------------------------------------------------------------------
# Hold out the external validation compounds
# ---------------------------------------------------------------------------
VALIDATION_REFS = ("validation_reference.csv", "validation_ferrimagnetic_compounds_reference.csv")
HOLDOUT_NEW_MATERIALS = False   # also hold out new_materials.txt


def holdout_compounds(root: Path) -> pd.DataFrame:
    """Reduced formulas of the compounds that must not be in the training data."""
    rows = []
    for name in VALIDATION_REFS:
        ref = pd.read_csv(root / "data" / name)
        ref = ref[ref["is_ferro_or_ferri"].astype(str).str.strip().str.lower() == "yes"]
        rows += [(f, name) for f in ref["formula"].astype(str).str.strip()]
    if HOLDOUT_NEW_MATERIALS:
        for line in open(root / "new_materials.txt"):
            f = line.split("#")[0].strip()
            if f:
                rows.append((f, "new_materials.txt"))
    held = pd.DataFrame(rows, columns=["formula", "source"])
    held[KEY] = held["formula"].map(reduced_formula)
    bad = held[held[KEY].isna()]
    if len(bad):
        raise SystemExit(f"Unparseable hold-out formulas: {list(bad['formula'])}")
    return held.drop_duplicates(subset=[KEY, "source"])


def exclude_validation(df: pd.DataFrame, root: Path):
    """Remove the hold-out compounds from df; return (kept, removed)."""
    held = holdout_compounds(root)
    mask = df[KEY].isin(set(held[KEY]))
    src = held.groupby(KEY)["source"].apply(lambda s: "; ".join(sorted(set(s))))
    names = held.drop_duplicates(KEY).set_index(KEY)["formula"]
    removed = df[mask].copy()
    removed.insert(0, "formula", removed[KEY].map(names))
    removed["source"] = removed[KEY].map(src)
    return df[~mask].reset_index(drop=True), removed.reset_index(drop=True)


def split_re(df: pd.DataFrame):
    re_df   = df[df["contains_re"]].drop(columns="contains_re").reset_index(drop=True)
    re_free = df[~df["contains_re"]].drop(columns="contains_re").reset_index(drop=True)
    return re_df, re_free


def main() -> None:
    root = Path(__file__).resolve().parent.parent
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--data-dir", default=str(root / "data" / "raw"),
                   help="Directory with the raw source files (default: <project>/data/raw).")
    p.add_argument("--out-dir", default=str(root / "preprocessed_data"),
                   help="Output directory (default: <project>/preprocessed_data).")
    p.add_argument("--ms-threshold", type=float, default=50_000.0,
                   help="Drop compounds with Ms <= this (A/m); 0 disables. "
                        "Default 50000, as in my_ms.")
    p.add_argument("--include-ferrimagnets", action="store_true",
                   help="Keep known ferrimagnets (default: drop them). Their DFT/collinear Ms "
                        "is the uncompensated sublattice sum, not the net saturation "
                        "magnetisation.")
    p.add_argument("--keep-validation", action="store_true",
                   help="do NOT remove the validation compounds from the training data "
                        "(used for the experimental-simulation-ms copies)")
    args = p.parse_args(args=[])
    data_dir = Path(args.data_dir)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    df = process(data_dir, ms_threshold=args.ms_threshold,
                 include_ferrimagnets=args.include_ferrimagnets)
    excl_path = out_dir / "excluded_validation_compounds.csv"
    if args.keep_validation:
        print("Validation compounds KEPT in the data (--keep-validation)")
        if excl_path.exists():
            excl_path.unlink()
    else:
        n_before = len(df)
        attrs = dict(df.attrs)
        df, removed = exclude_validation(df, root)
        df.attrs.update(attrs)
        removed.to_csv(excl_path, index=False)
        print(f"Removed {len(removed)} hold-out compounds from the training data "
              f"(see {excl_path}): {', '.join(removed['formula'])}")
        print(f"  {n_before} -> {len(df)} compositions")
    re_df, re_free = split_re(df)

    df.drop(columns="contains_re").to_csv(out_dir / "Experimental_Ms_all.csv", index=False)
    re_df.to_csv(out_dir / "Experimental_Ms_RE.csv", index=False)
    re_free.to_csv(out_dir / "Experimental_Ms_RE-Free.csv", index=False)

    print(f"Experimental Ms  — {len(df)} compositions "
          f"(Ms>{args.ms_threshold:.0f} A/m dropped {df.attrs['thr_dropped']}; "
          f"dropped {df.attrs['dropped']} unparsable)")
    print(f"  RE / RE-free   : {len(re_df)} / {len(re_free)}")
    print(f"  Ms [A/m] range : {df[MS_COL].min():.3e} .. {df[MS_COL].max():.3e} "
          f"(median {df[MS_COL].median():.3e})")
    n_ferri = df.attrs.get("n_ferri", 0)
    if args.include_ferrimagnets:
        print(f"  !! CAREFUL: {n_ferri} KNOWN ferrimagnets ARE INCLUDED — their Ms is the "
              f"collinear (uncompensated) moment, not the net magnetisation.")
    else:
        print(f"  Dropped {n_ferri} KNOWN ferrimagnets (magnetite / spinel ferrites / "
              f"garnets / hexaferrites).")
        print(f"  !! CAREFUL: the dataset MAY STILL CONTAIN UNKNOWN ferrimagnets — "
              f"composition cannot identify ferrimagnetism in general.")
    print(f"  wrote 4 files to {out_dir}/")


if __name__ == "__main__":
    main()
