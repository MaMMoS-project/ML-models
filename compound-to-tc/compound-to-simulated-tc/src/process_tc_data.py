#!/usr/bin/env python
# coding: utf-8
"""Build the SIMULATED-Tc preprocessed_data from the CURATED simulation-only sources.

This project (compound-to-simulated-tc) now produces Simulation_Tc*.csv ONLY, and from the
curated split files in ``data/curated/`` rather than from the raw sources. Those curated
files come from the Curated-Tc-data curation:
  * step 03 split every raw source into ``<source>_experimental.csv`` / ``<source>_simulated.csv``
    using each source's own exp/sim flag, overridden for RE-free compounds by partner UU's
    Sim-TC-HH-NH-AV.xlsx (prefer measured; theory -> simulated), and DROPPED the entries UU
    flagged as wrong/unusable;
  * step 04 regenerated the preprocessed data from those splits.
This script reproduces step 04's SIMULATION path exactly: pool every
``data/curated/*_simulated.csv`` and run the same clean / reduced-formula / median-dedup /
RE-split as the original pipeline. All "which compounds are kept vs dropped" decisions are
already baked into the curated ``*_simulated.csv`` files, so this script just pools and
processes them (no further dropping here, apart from the hold-out below).

Held-out validation compounds (added 2026-12-02):
    Every compound of ``data/validation_reference.csv`` with a true Curie temperature
    (``is_curie_temperature == yes``) is REMOVED from the training data (reduced-formula
    match), so that the external validation in ``src/validate_reference_data.py`` is
    genuinely out-of-sample. The removed rows are written to
    ``preprocessed_data/excluded_validation_compounds.csv``. The non-scored control entries
    (antiferromagnets = Neel T, nonmagnetic) are left untouched. ``--keep-validation``
    restores the previous behaviour.

Outputs (preprocessed_data/):
    Simulation_Tc_all.csv       composition, Tc_sim
    Simulation_Tc_RE.csv        composition, Tc_sim   (rare-earth)
    Simulation_Tc_RE-Free.csv   composition, Tc_sim   (rare-earth free)
    Simulated_Tc.csv            copy of Simulation_Tc_all.csv

The original raw-source generator (produced both experimental and simulated) is kept at
``src/process_tc_data.py.bak``.

Run from the project root (pinned env, pymatgen==2025.6.14):
    python src/process_tc_data.py                    # validation compounds held out (default)
    python src/process_tc_data.py --keep-validation  # previous behaviour
"""

import argparse
import glob
import os

import pandas as pd
from pymatgen.core import Composition

# ---------------------------------------------------------------------------
# Constants / paths
# ---------------------------------------------------------------------------

RARE_EARTH_ELEMENTS = [
    "La", "Ce", "Pr", "Nd", "Pm", "Sm", "Eu",
    "Gd", "Tb", "Dy", "Ho", "Er", "Tm", "Yb",
    "Lu", "Sc", "Y",
]

CURATED_DIR = "./data/curated"
OUT_DIR = "./preprocessed_data"
VALIDATION_REF = "./data/validation_reference.csv"


# ---------------------------------------------------------------------------
# Helpers (identical to the original generator / Curated-Tc-data step 04)
# ---------------------------------------------------------------------------

def clean_tc_column(series: pd.Series) -> pd.Series:
    """Strip common unit/annotation noise from a Tc string column and cast to float."""
    return (
        series.astype(str)
        .str.replace(r"( )?K", "", regex=True)
        .str.replace(r"Tc( )?=", "", regex=True)
        .str.replace(r">", "", regex=False)
        .str.replace(r"±[0-9]*", "", regex=True)
        .pipe(pd.to_numeric, errors="coerce")
    )


def contains_rare_earth(composition: str) -> bool:
    return any(elem in composition for elem in RARE_EARTH_ELEMENTS)


def reduced_formula(formula):
    """Canonical reduced formula for deduplication (CoFe2O4 -> Fe2CoO4, H4O2 -> H2O), or
    None if pymatgen cannot parse the string."""
    try:
        return Composition(str(formula).strip()).reduced_formula
    except Exception:
        return None


def process(df: pd.DataFrame, tc_col_out: str) -> pd.DataFrame:
    """Clean Tc strings, drop non-numeric/negative rows, reduce formula, median-deduplicate."""
    df = df.copy()
    df["Tc"] = clean_tc_column(df["Tc"])

    # Drop rows that are still non-numeric after cleaning
    df = df[df["Tc"].notna()]

    # Drop physically impossible negative Curie temperatures before deduplication.
    df = df[df["Tc"] >= 0]

    # Canonicalise to the reduced formula BEFORE deduplication so different spellings /
    # element orderings / multiples of the same compound are pooled together.
    df["composition"] = df["composition"].apply(reduced_formula)
    df = df[df["composition"].notna()]

    # Deduplicate: take median Tc per (reduced) composition
    df = df.groupby("composition", as_index=False)["Tc"].median()
    df = df.rename(columns={"Tc": tc_col_out})

    # Annotate rare-earth membership
    df["contains_re"] = df["composition"].apply(contains_rare_earth)

    return df


def split_re(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Return (RE-containing, RE-free) DataFrames, both without the flag column."""
    re_df   = df[df["contains_re"]].drop(columns="contains_re").reset_index(drop=True)
    re_free = df[~df["contains_re"]].drop(columns="contains_re").reset_index(drop=True)
    return re_df, re_free


# ---------------------------------------------------------------------------
# Hold out the external validation compounds
# ---------------------------------------------------------------------------

def validation_compounds(path: str = VALIDATION_REF) -> pd.DataFrame:
    """Reference compounds with a true Curie temperature, as reduced formulas."""
    ref = pd.read_csv(path)
    ref = ref[ref["is_curie_temperature"].astype(str).str.strip().str.lower() == "yes"].copy()
    ref["composition"] = ref["formula"].apply(reduced_formula)
    bad = ref[ref["composition"].isna()]
    if len(bad):
        raise SystemExit(f"Unparseable validation formulas: {list(bad['formula'])}")
    return ref[["formula", "composition"]]


def exclude_validation(df: pd.DataFrame, path: str = VALIDATION_REF):
    """Remove the validation compounds from df; return (kept, removed)."""
    held = validation_compounds(path)
    mask = df["composition"].isin(set(held["composition"]))
    removed = df[mask].merge(held, on="composition", how="left")
    return df[~mask].reset_index(drop=True), removed


# ---------------------------------------------------------------------------
# Load curated simulation-only sources
# ---------------------------------------------------------------------------

def load_curated_simulated() -> tuple[pd.DataFrame, list]:
    """Pool (composition, Tc) from every curated ``*_simulated.csv`` file in data/curated/.
    Auxiliary files starting with '_' (e.g. _dropped_flagged_wrong.csv) are ignored."""
    files = sorted(
        f for f in glob.glob(os.path.join(CURATED_DIR, "*_simulated.csv"))
        if not os.path.basename(f).startswith("_")
    )
    if not files:
        raise SystemExit(f"No '*_simulated.csv' files found in {CURATED_DIR}")
    frames = [pd.read_csv(f)[["composition", "Tc"]] for f in files]
    return pd.concat(frames, ignore_index=True), [os.path.basename(f) for f in files]


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--keep-validation", action="store_true",
                        help="do NOT remove the validation compounds from the training data")
    parser.add_argument("--out-dir", default=OUT_DIR, help=f"output directory (default {OUT_DIR})")
    args = parser.parse_args(args=[])
    out_dir = args.out_dir

    pool, files = load_curated_simulated()
    print(f"Simulated (curated) — pooled {len(pool)} rows from {len(files)} files:")
    for f in files:
        print(f"    {f}")

    df_sim = process(pool, tc_col_out="Tc_sim")
    print(f"Simulated — total: {len(df_sim)}, "
          f"duplicates: {df_sim['composition'].duplicated().sum()}")

    os.makedirs(out_dir, exist_ok=True)
    excl_path = os.path.join(out_dir, "excluded_validation_compounds.csv")
    if args.keep_validation:
        print("Validation compounds KEPT in the training data (--keep-validation)")
        if os.path.exists(excl_path):
            os.remove(excl_path)
    else:
        df_sim, removed = exclude_validation(df_sim)
        removed[["formula", "composition", "Tc_sim", "contains_re"]].to_csv(excl_path, index=False)
        print(f"Removed {len(removed)} validation compounds from the training data "
              f"(see {excl_path}): {', '.join(removed['formula'])}")
        print(f"Simulated — after hold-out: {len(df_sim)} "
              f"(RE {int(df_sim['contains_re'].sum())}, RE-free {int((~df_sim['contains_re']).sum())})")

    out_all = df_sim.drop(columns="contains_re")
    out_all.to_csv(os.path.join(out_dir, "Simulation_Tc_all.csv"), index=False)
    out_all.to_csv(os.path.join(out_dir, "Simulated_Tc.csv"), index=False)  # alias copy

    df_sim_re, df_sim_re_free = split_re(df_sim)
    df_sim_re.to_csv(os.path.join(out_dir, "Simulation_Tc_RE.csv"), index=False)
    df_sim_re_free.to_csv(os.path.join(out_dir, "Simulation_Tc_RE-Free.csv"), index=False)

    print(f"Wrote Simulation_Tc_all / _RE / _RE-Free (+ Simulated_Tc) to {out_dir}")


if __name__ == "__main__":
    main()
