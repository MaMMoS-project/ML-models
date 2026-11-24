"""Create the merged Curie-temperature training dataset from the raw data sources.

Stage 0 of the pipeline. It aggregates experimental and simulated Curie temperatures
for magnetic compounds from six raw sources (in ``data/raw/``) into a single table,
``data/merged_curie_temp.csv`` (plus ``_RE`` / ``_RE-free`` subsets), which
``src/augment_data.py`` consumes.

Output schema (plain CSV):
    composition          pymatgen reduced formula (str)
    Tc_sim               simulated Curie temperature [K]
    Tc_exp               experimental Curie temperature [K]
    contains_rare_earth  bool: composition contains a rare-earth element (Sc, Y, La..Lu)
    use_for_emb          bool: composition is a clean fixed formula (safe to embed)

Raw sources and their columns:
    theory sources (-> Tc_sim):
        m-tcsum_nur_new.csv       'T_C/theo [K]'                       (DFT v2)
        combinded_tables.csv/.xlsx 'T_C/theo [K]'                      (combined / RE-free)
        sd_tc_data.csv            'Tc_sim'                             (spin dynamics)
        MagneticMaterials_All.csv 'Curie' where Experimental==False    (NEMAD)
    measurement sources (-> Tc_exp):
        m-tcsum_nur_new.csv       'T_C_exp_[K]'
        combinded_tables.csv/.xlsx 'T_C_exp [K]'
        DS1+DS2.csv               'TC'
        literature_values_prepared.csv 'Tc'
        MagneticMaterials_All.csv 'Curie' where Experimental==True

Deduplication:
    Compositions are canonicalised to their pymatgen REDUCED FORMULA (canonical_key), so
    spelling / ordering / subscript / stoichiometric-multiple variants of one compound
    (CoFe2O4 == Fe2CoO4, Fe2O3 == Fe4O6) pool into one row. For each compound ALL
    simulated values of every source are reduced with a SINGLE median, likewise all
    experimental values (no per-source pre-averaging, no median of medians).
    Unparseable strings fall back to the cleaned string (kept, flagged use_for_emb=False),
    since the delta-learning pipeline still uses them for their Tc_sim baseline.

Curation (exp/sim classification):
(a) NEMAD rows with ``Experimental == NaN`` (unknown provenance) are DROPPED. Only
    ``Experimental == True`` -> experimental and ``== False`` -> simulated. (An earlier
    version treated every non-True row as simulated, which put 869 values of unknown
    provenance into the simulated pool.)

(b) For RE-FREE compounds the experimental-vs-simulated decision uses the curated UU
    ``type`` audit (read from ``data/curated/``), applied PER VALUE:
      - a measurement-source value is always experimental;
      - a theory-source value stays simulated UNLESS the UU audit marks that compound's
        simulated entry as actually experimental (``classified_by == 'xlsx'`` in a
        ``_experimental`` curated file) -- then it moves to experimental;
      - a theory-source value whose compound is flagged WRONG / unusable
        (``_dropped_flagged_wrong.csv``) is dropped.
    This keeps genuine pairs (UU-confirmed theoretical value + a measurement) while
    merging cases where UU says the "simulation" was really a measurement. RE compounds
    always keep their native source flag (the UU audit covers RE-free compounds only).

Usage:
    python -m src.build_merged_tc      # writes data/merged_curie_temp.csv
"""

from __future__ import annotations

import argparse
import functools
import glob
import re
from pathlib import Path

import numpy as np
import pandas as pd
from pymatgen.core import Composition

HERE = Path(__file__).resolve().parent               # src/
OUT_DIR = HERE.parent / "data"                        # data/

KEY = "composition"
RARE_EARTHS = ["La", "Ce", "Pr", "Nd", "Pm", "Sm", "Eu", "Gd", "Tb",
               "Dy", "Ho", "Er", "Tm", "Yb", "Lu", "Sc", "Y"]
RARE_EARTH_SET = set(RARE_EARTHS)
_ELEM_TOKEN = re.compile(r"[A-Z][a-z]?")


def contains_rare_earth(formula: str) -> bool:
    """True if the composition contains a rare-earth element (Sc, Y, La..Lu).

    Uses a proper element parse rather than a raw substring test on the formula
    string.  A substring test misfires on annotated / messy compositions — e.g.
    the "Y" in the author name of "Fe2MnSi (Yoon and Booth, 1974)" was matched as
    yttrium, flagging a rare-earth-free Heusler alloy as RE.  For clean formulas
    the pymatgen parse is authoritative; for strings pymatgen cannot parse we fall
    back to extracting element-symbol tokens ([A-Z][a-z]?) and intersecting with
    the rare-earth set (which correctly reads "Yo" out of "Yoon", not "Y").
    """
    s = str(formula)
    try:
        elements = {str(e) for e in Composition(s).elements}
    except Exception:
        elements = set(_ELEM_TOKEN.findall(s))
    return bool(elements & RARE_EARTH_SET)

# Junk / placeholder tokens: a composition containing any of these is not a clean fixed
# formula and is flagged use_for_emb=False (carried over verbatim from the notebook).
_REMOVAL_TOKENS = sorted([
    ",", "%", "x", "+", "_", ")", "□", "Gr", "ln", "with", "vacancy", "Td", "_5", "_bal",
    "-", "-x", "0.473.5", "0.7–0.3", "0.7FeTiO3–0.3Fe2O3", "1-", "1-y", "5 nm nanocrystals",
    "5Fe2O3·9H2O", "53.5–19.5–27.0", "53.5Ni–19.5Fe–27.0Ga", "54.0Ni–19.0Fe–27.0Ga",
    "55.0Ni–18.0Fe–27.0Ga", "57", "600", "79", "@", "Ba2Co2Cl2(C2O4)3·4H2O", "BaFeO3−y",
    "Benzo", "Bismuth", "Bx", "Bulk", "B2O3 · Fe2O3 · 4CoO", "B2O3 · Fe2O3 · 4CuO",
    "B2O3 · Fe2O3 · 4MgO", "B2O3 · Fe2O3 · 4NiO", "Cx", "Cy", "DAE", "Emim", "Fc", "Febal",
    "Ferrihydrite", "Fe0.6Co0.4)0.75Si0.05B0.20)94Nb4Gd2",
    "Fe0.6Co0.4)0.75Si0.05B0.20)94Nb4Y2", "Fe0.6Co0.4)0.75Si0.05B0.20)95Nb4Gd1",
    "Pr0.6Sr0.35□0.05MnO3", "Fe0.6Co0.4)0.75Si0.05B0.20)95Nb4Mo1",
    "Fe0.6Co0.4)0.75Si0.05B0.20)95Nb4Y1", "Fe0.6Co0.4)0.75Si0.05B0.20)95Nb4Zr1",
    "Fe2O3(0.15)(70Bi2O320ZnO10PbO)0.85", "Fe2O3(0.20)(70Bi2O320ZnO10PbO)0.80",
    "Fe2O3(0.25)(70Bi2O320ZnO10PbO)0.75", "Hollow", "Hx", "Iron", "L10", "L12", "Nano",
    "Ndx", "Nx", "Ny", "O4–0.7", "Orthorhombic", "PbFe0.5S1.5)1.16NbS2", "Permalloy", "Pdx",
    "Prx", "Pure", "Pu0.34Y0.66Sb (x=0.34)", "R", "Solid", "Tt", "UH3)0.85Nb0.15", "Unknown",
    "Y3Fe5O12", "YFe1․5Co2․5B", "YbxFe4Sb12", "YIG", "alnico", "annealed at 590°", "at.%",
    "bcc", "bilayer", "cementite", "chemically disordered", "cmdp", "co-doped", "cryst.",
    "defective", "diffused", "doped", "en", "ferri", "fcc", "hcp", "in", "meta",
    "nanoparticles", "oxidized", "p.", "pct", "phase", "ppm", "pz", "sarcopside", "sx",
    "under pressure", "with 10 at%", "with 8 at%", "x=0.1", "x=0.25", "≈7", "β", "βUSe2",
    "α", "δ", "η", "λ", "⋅", "•", "•2", "․", "ₓ", "ᵧ", "−x", "−y", "–", "~0.9", ")0.75)94",
    ")96", "(1-x)BiFeO3-xPb(Mg1/3Nb2/3)O3 (x=0.1)", "(0.85)YMnO3/0.15ZnFe2O4",
    "(0.90)YMnO3/0.10ZnFe2O4", "(0.95)YMnO3/0.05ZnFe2O4", "(CH3)3NH]", "(Fe1−yPdy)", "(ND4)",
    "(NH4)", "(TCNE]", "(U1−xTbx)", "(Y1−xUx)", "(x=0.005)", "/", ":", "[TCNE]", "[(CH3)3NH]",
    "·", "·  · 4", "·11.5", "·2", "·6.6",
])


_SUBSCRIPT_MAP = str.maketrans("₀₁₂₃₄₅₆₇₈₉", "0123456789")


@functools.lru_cache(maxsize=None)
def canonical_key(formula: str) -> str:
    """Canonical composition key for deduplication.

    Normalises subscript digits, strips whitespace, then returns the pymatgen reduced
    formula so different spellings / element orderings / subscript / stoichiometric-multiple
    variants of ONE compound pool together (CoFe2O4 == Fe2CoO4, Fe2O3 == Fe4O6, H4O2 == H2O).
    Falls back to the cleaned string when pymatgen cannot parse it, so dirty formulas
    (flagged use_for_emb=False downstream) are PRESERVED, not dropped — unlike the
    compound-to-* projects, this delta-learning pipeline still uses non-embeddable rows for
    their Tc_sim baseline.
    """
    s = str(formula).translate(_SUBSCRIPT_MAP).strip()
    try:
        return Composition(s).reduced_formula
    except Exception:
        return s


def _nemad_numeric(series):
    """Parse the NEMAD 'Curie' column: strip ' K', extract the leading number,
    treat negatives as missing."""
    s = series.astype(str).str.replace(" K", "", regex=False)
    v = pd.to_numeric(s.str.extract(r"([-]?\d+\.?\d*)")[0], errors="coerce")
    v[v < 0] = np.nan
    return v


RAW_DIR = OUT_DIR / "raw"          # raw sources now live in data/raw/
CURATED_DIR = OUT_DIR / "curated"  # UU-curated exp/sim split files


def _find(name: str, raw_dir: Path) -> Path:
    """Locate a raw source file in data/raw/ (preferred) or data/ (fallback)."""
    for cand in (raw_dir / name, OUT_DIR / name):
        if cand.exists():
            return cand
    raise FileNotFoundError(f"raw source {name!r} not found in {raw_dir} or {OUT_DIR}")


def build_re_free_override(curated_dir: Path = CURATED_DIR):
    """Return (override, dropped) for RE-free compounds, read from data/curated/.

    override : {reduced_formula -> 'experimental'|'simulated'}  (UU 'xlsx' decisions)
    dropped  : set(reduced_formula)                              (flagged wrong, not overridden)

    The curated split file a row sits in gives its FINAL pool; ``classified_by ==
    'xlsx'`` marks the rows the UU type audit reclassified/confirmed. All xlsx rows of
    one compound share the same final pool (03 collapses to a single decision per
    compound, preferring measured), so reading the file membership recovers the map.
    """
    # Key on canonical_key(composition) — NOT the precomputed reduced_formula column — so
    # the override map matches the build's own canonicalisation under ANY pymatgen version
    # (the build re-canonicalises raw compositions the same way). This makes the curated
    # build reproducible outside the pinned env (e.g. the HPC training venv).
    override: dict[str, str] = {}
    for f in glob.glob(str(curated_dir / "*_experimental.csv")) + \
             glob.glob(str(curated_dir / "*_simulated.csv")):
        pool = "experimental" if f.endswith("_experimental.csv") else "simulated"
        df = pd.read_csv(f)
        xlsx = df[df["classified_by"] == "xlsx"]
        for comp in xlsx["composition"].dropna().astype(str):
            override[canonical_key(comp)] = pool  # consistent across a compound's xlsx rows
    dropped_path = curated_dir / "_dropped_flagged_wrong.csv"
    dropped: set[str] = set()
    if dropped_path.exists():
        dd = pd.read_csv(dropped_path)
        dropped = {canonical_key(str(x)) for x in dd["composition"].dropna()} - set(override)
    return override, dropped


def _rows(comp, values, raw_flag):
    """Yield (reduced_formula, value, raw_flag) for numeric values (NaN dropped)."""
    v = pd.to_numeric(values, errors="coerce")
    comp = pd.Series(list(comp)).astype(str).reset_index(drop=True)
    v = pd.Series(list(v)).reset_index(drop=True)
    keep = v.notna()
    rf = comp[keep].map(canonical_key).to_numpy()
    val = v[keep].to_numpy()
    return list(zip(rf, val, [raw_flag] * len(val)))


def _read_combinded(raw_dir: Path):
    """Read the combined table, preferring a pre-converted CSV over the .xlsx.

    The .xlsx needs the optional ``openpyxl`` dependency, which is not present in
    every environment (e.g. the HPC training venv). A ``combinded_tables.csv`` written
    once from the .xlsx (identical in the columns this build uses: System, T_C/theo [K],
    T_C_exp [K]) lets the pipeline run without openpyxl. Falls back to the .xlsx."""
    for cand in (raw_dir / "combinded_tables.csv", OUT_DIR / "combinded_tables.csv"):
        if cand.exists():
            return pd.read_csv(cand)
    return pd.read_excel(_find("combinded_tables.xlsx", raw_dir))


def load_rows(raw_dir: Path = RAW_DIR):
    """Return a list of (reduced_formula, value, raw_flag) across all raw sources.

    NEMAD Experimental==NaN rows are excluded (modification (a))."""
    dftv2 = pd.read_csv(_find("m-tcsum_nur_new.csv", raw_dir))
    comb = _read_combinded(raw_dir)
    spin = pd.read_csv(_find("sd_tc_data.csv", raw_dir))
    ds12 = pd.read_csv(_find("DS1+DS2.csv", raw_dir))
    lit = pd.read_csv(_find("literature_values_prepared.csv", raw_dir))
    nem = pd.read_csv(_find("MagneticMaterials_All.csv", raw_dir))

    nem_tc = _nemad_numeric(nem["Curie"])
    is_T = nem["Experimental"] == True   # noqa: E712
    is_F = nem["Experimental"] == False  # noqa: E712  (NaN is neither -> dropped)

    rows = []
    # simulated-flagged raw values
    rows += _rows(dftv2["System"], dftv2["T_C/theo [K]"], "simulated")
    rows += _rows(comb["System"], comb["T_C/theo [K]"], "simulated")
    rows += _rows(spin[KEY], spin["Tc_sim"], "simulated")
    rows += _rows(nem.loc[is_F, "Material_Name"], nem_tc[is_F], "simulated")
    # experimental-flagged raw values
    rows += _rows(dftv2["System"], dftv2["T_C_exp_[K]"], "experimental")
    rows += _rows(comb["System"], comb["T_C_exp [K]"], "experimental")
    rows += _rows(ds12["Name"], ds12["TC"], "experimental")
    rows += _rows(lit[KEY], lit["Tc"], "experimental")
    rows += _rows(nem.loc[is_T, "Material_Name"], nem_tc[is_T], "experimental")
    return rows


def build_merged_tc(raw_dir: Path = RAW_DIR,
                            curated_dir: Path = CURATED_DIR,
                            out_path: Path | None = None) -> pd.DataFrame:
    raw_dir = Path(raw_dir)
    curated_dir = Path(curated_dir)
    out_path = Path(out_path) if out_path else OUT_DIR / "merged_curie_temp.csv"

    override, dropped = build_re_free_override(curated_dir)
    rows = load_rows(raw_dir)

    # Apply modification (b) PER VALUE: measurement-source values are always
    # experimental; theory-source values stay simulated unless the UU audit flips that
    # RE-free compound's simulated entry to experimental (or flags it wrong -> drop).
    sim_vals: dict[str, list] = {}
    exp_vals: dict[str, list] = {}
    n_drop = n_override = 0
    for rf, val, raw_flag in rows:
        re_free = not contains_rare_earth(rf)
        if raw_flag == "experimental":            # measurement source -> always exp
            final = "experimental"
        else:                                      # theory source
            final = "simulated"
            if re_free and rf in dropped:
                n_drop += 1
                continue
            if re_free and override.get(rf) == "experimental":
                final = "experimental"             # UU: this "simulation" is really a measurement
                n_override += 1
        (sim_vals if final == "simulated" else exp_vals).setdefault(rf, []).append(val)

    keys = sorted(set(sim_vals) | set(exp_vals))
    merged = pd.DataFrame({KEY: keys})
    merged["Tc_sim"] = merged[KEY].map(lambda k: float(np.median(sim_vals[k])) if k in sim_vals else np.nan)
    merged["Tc_exp"] = merged[KEY].map(lambda k: float(np.median(exp_vals[k])) if k in exp_vals else np.nan)
    merged["contains_rare_earth"] = merged[KEY].apply(contains_rare_earth)
    pattern = "|".join(map(re.escape, _REMOVAL_TOKENS))
    merged["use_for_emb"] = ~merged[KEY].str.contains(pattern, regex=True)
    merged = merged[[KEY, "Tc_sim", "Tc_exp", "contains_rare_earth", "use_for_emb"]]

    out_path.parent.mkdir(parents=True, exist_ok=True)
    merged.to_csv(out_path, index=False)
    re_mask = merged["contains_rare_earth"]
    merged[re_mask].to_csv(out_path.with_name(f"{out_path.stem}_RE{out_path.suffix}"), index=False)
    merged[~re_mask].to_csv(out_path.with_name(f"{out_path.stem}_RE-free{out_path.suffix}"), index=False)

    both = merged["Tc_sim"].notna() & merged["Tc_exp"].notna()
    print(f"Wrote {out_path}  ({len(merged)} rows)")
    print(f"  RE-free override applied to rows: reclassified {n_override}, dropped {n_drop}")
    print(f"  Tc_sim values : {int(merged['Tc_sim'].notna().sum())}")
    print(f"  Tc_exp values : {int(merged['Tc_exp'].notna().sum())}")
    print(f"  pairs (both)  : {int(both.sum())}")
    print(f"    RE pairs    : {int((both & re_mask).sum())}")
    print(f"    RE-free pairs: {int((both & ~re_mask).sum())}")
    print(f"  RE / RE-free  : {int(re_mask.sum())} / {int((~re_mask).sum())}")
    print(f"  use_for_emb   : {int(merged['use_for_emb'].sum())}")
    return merged


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--raw-dir", default=str(RAW_DIR))
    p.add_argument("--curated-dir", default=str(CURATED_DIR))
    p.add_argument("--out", default=None)
    args = p.parse_args()
    build_merged_tc(Path(args.raw_dir), Path(args.curated_dir),
                            Path(args.out) if args.out else None)


if __name__ == "__main__":
    main()
