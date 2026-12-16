#!/usr/bin/env python3
"""Held-out multi-grain validation (a fair, in-distribution generalisation check).

Splits data/multigrain_cube_80nm_8grains_fused.csv into a HELD-IN (train) and a
DISJOINT HELD-OUT set, RETRAINS the deployed pipeline (supervised hard/soft
classifier + per-cluster random-forest regressors) on the held-in set ONLY, then
validates on the held-out set and reports PHYSICAL-unit statistics plus a parity plot.

By default the retrain REUSES the original run's per-split best hyper-parameters
(from results/overall_results.json) so the held-out models match the deployed
configuration; pass --research to instead re-run the full grid search on the held-in set.

Why not just reuse the trained models on a data slice?  The deployed models were fit on
all 12,012 points, so no slice of that file is truly held out.  Here the models never
see the held-out points, so this is a genuine generalisation estimate -- the multigrain
analogue of validate_fresh_v1.py (which uses the single-grain magnetic_materials.csv and
is therefore a cross-DOMAIN test, not an in-distribution one).

Outputs (in ./validation_holdout/ by default):
    data/heldin.csv, data/heldout.csv   the split (disjoint rows / (Ms,A,K1) points)
    plots/                               classifiers + analysis fitted on the held-in set
    results/                             RF models retrained on the held-in set
    stats.csv                            per-target R2 (physical & log), MAE, RMSE, med rel err
    parity.png                           predicted vs. true, coloured by soft/hard class

Usage:
    python -m scripts.validate_holdout [--frac 0.2] [--seed 42] [--outdir validation_holdout]
"""
import argparse
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import yaml
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.metrics import r2_score, mean_absolute_error, mean_squared_error

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT))   # scripts.* / src.*
sys.path.insert(0, str(HERE))   # load_onnx_models

TARGETS = ["Hc", "Mr", "BHmax"]
UNITS = {"Hc": "A/m", "Mr": "A/m", "BHmax": "J/m³"}
CLASS_STYLE = {"soft": ("#E69F00", "^"), "hard": ("#0072B2", "o")}
INK, MUTED = "#222222", "#888888"
LABEL_REL_ERR = 0.01   # ~1% simulation error on the targets (noise floor on the truth)


def _header_offset(path):
    """Line index of the column-name row in a MaMMoS CSV (handles the v3 'sample_id,' header)."""
    lines = open(path).readlines()
    return next(i for i, l in enumerate(lines) if l.startswith("sample_id,") or l.startswith("Ms,"))


def load_mammos_df(path):
    return pd.read_csv(path, skiprows=_header_offset(path))


def load_fixed_best_params(orig_results, model="random_forest"):
    """Map internal dataset_name -> best_params from a prior overall_results.json.

    Lets the held-out retrain reproduce the originally-selected hyper-parameters per split
    (keys 'LogTransformation_all' / '_cluster0' / '_cluster1') instead of re-searching the grid.
    """
    import json
    d = json.load(open(orig_results))
    fixed = {}
    for split in ("all", "cluster0", "cluster1"):
        node = d.get(model, {}).get(split, {})
        key = next((k for k in node if k.startswith("LogTransformation")), None)
        if key and isinstance(node[key], dict) and node[key].get("best_params"):
            fixed[f"LogTransformation_{split}"] = node[key]["best_params"]
    return fixed


def split_csv(src, heldin, heldout, frac, seed):
    """Random disjoint row split, preserving the full MaMMoS header block in both files."""
    lines = open(src).readlines()
    hdr = _header_offset(src)
    header, data = lines[:hdr + 1], lines[hdr + 1:]
    rng = np.random.RandomState(seed)
    out_idx = set(rng.permutation(len(data))[:int(round(frac * len(data)))].tolist())
    heldin.parent.mkdir(parents=True, exist_ok=True)
    with open(heldin, "w") as fi, open(heldout, "w") as fo:
        fi.writelines(header)
        fo.writelines(header)
        for i, row in enumerate(data):
            (fo if i in out_idx else fi).write(row)
    return len(data) - len(out_idx), len(out_idx)


def target_stats(y_true, y_pred):
    m = np.isfinite(y_true) & np.isfinite(y_pred) & (y_true > 0) & (y_pred > 0)
    yt, yp = y_true[m], y_pred[m]
    return dict(
        N=int(m.sum()),
        R2=r2_score(yt, yp),                                  # PHYSICAL units
        R2_log=r2_score(np.log1p(yt), np.log1p(yp)),          # log space (comparable to training)
        MAE=mean_absolute_error(yt, yp),
        RMSE=float(np.sqrt(mean_squared_error(yt, yp))),
        MedRelErr=float(np.median(np.abs(yp - yt) / np.abs(yt))),
    )


def parity_plot(df, pred, use, cls, path, frac):
    fig, axes = plt.subplots(1, 3, figsize=(13.5, 4.6))
    for i, (t, ax) in enumerate(zip(TARGETS, axes)):
        yt_all, yp_all = df[t].values, pred[:, i]
        base = use & np.isfinite(yp_all) & (yt_all > 0) & (yp_all > 0)
        allv = np.concatenate([yt_all[base], yp_all[base]]); allv = allv[allv > 0]
        lo, hi = np.percentile(allv, 1) / 1.5, allv.max() * 1.5
        ax.plot([lo, hi], [lo, hi], "--", color=MUTED, lw=1.2, zorder=1)
        xs = np.array([lo, hi])
        ax.fill_between(xs, xs * (1 - LABEL_REL_ERR), xs * (1 + LABEL_REL_ERR),
                        color=MUTED, alpha=0.25, lw=0, zorder=1,
                        label="±1% sim. floor" if i == 0 else None)
        ax.set_xlim(lo, hi); ax.set_ylim(lo, hi)
        for c in ("hard", "soft"):
            m = base & (cls == c)
            color, marker = CLASS_STYLE[c]
            ax.scatter(yt_all[m], yp_all[m], s=14, c=color, marker=marker,
                       alpha=0.5, linewidths=0, label=c, zorder=2)
        ax.set_xscale("log"); ax.set_yscale("log")
        ax.set_xlabel(f"true {t}  [{UNITS[t]}]", color=INK)
        ax.set_ylabel(f"predicted {t}  [{UNITS[t]}]", color=INK)
        s = target_stats(yt_all[use], yp_all[use])
        ax.set_title(f"{t}", color=INK, fontsize=12)
        ax.text(0.04, 0.96, f"$R^2$={s['R2']:.3f}\n$R^2_{{log}}$={s['R2_log']:.3f}\n"
                f"med|rel|={100*s['MedRelErr']:.1f}%",
                transform=ax.transAxes, va="top", ha="left", fontsize=9, color=INK,
                bbox=dict(boxstyle="round,pad=0.3", fc="white", ec=MUTED, alpha=0.85))
        ax.grid(True, which="major", color="#e6e6e6", lw=0.6, zorder=0)
        ax.tick_params(colors=INK)
    axes[0].legend(frameon=False, loc="lower right", fontsize=8)
    fig.suptitle(f"Multigrain surrogate validated on a held-out {int(frac*100)}% split "
                 "(retrained on the held-in set; 0 % overlap)", fontsize=12, color=INK)
    fig.tight_layout(rect=[0, 0, 1, 0.95])
    fig.savefig(path, dpi=140, bbox_inches="tight")
    print(f"  wrote {path}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--frac", type=float, default=0.2, help="held-out fraction (default 0.2)")
    ap.add_argument("--seed", type=int, default=42, help="split RNG seed (default 42)")
    ap.add_argument("--outdir", default=str(ROOT / "validation_holdout"))
    ap.add_argument("--base-config", default=str(ROOT / "config" / "ml_config_test.yaml"))
    ap.add_argument("--orig-results", default=str(ROOT / "results" / "overall_results.json"),
                    help="prior run whose per-split best params the held-out retrain reuses")
    ap.add_argument("--research", action="store_true",
                    help="re-run the full hyper-parameter grid search on the held-in set "
                         "instead of reusing the original best params (default: reuse)")
    ap.add_argument("--skip-retrain", action="store_true",
                    help="reuse an existing held-in retrain in --outdir (skip split/analyze/train)")
    a = ap.parse_args()

    out = Path(a.outdir)
    (out / "data").mkdir(parents=True, exist_ok=True)
    (out / "plots").mkdir(parents=True, exist_ok=True)
    src = ROOT / "data" / "multigrain_cube_80nm_8grains_fused.csv"
    heldin, heldout = out / "data" / "heldin.csv", out / "data" / "heldout.csv"

    if not a.skip_retrain:
        # 1) disjoint split
        n_in, n_out = split_csv(src, heldin, heldout, a.frac, a.seed)
        print(f"Split: held-in={n_in}  held-out={n_out}  (seed={a.seed}, frac={a.frac})\n")

        # 2) analyze the held-in set -> classifiers (hard/soft, valid-inputs) into out/plots
        from scripts.analyze_magnetic_data import analyze_magnetic_data
        print("=== Analyzing held-in set (fits classifiers) ===")
        analyze_magnetic_data(data_path=str(heldin), plots_dir=str(out / "plots"))

        # 3) retrain the RF regressors on the held-in set -> out/results
        cfg = yaml.safe_load(open(a.base_config))
        cfg["data"]["input_file"] = str(heldin)
        cfg["data"]["results_dir"] = str(out / "results")
        for m in cfg["models"]:                       # RF only (deployed regressor; fast, no GP/NN)
            cfg["models"][m]["enabled"] = (m == "random_forest")
        cfg.setdefault("validation", {})["repeated_cv"] = False   # not needed for the held-out check
        cfg["validation"]["routing_eval"] = False                 # (it would read the deployed plots/)

        # Reuse the ORIGINAL run's per-split best hyper-parameters (so the held-out models match
        # the deployed configuration) instead of re-searching the grid. --research opts out.
        if not a.research:
            fixed = load_fixed_best_params(a.orig_results, "random_forest")
            if fixed:
                cfg["models"]["random_forest"]["fixed_best_params"] = fixed
                print(f"Reusing original RF best params from {a.orig_results}:")
                for k, v in fixed.items():
                    print(f"    {k}: {v}")
            else:
                print(f"WARNING: no best_params in {a.orig_results}; re-searching the RF grid instead.")
        tmpcfg = out / "heldin_config.yaml"
        yaml.safe_dump(cfg, open(tmpcfg, "w"))
        print("\n=== Retraining RF regressors on the held-in set ===")
        subprocess.run([sys.executable, "-m", "scripts.train_model", "--config", str(tmpcfg)],
                       cwd=str(ROOT), check=True)

    # 4) validate on the held-out set with the retrained models (deployed inference pipeline)
    import load_onnx_models as lom
    lom.MODELS = {"soft": out / "results" / "models" / "LogTransformation_cluster0" / "random_forest.onnx",
                  "hard": out / "results" / "models" / "LogTransformation_cluster1" / "random_forest.onnx"}
    lom.HARDSOFT_CLASSIFIER_MODEL = out / "plots" / "supervised_hardsoft_clustering_pipeline.onnx"
    vi = out / "plots" / "supervised_valid-invalid-inputs_clustering_pipeline.onnx"
    lom.VALIDATE_INPUTS_CLASSIFIER_MODEL = vi
    lom.TRAINING_DATA = heldin
    lom._BOUNDS_CACHE = None
    for f in (lom.MODELS["soft"], lom.MODELS["hard"], lom.HARDSOFT_CLASSIFIER_MODEL):
        if not Path(f).exists():
            sys.exit(f"ERROR: expected model artefact missing: {f}\n(run without --skip-retrain)")

    df = load_mammos_df(heldout)
    Ms, A, K = df["Ms"].values, df["A"].values, df["K1"].values
    X = np.column_stack([Ms, A, K]).astype(np.float32)
    _, p_hard = lom._run_hardsoft_classifier(X)
    cls = np.where(p_hard >= 0.5, "hard", "soft")
    Xlog = np.log1p(X)
    y_soft = np.expm1(lom._run_regressor("soft", Xlog))
    y_hard = np.expm1(lom._run_regressor("hard", Xlog))
    w = p_hard[:, None]
    pred = (1.0 - w) * y_soft + w * y_hard                 # soft routing (deployed default)
    pred_hard = np.where((cls == "hard")[:, None], y_hard, y_soft)   # hard 0/1 routing

    in_vol = np.asarray(lom.check_in_training_volume(Ms, A, K, warn=False)).ravel()
    valid = (np.asarray(lom.validate_input(Ms, A, K)).ravel() == "valid") if vi.exists() \
        else np.ones(len(Ms), bool)
    use = valid & in_vol

    print(f"\nHeld-out points: {len(df)}")
    print(f"  flagged invalid by validate-inputs : {int((~valid).sum())}")
    print(f"  outside held-in training volume     : {int((~in_vol).sum())}")
    print(f"  used for validation                 : {int(use.sum())}")
    print(f"  class split (used): soft={int((use & (cls=='soft')).sum())}  "
          f"hard={int((use & (cls=='hard')).sum())}")

    rows = []
    for i, t in enumerate(TARGETS):
        rows.append({"target": f"{t} ({UNITS[t]})", **target_stats(df[t].values[use], pred[use, i])})
    tbl = pd.DataFrame(rows)[["target", "N", "R2", "R2_log", "MAE", "RMSE", "MedRelErr"]]
    tbl.to_csv(out / "stats.csv", index=False)
    print("\n=== per-target held-out validation statistics (PHYSICAL units) ===")
    with pd.option_context("display.float_format", lambda x: f"{x:.4g}"):
        print(tbl.to_string(index=False))
    floor = 100 * LABEL_REL_ERR
    for r in rows:
        med = 100 * r["MedRelErr"]
        print(f"    {r['target']:<16} med|rel|={med:5.1f}%   "
              f"[{'NOISE-LIMITED' if med <= floor else 'above floor'}]")

    # routing: classifier accuracy vs. the true Mr/Ms>0.4 class, and soft vs hard routing
    ratio = np.divide(df["Mr"].values, df["Ms"].values,
                      out=np.zeros(len(df)), where=df["Ms"].values != 0)
    true_cls = np.where(ratio > 0.4, "hard", "soft")
    mis = use & (cls != true_cls)
    nu = int(use.sum())
    print(f"\n=== hard/soft classifier on held-out data (truth: Mr/Ms > 0.4 = hard) ===")
    print(f"  accuracy = {100*(1 - mis.sum()/nu):.1f}%   misrouted = {int(mis.sum())} "
          f"(soft->hard {int((use&(true_cls=='soft')&(cls=='hard')).sum())}, "
          f"hard->soft {int((use&(true_cls=='hard')&(cls=='soft')).sum())})")
    print("=== routing comparison: per-target physical R^2 on used points ===")
    print(f"  {'target':<6}   hard-routing   soft-routing (deployed)")
    for i, t in enumerate(TARGETS):
        print(f"  {t:<6}   {target_stats(df[t].values[use], pred_hard[use, i])['R2']:11.3f}   "
              f"{target_stats(df[t].values[use], pred[use, i])['R2']:11.3f}")

    parity_plot(df, pred, use, cls, out / "parity.png", a.frac)
    print(f"\nWrote {out/'stats.csv'} and {out/'parity.png'}")


if __name__ == "__main__":
    main()
