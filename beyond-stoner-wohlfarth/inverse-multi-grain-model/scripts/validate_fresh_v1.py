#!/usr/bin/env python3
"""
Validate the INVERSE multigrain model (Ms, A, K1  FROM  Hc, Mr, BHmax) on FRESH data.

The models are trained on the multigrain dataset
(data/multigrain_cube_80nm_8grains_fused.csv). This script uses the single-grain
data/magnetic_materials.csv (~1,497 points) as an external set.

CAVEAT: magnetic_materials.csv is SINGLE-GRAIN data, while these models are MULTIGRAIN, so
this is a CROSS-DOMAIN test (the intrinsic<->extrinsic relation differs between the two
physical systems) -- disagreement is expected and is NOT a model defect. For an
in-distribution generalisation estimate use scripts/validate_holdout.py instead.

It runs the deployed inverse pipeline from scripts/load_onnx_models.py
    hard/soft classifier (routes from Hc, Mr, BHmax) -> per-class regressor
    (inputs log1p-transformed) -> expm1 -> (Ms, A, K1)
then reports per-target statistics and writes a parity plot.

Outputs (in ./validation_v1/):
    parity.png   predicted vs. true Ms / A / K1, coloured by soft/hard class
    stats.csv    per-target R2 (linear & log), MAE, RMSE, median relative error
"""
import sys
from pathlib import Path
import numpy as np
import pandas as pd
import onnxruntime as ort
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.metrics import r2_score, mean_absolute_error, mean_squared_error

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))          # so `import load_onnx_models` works either way
import load_onnx_models as lom          # reuse the real deployed inverse pipeline
ROOT = HERE.parent
OUT = ROOT / "validation_v1"
OUT.mkdir(exist_ok=True)

# Training data (for the extrapolation / training-volume bounds, on the INPUT columns).
TRAINING_DATA = ROOT / "data" / "multigrain_cube_80nm_8grains_fused.csv"
TARGETS = ["Ms", "A", "K"]                       # predicted-target order (matches lom output)
TRUE_COL = {"Ms": "Ms", "A": "A", "K": "K1"}     # predicted key -> truth column in the CSV
UNITS = {"Ms": "A/m", "A": "J/m", "K": "J/m³"}
INPUTS = ["Hc", "Mr", "BHmax"]                    # the three extrinsic inputs
CLASS_STYLE = {"soft": ("#E69F00", "^"), "hard": ("#0072B2", "o")}
INK, MUTED = "#222222", "#888888"


def load_mammos_csv(path):
    """Read a MaMMoS-format CSV (skip the metadata header; v1 'Ms,...' or v3 'sample_id,...')."""
    lines = open(path).readlines()
    hdr = next(i for i, l in enumerate(lines) if l.startswith("Ms") or l.startswith("sample_id,"))
    return pd.read_csv(path, skiprows=hdr)


def training_bounds():
    """Per-input (min, max) of Hc, Mr, BHmax over the training data."""
    df = load_mammos_csv(TRAINING_DATA)
    return {c: (float(df[c].min()), float(df[c].max())) for c in INPUTS}


def in_training_volume(df, bounds):
    ok = np.ones(len(df), dtype=bool)
    for c in INPUTS:
        lo, hi = bounds[c]
        ok &= (df[c].values >= lo) & (df[c].values <= hi)
    return ok


def predict_batch(Hc, Mr, BHmax):
    """Vectorised inverse prediction. Returns pred[N,3] (Ms, A, K1) and classes[N]."""
    Hc, Mr, BHmax = (np.asarray(v, float) for v in (Hc, Mr, BHmax))
    X = np.column_stack([Hc, Mr, BHmax]).astype(np.float32)
    cls = np.asarray(lom.classify_magnetic_material(Hc, Mr, BHmax)).ravel()
    pred = np.full((len(Hc), 3), np.nan, np.float32)
    Xlog = np.log1p(X)
    for c in ("soft", "hard"):
        m = cls == c
        if m.any():
            sess = ort.InferenceSession(str(lom.MODELS[c]), lom._SESSION_OPTIONS)
            ylog = sess.run(None, {sess.get_inputs()[0].name: Xlog[m]})[0]
            pred[m] = np.expm1(ylog)
    return pred, cls


def target_stats(y_true, y_pred):
    m = np.isfinite(y_true) & np.isfinite(y_pred) & (y_true > 0) & (y_pred > 0)
    yt, yp = y_true[m], y_pred[m]
    return dict(
        N=int(m.sum()),
        R2=r2_score(yt, yp),
        R2_log=r2_score(np.log1p(yt), np.log1p(yp)),
        MAE=mean_absolute_error(yt, yp),
        RMSE=np.sqrt(mean_squared_error(yt, yp)),
        MedRelErr=float(np.median(np.abs(yp - yt) / np.abs(yt))),
    )


def parity_plot(df, pred, use, cls, misclass, path):
    fig, axes = plt.subplots(1, 3, figsize=(13.5, 4.6))
    for i, (t, ax) in enumerate(zip(TARGETS, axes)):
        yt_all, yp_all = df[TRUE_COL[t]].values, pred[:, i]
        base = use & np.isfinite(yp_all) & (yt_all > 0) & (yp_all > 0)
        allv = np.concatenate([yt_all[base], yp_all[base]]); allv = allv[allv > 0]
        lo, hi = np.percentile(allv, 1) / 1.5, allv.max() * 1.5
        ax.plot([lo, hi], [lo, hi], "--", color=MUTED, lw=1.2, zorder=1)
        ax.set_xlim(lo, hi); ax.set_ylim(lo, hi)
        for c in ("hard", "soft"):
            m = base & (cls == c)
            color, marker = CLASS_STYLE[c]
            ax.scatter(yt_all[m], yp_all[m], s=14, c=color, marker=marker,
                       alpha=0.5, linewidths=0, label=c, zorder=2)
        mm = base & misclass
        ax.scatter(yt_all[mm], yp_all[mm], s=46, facecolors="none",
                   edgecolors="#d62728", linewidths=1.3, marker="o", zorder=3,
                   label="wrong model (classifier error)")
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
    fig.suptitle("Inverse multigrain model validated on fresh single-grain data "
                 "(magnetic_materials.csv): Ms, A, K1 from Hc, Mr, (BH)max  [CROSS-DOMAIN]",
                 fontsize=12, color=INK)
    fig.tight_layout(rect=[0, 0, 1, 0.95])
    fig.savefig(path, dpi=140, bbox_inches="tight")
    print(f"  wrote {path}")


def main():
    df = load_mammos_csv(ROOT / "data" / "magnetic_materials.csv")
    Hc, Mr, BHmax = df["Hc"].values, df["Mr"].values, df["BHmax"].values
    pred, cls = predict_batch(Hc, Mr, BHmax)
    in_vol = in_training_volume(df, training_bounds())
    use = in_vol

    # Ground-truth hard/soft class from the TRUE Mr/Ms (threshold_clustering: >0.4 = hard)
    ratio = np.divide(df["Mr"].values, df["Ms"].values,
                      out=np.zeros(len(df)), where=df["Ms"].values != 0)
    true_cls = np.where(ratio > 0.4, "hard", "soft")
    misclass = cls != true_cls

    n = len(df)
    print(f"Fresh single-grain points (magnetic_materials.csv): {n}   [CROSS-DOMAIN test]")
    print(f"  outside multigrain training volume (excluded): {int((~in_vol).sum())}")
    print(f"  used for validation                           : {int(use.sum())}")
    print(f"  class split (used): soft={int((use & (cls=='soft')).sum())}  "
          f"hard={int((use & (cls=='hard')).sum())}")

    rows = []
    for i, t in enumerate(TARGETS):
        s = {"target": f"{t} ({UNITS[t]})", **target_stats(df[TRUE_COL[t]].values[use], pred[use, i])}
        rows.append(s)
    tbl = pd.DataFrame(rows)[["target", "N", "R2", "R2_log", "MAE", "RMSE", "MedRelErr"]]
    tbl.to_csv(OUT / "stats.csv", index=False)
    print("\n=== per-target validation statistics (fresh, in-volume data) ===")
    with pd.option_context("display.float_format", lambda x: f"{x:.4g}"):
        print(tbl.to_string(index=False))

    # hard/soft classifier routing check
    n_used = int(use.sum())
    mis = use & misclass
    n_mis = int(mis.sum())
    soft_as_hard = int((use & (true_cls == "soft") & (cls == "hard")).sum())
    hard_as_soft = int((use & (true_cls == "hard") & (cls == "soft")).sum())
    acc = 100.0 * (1 - n_mis / n_used) if n_used else float("nan")
    pd.DataFrame([{"used": n_used, "misclassified": n_mis, "accuracy_pct": round(acc, 2),
                   "soft_routed_to_hard": soft_as_hard, "hard_routed_to_soft": hard_as_soft}]
                 ).to_csv(OUT / "classifier_routing.csv", index=False)
    print("\n=== hard/soft classifier routing check (truth: Mr/Ms > 0.4 = hard) ===")
    print(f"  used points                       : {n_used}")
    print(f"  classifier accuracy on fresh data : {acc:.1f}%")
    print(f"  misrouted (wrong regressor used)  : {n_mis} ({100*n_mis/n_used:.1f}%)")

    parity_plot(df, pred, use, cls, misclass, OUT / "parity.png")


if __name__ == "__main__":
    main()
