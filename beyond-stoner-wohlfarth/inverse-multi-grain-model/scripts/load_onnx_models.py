"""Deployed INVERSE inference pipeline (ONNX).

Predicts the intrinsic properties (Ms, A, K1) FROM the extrinsic properties (Hc, Mr, BHmax):

    hard/soft classifier (routes from the raw extrinsic inputs) -> per-class regressor
    (features log1p-transformed) -> expm1 -> (Ms, A, K1)

This is the mirror of the forward pipeline. Because Ms and K1 are OUTPUTS here, the classifier
routes from the extrinsic inputs only (no quality-factor log_Q feature), and there is no
validate-inputs classifier / training-volume gate in this module (the fresh-data validation
reimplements the bounds on the extrinsic inputs itself).

The ~1% simulation error is treated as INPUT noise and propagated by Monte-Carlo (multiplicative
Gaussian draws of the inputs pushed back through the pipeline), reported as 16th/84th-percentile
Ms_lo/Ms_hi ... bands around each prediction.
"""
from pathlib import Path

import numpy as np
import onnxruntime as ort

BASE_DIR = Path(__file__).resolve().parent

# Inverse hard/soft classifier (trained on the extrinsic inputs Hc, Mr, BHmax).
HARDSOFT_CLASSIFIER_MODEL = BASE_DIR / "../plots/inverse_supervised_hardsoft_clustering_pipeline.onnx"
# Per-class INVERSE regressors: the designated best model per cluster (cluster0 = soft,
# cluster1 = hard), picked up by glob -- same convention as the inverse single-grain model.
MODELS = {
    "soft": next((BASE_DIR / "../results/best_model_cluster0").glob("*.onnx")),
    "hard": next((BASE_DIR / "../results/best_model_cluster1").glob("*.onnx")),
}

# ~1% simulation error -- here treated as noise on the extrinsic INPUTS (not the exact targets).
LABEL_REL_ERR = 0.01

_SESSION_OPTIONS = ort.SessionOptions()
_SESSION_OPTIONS.log_severity_level = 3


def _prepare_inputs(Hc, Mr, BHmax):
    """Prepare the extrinsic inputs as an ONNX-compatible (n_samples, 3) array [Hc, Mr, BHmax]."""
    Hc_arr = np.atleast_1d(Hc).astype(np.float32)
    Mr_arr = np.atleast_1d(Mr).astype(np.float32)
    BHmax_arr = np.atleast_1d(BHmax).astype(np.float32)

    if not (Hc_arr.shape == Mr_arr.shape == BHmax_arr.shape):
        raise ValueError(
            f"Input arrays must have the same shape. "
            f"Got Hc: {Hc_arr.shape}, Mr: {Mr_arr.shape}, BHmax: {BHmax_arr.shape}"
        )
    original_shape = Hc_arr.shape
    is_scalar = np.isscalar(Hc) and np.isscalar(Mr) and np.isscalar(BHmax)
    X = np.column_stack([Hc_arr.ravel(), Mr_arr.ravel(), BHmax_arr.ravel()]).astype(np.float32)
    return X, original_shape, is_scalar


def classify_magnetic_material(Hc, Mr, BHmax):
    """Classify a material as 'soft' or 'hard' from its extrinsic properties (Hc, Mr, BHmax)."""
    X, original_shape, is_scalar = _prepare_inputs(Hc, Mr, BHmax)
    session = ort.InferenceSession(str(HARDSOFT_CLASSIFIER_MODEL), _SESSION_OPTIONS)
    results = session.run(None, {session.get_inputs()[0].name: X})[0]
    labels = np.where(np.asarray(results).ravel() == 0, "soft", "hard")
    if is_scalar:
        return labels.item()
    return labels.reshape(original_shape)


def _run_regressor(cls, X_log):
    """Run the per-class inverse regressor (returns log1p-space [N,3] predictions of Ms,A,K1)."""
    session = ort.InferenceSession(str(MODELS[cls]), _SESSION_OPTIONS)
    return session.run(None, {session.get_inputs()[0].name: X_log})[0]


def _predict_raw(X):
    """classify -> per-class regressor -> expm1 on a raw (N,3) [Hc,Mr,BHmax] array.

    Returns (y[N,3] = Ms, A, K1 in linear space ; classes[N]). The classifier sees the RAW
    (non-log) extrinsic inputs; only the regressor sees log1p(X)."""
    Xf = np.asarray(X, np.float32)
    cs = ort.InferenceSession(str(HARDSOFT_CLASSIFIER_MODEL), _SESSION_OPTIONS)
    classes = np.where(np.asarray(cs.run(None, {cs.get_inputs()[0].name: Xf})[0]).ravel() == 0,
                       "soft", "hard")
    X_log = np.log1p(Xf)
    y_log = np.empty((Xf.shape[0], 3), dtype=np.float32)
    for cls in ("soft", "hard"):
        m = classes == cls
        if m.any():
            y_log[m] = _run_regressor(cls, X_log[m])
    return np.expm1(y_log), classes


def calculate_intrinsic_properties(Hc, Mr, BHmax, propagate_input_noise=True, n_mc=64, seed=0):
    """Predict the intrinsic properties (Ms, A, K1) from the extrinsic properties (Hc, Mr, BHmax).

    With ``propagate_input_noise=True`` the ~1% simulation error is treated as multiplicative
    Gaussian noise on the inputs and propagated by ``n_mc`` Monte-Carlo draws; the 16th/84th
    percentiles are reported as ``<t>_lo`` / ``<t>_hi`` (~ +/-1 sigma) around each prediction.
    """
    X, original_shape, is_scalar = _prepare_inputs(Hc, Mr, BHmax)
    y, classes = _predict_raw(X)
    N = X.shape[0]
    lo = hi = None
    if propagate_input_noise and n_mc and n_mc > 1:
        rng = np.random.default_rng(seed)
        noise = rng.normal(1.0, LABEL_REL_ERR, size=(N, n_mc, 3)).astype(np.float32)
        Xmc = (X[:, None, :] * noise).reshape(N * n_mc, 3)
        ymc, _ = _predict_raw(Xmc)
        ymc = ymc.reshape(N, n_mc, 3)
        lo = np.percentile(ymc, 16, axis=1)
        hi = np.percentile(ymc, 84, axis=1)

    def shape(a):
        if a is None:
            return None
        return a.item() if is_scalar else np.asarray(a).reshape(original_shape)

    result = {}
    for i, nm in enumerate(("Ms", "A", "K")):
        result[nm] = shape(y[:, i])
        result[f"{nm}_lo"] = shape(None if lo is None else lo[:, i])
        result[f"{nm}_hi"] = shape(None if hi is None else hi[:, i])
    result["class"] = classes[0] if is_scalar else np.asarray(classes).reshape(original_shape)
    return result


if __name__ == "__main__":
    # Example: Hard Magnet (typical NdFeB-like extrinsic values)
    Hc, Mr, BHmax = 1.5e6, 8e5, 3e5
    print(f"Input: Hc={Hc:.1e} A/m, Mr={Mr:.1e} A/m, BHmax={BHmax:.1e} J/m^3")
    try:
        res = calculate_intrinsic_properties(Hc, Mr, BHmax)
        print(
            f"Result: Class={res['class']}, "
            f"Ms={res['Ms']:.2e} A/m, A={res['A']:.2e} J/m, K={res['K']:.2e} J/m^3"
        )
    except Exception as e:
        print(f"Error: {e}")
