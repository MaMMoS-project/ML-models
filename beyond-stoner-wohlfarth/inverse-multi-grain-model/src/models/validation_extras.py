"""Extra validation for the multi-grain surrogate pipeline (added for optimisation+validation):

  * repeated_cv_score   -- generalisation robustness: retrain the SELECTED model with its
                           best hyper-parameters across RepeatedKFold and report R^2
                           mean +/- std, in log space and in physical units (expm1).
  * routing_evaluation  -- on the held-out 'all' test split, compare the single all-data
                           model against (a) HARD routing (classifier decision picks the
                           soft/hard specialist) and (b) SOFT routing (blend the two
                           specialists by the classifier probability p_hard), and report the
                           hard/soft classifier accuracy + misroute counts.

Both are defensive: callers wrap them in try/except so a failure here never breaks training.
Targets are log1p-transformed; physical metrics invert with expm1.
"""
import os
import numpy as np
from sklearn.model_selection import RepeatedKFold, train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import r2_score, mean_absolute_error, mean_squared_error


def _np(a):
    return a.to_numpy() if hasattr(a, "to_numpy") else np.asarray(a, dtype=float)


def _forced_kwargs(module_name, best_params):
    """Turn a model's selected best_params into kwargs that force a SINGLE-config refit
    (no re-search) for each trainer."""
    bp = dict(best_params or {})
    if module_name == "train_rf":
        keys = ("n_estimators", "max_depth", "min_samples_split", "min_samples_leaf", "max_features")
        return {"param_grid": {k: [bp[k]] for k in keys if k in bp}}
    if module_name == "train_lr":
        return {"param_grid": {"fit_intercept": [bp.get("fit_intercept", True)]}}
    if module_name == "train_lasso":
        return dict(bp)
    if module_name == "train_nn":
        return {k: bp[k] for k in ("hidden_dim", "num_epochs", "learning_rate", "batch_size") if k in bp}
    if module_name == "train_gp":
        out = {}
        if "kernel" in bp:
            out["kernel"] = bp["kernel"]
        for k in ("n_restarts_optimizer", "alpha", "label_rel_err"):
            if k in bp:
                out[k] = bp[k]
        return out
    return dict(bp)


def repeated_cv_score(train_func, module_name, best_params, X, y, apply_log,
                      cv_config, n_splits=5, n_repeats=1, gp_subsample=1200):
    """RepeatedKFold generalisation estimate for the selected model (fixed best_params).

    X is the processed (log1p) but UNSCALED feature frame; we fit a fresh StandardScaler per
    fold so the estimate is honest. Returns a dict with R^2 mean/std (log + physical).

    Robustness/performance guards (a previous HPC run deadlocked here):
      * the whole loop runs under a SINGLE-THREADED joblib backend so the per-fold GridSearchCV
        refits (RF / LR) do not repeatedly spawn and leak loky process pools -- that leak hung
        the job on a 144-CPU node ("A worker stopped ... memory leak");
      * for the Gaussian process (O(n^3)) each fold is subsampled to `gp_subsample` points and
        the kernel-optimiser restarts are disabled.
    """
    import joblib
    Xnp, ynp = _np(X), _np(y)
    forced = _forced_kwargs(module_name, best_params)
    rs = int((cv_config or {}).get("random_state", 42))
    rng = np.random.RandomState(rs)
    is_gp = (module_name == "train_gp")
    if is_gp:
        forced["n_restarts_optimizer"] = 0          # keep each fold's GP fit cheap
    rkf = RepeatedKFold(n_splits=n_splits, n_repeats=n_repeats, random_state=rs)
    r2_log, r2_phys = [], []
    with joblib.parallel_backend("threading", n_jobs=1):
        for tr, te in rkf.split(Xnp):
            tr_fit = tr
            if is_gp and len(tr) > gp_subsample:    # GP is O(n^3): cap the training size
                tr_fit = rng.choice(tr, gp_subsample, replace=False)
            sc = StandardScaler().fit(Xnp[tr_fit])
            Xtr, Xte = sc.transform(Xnp[tr_fit]), sc.transform(Xnp[te])
            model, _ = train_func(Xtr, ynp[tr_fit], cv_config=cv_config, verbose=False, **forced)
            yp = np.asarray(model.predict(Xte))
            yt = ynp[te]
            if yp.ndim == 1 and yt.ndim > 1:
                yp = yp.reshape(yt.shape)
            r2_log.append(float(r2_score(yt, yp)))
            if apply_log:
                r2_phys.append(float(r2_score(np.expm1(yt), np.expm1(yp))))
    out = {"n_splits": n_splits, "n_repeats": n_repeats,
           "r2_log_mean": float(np.mean(r2_log)), "r2_log_std": float(np.std(r2_log)),
           "r2_log_folds": [round(v, 4) for v in r2_log]}
    if apply_log and r2_phys:
        out["r2_phys_mean"] = float(np.mean(r2_phys))
        out["r2_phys_std"] = float(np.std(r2_phys))
    return out


def _metrics_block(yt, yp, apply_log):
    out = {"r2_log": float(r2_score(yt, yp)),
           "mae_log": float(mean_absolute_error(yt, yp))}
    if apply_log:
        ytp, ypp = np.expm1(yt), np.expm1(yp)
        denom = np.maximum(np.abs(ytp), 1e-12)
        out.update({"r2": float(r2_score(ytp, ypp)),
                    "mae": float(mean_absolute_error(ytp, ypp)),
                    "rmse": float(np.sqrt(mean_squared_error(ytp, ypp))),
                    "medrelerr": float(np.median(np.abs(ypp - ytp) / denom))})
    return out


def routing_evaluation(datasets_all, models, clustering_pipeline_path, apply_log,
                       input_columns, output_columns=None, ratio_threshold=0.4,
                       test_size=0.2, random_state=42):
    """Compare single-model vs hard-routing vs soft-routing on the held-out 'all' test split.

    `models` is a dict {'all':(model,scaler), 'soft':(model,scaler), 'hard':(model,scaler)}
    (soft=cluster0, hard=cluster1). The hard/soft classifier probability p_hard comes from the
    (inverse) supervised clustering pipeline evaluated on the PHYSICAL input features (recovered
    by expm1 from the log1p test features). The Mr/Ms hard/soft TRUTH is located by column name
    across the (physical) inputs and outputs, so this works in either direction (INVERSE here:
    inputs = Hc,Mr,BHmax ; outputs = Ms,A,K1 ; the classifier routes from the extrinsic inputs
    only -- no log_Q, since Ms/K1 are outputs). Returns metrics + classifier routing stats.
    """
    import joblib
    import pandas as pd
    X_all, y_all = datasets_all                       # processed (log1p), unscaled
    Xnp, ynp = _np(X_all), _np(y_all)
    # recompute the same held-out split used in training (test_size/seed match train_model)
    _, Xte, _, yte = train_test_split(Xnp, ynp, test_size=test_size, random_state=random_state)

    def _pred(which):
        model, scaler = models[which]
        Xs = scaler.transform(Xte)
        yp = np.asarray(model.predict(Xs))
        return yp.reshape(yte.shape) if (yp.ndim == 1 and yte.ndim > 1) else yp

    yp_all = _pred("all")
    yp_soft = _pred("soft")
    yp_hard = _pred("hard")

    # physical features for the classifier + the Mr/Ms truth, located BY COLUMN NAME so the
    # direction (forward vs inverse) does not matter.
    Xphys = np.expm1(Xte)                              # columns == input_columns order
    Xphys_df = pd.DataFrame(Xphys, columns=list(input_columns))
    yphys = np.expm1(yte)
    if yphys.ndim == 1:
        yphys = yphys.reshape(-1, 1)
    out_cols = list(output_columns) if output_columns is not None else \
        [f"out{i}" for i in range(yphys.shape[1])]
    combined = pd.concat([Xphys_df.reset_index(drop=True),
                          pd.DataFrame(yphys, columns=out_cols)], axis=1)
    Ms_phys = combined['Ms (A/m)'].to_numpy(float)
    Mr_phys = combined['Mr (A/m)'].to_numpy(float)
    ratio = np.divide(Mr_phys, np.maximum(Ms_phys, 1e-12))
    truth_hard = (ratio > ratio_threshold).astype(int)

    # classifier probability p_hard. The saved artefact is a bundle
    # {'pipeline', 'feature_cols', 'label_names'}; the pipeline expects feature_cols which may
    # include the engineered log_Q = log(2 K / (mu0 Ms^2)).
    bundle = joblib.load(clustering_pipeline_path)
    if isinstance(bundle, dict):
        pipe = bundle['pipeline']
        feat_cols = bundle.get('feature_cols') or list(input_columns)
    else:
        pipe = bundle
        feat_cols = list(input_columns)
    if 'log_Q' in feat_cols:
        MU_0 = 4e-7 * np.pi
        Ms_c, K_c = list(input_columns)[0], list(input_columns)[2]
        Q = 2.0 * Xphys_df[K_c].to_numpy(float) / (MU_0 * np.square(Xphys_df[Ms_c].to_numpy(float)))
        Xphys_df['log_Q'] = np.log(np.clip(Q, 1e-300, None))
    p_hard = pipe.predict_proba(Xphys_df[feat_cols])[:, 1]
    pred_hard_cls = (p_hard >= 0.5).astype(int)

    # hard routing: pick specialist by the classifier's 0/1 decision
    w = pred_hard_cls.reshape(-1, 1) if yp_all.ndim > 1 else pred_hard_cls
    yp_hardroute = np.where(w == 1, yp_hard, yp_soft)
    # soft routing: blend specialists by p_hard (in the model/log space)
    ph = p_hard.reshape(-1, 1) if yp_all.ndim > 1 else p_hard
    yp_softroute = (1.0 - ph) * yp_soft + ph * yp_hard

    res = {
        "n_test": int(len(yte)),
        "single_all_model": _metrics_block(yte, yp_all, apply_log),
        "hard_routing": _metrics_block(yte, yp_hardroute, apply_log),
        "soft_routing": _metrics_block(yte, yp_softroute, apply_log),
        "classifier": {
            "accuracy_pct": round(100.0 * float(np.mean(pred_hard_cls == truth_hard)), 2),
            "n_hard_truth": int(truth_hard.sum()),
            "n_soft_truth": int((truth_hard == 0).sum()),
            "soft_routed_to_hard": int(((truth_hard == 0) & (pred_hard_cls == 1)).sum()),
            "hard_routed_to_soft": int(((truth_hard == 1) & (pred_hard_cls == 0)).sum()),
        },
    }
    return res
