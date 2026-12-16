

from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import (
    DotProduct, ConstantKernel as C, WhiteKernel, RBF,
    RationalQuadratic, ExpSineSquared, Matern
)

from sklearn.exceptions import ConvergenceWarning
from sklearn.model_selection import KFold
from sklearn.metrics import r2_score
import warnings
warnings.simplefilter('ignore', ConvergenceWarning)

from typing import Dict, Tuple, Any, List
import numpy as np

class GPRWrapper(GaussianProcessRegressor):
    """Wrapper around GaussianProcessRegressor to provide predict_with_std method."""
    
    def predict_with_std(self, X):
        """Predict with standard deviation."""
        return self.predict(X, return_std=True)

def create_kernel(kernel_config: Dict[str, Any]):
    """Create a kernel based on configuration.
    
    Args:
        kernel_config: Dictionary containing kernel parameters:
            - type: Type of kernel (RationalQuadratic, RBF, Matern, etc.)
            - alpha: Kernel parameter
            - length_scale: Length scale parameter
            
    Returns:
        sklearn kernel object
    """
    kernel_type = kernel_config.get('type', 'RationalQuadratic')
    alpha = kernel_config.get('alpha', 100.0)
    length_scale = kernel_config.get('length_scale', 1.5)
    
    if kernel_type == 'RationalQuadratic':
        kernel = C(1.0, constant_value_bounds="fixed") * RationalQuadratic(alpha=alpha, length_scale=length_scale)
    elif kernel_type == 'RBF':
        kernel = C(1.0, constant_value_bounds="fixed") * RBF(length_scale=length_scale)
    elif kernel_type == 'Matern':
        kernel = C(1.0) * Matern(length_scale=length_scale, nu=1.5)
    else:
        raise ValueError(f"Unsupported kernel type: {kernel_type}")
    
    return kernel

def _kernel_candidates(kwargs) -> List[Dict[str, Any]]:
    """Enumerate kernel configurations to search over.

    A `param_grid` with list values for `type` / `length_scale` / `alpha` (the kernel's
    RationalQuadratic alpha) triggers a grid search; otherwise the single `kernel` config
    (back-compatible) is used.  `alpha` only applies to the RationalQuadratic kernel.
    """
    pg = kwargs.get('param_grid', {}) or {}
    base = kwargs.get('kernel', {'type': 'RationalQuadratic', 'alpha': 100.0, 'length_scale': 1.5})

    def _as_list(v):
        return list(v) if isinstance(v, (list, tuple)) else [v]

    types = _as_list(pg.get('type', base.get('type', 'RationalQuadratic')))
    lscales = _as_list(pg.get('length_scale', base.get('length_scale', 1.5)))
    kalphas = _as_list(pg.get('alpha', base.get('alpha', 100.0)))

    cands = []
    for t in types:
        for ls in lscales:
            if t == 'RationalQuadratic':
                for ka in kalphas:
                    cands.append({'type': t, 'length_scale': float(ls), 'alpha': float(ka)})
            else:
                cands.append({'type': t, 'length_scale': float(ls)})
    return cands


def train_gaussian_process(X: np.ndarray, y: np.ndarray, **kwargs) -> Tuple[GPRWrapper, Dict[str, Any]]:
    """Train a Gaussian Process model, optionally selecting the kernel by CV grid search.

    Args:
        X: Input features
        y: Target values
        **kwargs: kernel (single config) or param_grid (lists -> search); n_restarts_optimizer;
                  alpha (GP observation noise, defaults to the label-noise estimate);
                  search_subsample (cap for the CV search, GP is O(n^3)); cv_config.
    Returns:
        Tuple of (trained model, parameters used)
    """
    n_restarts = kwargs.get('n_restarts_optimizer', 2)

    # GP observation noise / diagonal jitter `alpha` (on the normalize_y-standardised scale).
    # Two robustness guards vs. the inverse model, where the exchange constant A ~1e-12 J/m is
    # ~constant in log1p space (std ~ 0):
    #   (1) a near-constant target blows up LABEL_REL_ERR/std, so std is clipped to a fraction
    #       of the largest output's std before forming the label-noise estimate;
    #   (2) the raw label-noise estimate is often too small to keep the covariance matrix
    #       well-conditioned (an under-jittered GP collapses to predicting the mean, R2 ~ 0),
    #       so alpha is floored at a numerically-safe value (and capped so a degenerate estimate
    #       cannot over-regularise). An explicit `alpha` kwarg still overrides.
    LABEL_REL_ERR = float(kwargs.get('label_rel_err', 0.01))
    y_arr = np.asarray(y, dtype=float)
    y_std = np.std(y_arr, axis=0) if y_arr.ndim > 1 else np.std(y_arr)
    y_std = np.maximum(y_std, 0.05 * np.max(y_std))
    alpha_from_noise = float(np.mean((LABEL_REL_ERR / y_std) ** 2))
    alpha = float(kwargs.get('alpha', float(np.clip(alpha_from_noise, 0.1, 1.0))))

    candidates = _kernel_candidates(kwargs)

    if len(candidates) == 1:
        best_kernel = candidates[0]
    else:
        # GP fit is O(n^3): search kernels on a random subsample, pick the best by CV R^2.
        Xnp = X.to_numpy() if hasattr(X, 'to_numpy') else np.asarray(X, dtype=float)
        ynp = y.to_numpy() if hasattr(y, 'to_numpy') else np.asarray(y, dtype=float)
        cap = int(kwargs.get('search_subsample', 1500))
        cv_config = kwargs.get('cv_config', {}) or {}
        rs = int(cv_config.get('random_state', 42))
        n_folds = max(2, min(int(cv_config.get('n_folds', 3)), 5))
        if len(Xnp) > cap:
            idx = np.random.RandomState(rs).choice(len(Xnp), cap, replace=False)
            Xs, ys = Xnp[idx], ynp[idx]
        else:
            Xs, ys = Xnp, ynp
        kf = KFold(n_splits=n_folds, shuffle=True, random_state=rs)
        print(f"GP kernel CV grid search: {len(candidates)} kernels x {n_folds} folds "
              f"on {len(Xs)} subsampled points")
        best_kernel, best_score = None, -np.inf
        for kc in candidates:
            fold_scores = []
            for tr, va in kf.split(Xs):
                m = GPRWrapper(kernel=create_kernel(kc), n_restarts_optimizer=0,
                               alpha=alpha, normalize_y=True, random_state=42)
                m.fit(Xs[tr], ys[tr])
                fold_scores.append(r2_score(ys[va], m.predict(Xs[va])))
            mscore = float(np.mean(fold_scores))
            print(f"  CV R2 = {mscore:.4f}  for kernel {kc}")
            if mscore > best_score:
                best_score, best_kernel = mscore, kc
        print(f"Best GP kernel: {best_kernel}  (CV R2 = {best_score:.4f})")

    model = GPRWrapper(
        kernel=create_kernel(best_kernel),
        n_restarts_optimizer=n_restarts,
        alpha=alpha,
        normalize_y=True,
        random_state=42
    )

    print("Training Gaussian Process (final fit on full data)...")
    print("Input shape:", X.shape)
    model.fit(X, y)
    print("Final kernel:", model.kernel_)

    params = {
        'kernel': best_kernel,
        'n_restarts_optimizer': n_restarts,
        'alpha': alpha,
        'label_rel_err': LABEL_REL_ERR
    }

    return model, params
