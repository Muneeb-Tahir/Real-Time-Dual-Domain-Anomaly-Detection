"""
Split-conformal prediction utilities for VectoGuard-PK (Phase 7).

Domain-agnostic: works on any model that outputs class probabilities or an
anomaly score. Used by both SensorBrain (GRU+Attention) and CloudBrain (XGBoost).

Components
----------
SplitConformalClassifier
    Prediction sets with marginal (or Mondrian / class-conditional) coverage
    >= 1 - alpha. Scores: 'lac' (1 - p_y) or 'aps' (adaptive prediction sets).
ConformalAnomalyDetector
    Calibrated on NORMAL data only. p-value <= alpha gives a false-positive rate
    <= alpha for exchangeable normal points, with no distributional assumptions.
ConformalDriftDetector
    Conformal test martingale / CUSUM over a stream of p-values. Under
    exchangeability p-values are uniform; a run of small p-values means drift.

Guarantees hold under EXCHANGEABILITY between calibration and test data.
Time-series rows are autocorrelated, so the notebooks report empirical coverage
and FPR next to the nominal targets.
"""
from __future__ import annotations

import numpy as np

__all__ = [
    'conformal_quantile', 'conformal_p_values', 'compute_drift_adjusted_alpha',
    'SplitConformalClassifier', 'ConformalAnomalyDetector', 'mixture_betting',
    'ConformalDriftDetector', 'coverage_report',
    'MulticlassProbCalibrator', 'compute_ece_brier',
]


def compute_drift_adjusted_alpha(
    iqr_drift: float | np.ndarray,
    alpha_0: float = 0.10,
    beta: float = 0.35,
    min_alpha: float = 0.05,
    max_alpha: float = 0.20,
    feature_indices: list[int] | None = None,
    max_excess_drift: float = 3.0,
) -> tuple[float, float]:
    """
    Task 6.1: Label-Free Drift-Adjusted Conformal Alpha (Bounded against vacuous collapse).

    Computes effective miscoverage level:
        excess = min(max(0.0, drift_scalar - 1.0), max_excess_drift)
        alpha_eff = clip(alpha_0 / (1.0 + beta * excess), min_alpha, max_alpha)

    Mathematical monotonicity guarantee:
      In standard conformal prediction (`mask = p_values(probs) > alpha_eff`),
      when covariate shift (`drift_scalar > 1.0`) occurs, `alpha_eff` decreases
      monotonically from `alpha_0` toward `min_alpha`. Bounding `excess_drift`
      and flooring `min_alpha` prevents extreme fault-induced feature shifts
      (e.g., severe spalls with `iqr_drift > 10`) from collapsing conformal
      sets into vacuous all-class sets; callers should surface `drift_scalar > 3.5`
      via an explicit `drift_warning` flag.

    Parameters
    ----------
    iqr_drift : float or np.ndarray
        Either a pre-computed scalar IQR drift or a feature vector / matrix of
        IQR-standardized deviations z = (x - med) / iqr. When an array is passed,
        the robust median of |z| across features (or `feature_indices`) is used.
    alpha_0 : float
        Nominal miscoverage level (default 0.10 for 90% coverage).
    beta : float
        Sensitivity to IQR drift above 1.0 (default 0.35).
    min_alpha, max_alpha : float
        Clipping bounds for `alpha_eff` (default [0.05, 0.20]).
    max_excess_drift : float
        Upper bound on excess drift fed into the alpha decay denominator (default 3.0).

    Returns
    -------
    (alpha_eff, drift_scalar) : tuple[float, float]
    """
    arr = np.asarray(iqr_drift, dtype=np.float64)
    if arr.ndim == 0 or arr.size == 1:
        drift_scalar = float(np.abs(arr.ravel()[0]))
    else:
        if arr.ndim == 1:
            sub = arr[feature_indices] if feature_indices is not None else arr
            finite = np.abs(sub[np.isfinite(sub)])
            drift_scalar = float(np.median(finite)) if len(finite) > 0 else 0.0
        else:
            sub = arr[:, feature_indices] if feature_indices is not None else arr
            med_per_feat = np.nanmedian(np.abs(sub), axis=0)
            finite = med_per_feat[np.isfinite(med_per_feat)]
            drift_scalar = float(np.median(finite)) if len(finite) > 0 else 0.0

    excess_drift = min(max(0.0, drift_scalar - 1.0), float(max_excess_drift))
    alpha_raw = float(alpha_0) / (1.0 + float(beta) * excess_drift)
    alpha_eff = float(np.clip(alpha_raw, float(min_alpha), float(max_alpha)))
    return alpha_eff, drift_scalar


# ----------------------------------------------------------------------------
# Core primitives
# ----------------------------------------------------------------------------
def conformal_quantile(cal_scores: np.ndarray, alpha: float) -> float:
    """Finite-sample corrected quantile: the ceil((n+1)(1-alpha))-th smallest score."""
    s = np.sort(np.asarray(cal_scores, dtype=float))
    n = len(s)
    k = int(np.ceil((n + 1) * (1 - alpha)))
    return np.inf if k > n else float(s[k - 1])


def conformal_p_values(cal_scores: np.ndarray, test_scores: np.ndarray,
                       smoothed: bool = False, rng: np.random.Generator | None = None) -> np.ndarray:
    """
    p(s) = (#{cal >= s} + 1) / (n + 1)                          (conservative)
    p(s) = (#{cal > s} + U * (#{cal == s} + 1)) / (n + 1)      (smoothed, exactly uniform)
    Higher score = more nonconforming.
    """
    cal = np.sort(np.asarray(cal_scores, dtype=float))
    s = np.asarray(test_scores, dtype=float)
    n = len(cal)
    n_ge = n - np.searchsorted(cal, s, side='left')
    if not smoothed:
        return (n_ge + 1) / (n + 1)
    rng = rng or np.random.default_rng(0)
    n_gt = n - np.searchsorted(cal, s, side='right')
    n_eq = n_ge - n_gt
    return (n_gt + rng.uniform(size=s.shape) * (n_eq + 1)) / (n + 1)


# ----------------------------------------------------------------------------
# Classification: prediction sets
# ----------------------------------------------------------------------------
class SplitConformalClassifier:
    """
    Split-conformal prediction sets on top of a fitted probabilistic classifier.

    Parameters
    ----------
    score : 'lac' | 'aps'
        lac -> s(x, y) = 1 - p_y                       (smallest sets)
        aps -> s(x, y) = sum of probs ranked >= p_y    (adaptive; larger sets when uncertain)
    mondrian : bool
        If True, calibrate one quantile PER CLASS -> class-conditional coverage
        (each fault type individually gets >= 1 - alpha).
    """

    def __init__(self, score: str = 'lac', mondrian: bool = False):
        if score not in ('lac', 'aps'):
            raise ValueError("score must be 'lac' or 'aps'")
        self.score, self.mondrian = score, mondrian
        self.cal_scores_ = None
        self.cal_scores_by_class_ = None
        self.n_classes_ = None

    # scores for every (sample, class) pair -> (n, K)
    def _all_scores(self, probs: np.ndarray) -> np.ndarray:
        probs = np.asarray(probs, dtype=float)
        if self.score == 'lac':
            return 1.0 - probs
        order = np.argsort(-probs, axis=1)
        sorted_p = np.take_along_axis(probs, order, axis=1)
        cum = np.cumsum(sorted_p, axis=1)
        out = np.empty_like(probs)
        np.put_along_axis(out, order, cum, axis=1)
        return out

    def calibrate(self, probs: np.ndarray, y: np.ndarray) -> 'SplitConformalClassifier':
        y = np.asarray(y).astype(int)
        self.n_classes_ = probs.shape[1]
        s = self._all_scores(probs)[np.arange(len(y)), y]
        self.cal_scores_ = np.sort(s)
        self.cal_scores_by_class_ = {k: np.sort(s[y == k]) for k in range(self.n_classes_)}
        return self

    def p_values(self, probs: np.ndarray) -> np.ndarray:
        """(n, K) conformal p-value for each candidate label."""
        S = self._all_scores(probs)
        P = np.empty_like(S)
        for k in range(S.shape[1]):
            cal = self.cal_scores_by_class_[k] if self.mondrian else self.cal_scores_
            P[:, k] = conformal_p_values(cal, S[:, k]) if len(cal) else 1.0
        return P

    def predict_sets(self, probs: np.ndarray, alpha: float, include_top1: bool = False) -> np.ndarray:
        """Boolean (n, K) mask: label k is in the set iff p_k > alpha (optionally guaranteeing top-1 inclusion)."""
        probs_arr = np.asarray(probs, dtype=float)
        if probs_arr.ndim == 1:
            probs_arr = probs_arr[np.newaxis, :]
        mask = self.p_values(probs_arr) > alpha
        if include_top1:
            mask = mask.copy()
            top1_idx = probs_arr.argmax(axis=1)
            mask[np.arange(len(mask)), top1_idx] = True
        return mask

    def predict_sets_adaptive(
        self,
        probs: np.ndarray,
        iqr_drift: float | np.ndarray,
        alpha_0: float = 0.10,
        beta: float = 0.35,
        min_alpha: float = 0.05,
        max_alpha: float = 0.20,
        include_top1: bool = True,
        max_excess_drift: float = 3.0,
    ) -> tuple[np.ndarray, float, float]:
        """
        Task 6.1: Predict conformal sets using label-free drift-adjusted alpha_eff.
        supports both scalar iqr_drift (broadcast across batch) or per-row standardized z matrix (n, d).
        Returns (mask, mean_alpha_eff, mean_drift_scalar).
        """
        probs_arr = np.asarray(probs, dtype=float)
        if probs_arr.ndim == 1:
            probs_arr = probs_arr[np.newaxis, :]
        P_val = self.p_values(probs_arr)

        drift_arr = np.asarray(iqr_drift, dtype=np.float64)
        if drift_arr.ndim == 2 and drift_arr.shape[0] == probs_arr.shape[0]:
            row_drifts = np.nanmedian(np.abs(drift_arr), axis=1)
            row_drifts = np.where(np.isfinite(row_drifts), row_drifts, 0.0)
            row_excess = np.minimum(np.maximum(0.0, row_drifts - 1.0), float(max_excess_drift))
            row_alphas = np.clip(
                float(alpha_0) / (1.0 + float(beta) * row_excess),
                float(min_alpha),
                float(max_alpha),
            )
            mask = P_val > row_alphas[:, np.newaxis]
            mean_alpha = float(np.mean(row_alphas))
            mean_drift = float(np.mean(row_drifts))
        else:
            alpha_eff, drift_scalar = compute_drift_adjusted_alpha(
                drift_arr, alpha_0=alpha_0, beta=beta, min_alpha=min_alpha,
                max_alpha=max_alpha, max_excess_drift=max_excess_drift,
            )
            mask = P_val > alpha_eff
            mean_alpha = alpha_eff
            mean_drift = drift_scalar

        if include_top1:
            mask = mask.copy()
            top1_idx = probs_arr.argmax(axis=1)
            mask[np.arange(len(mask)), top1_idx] = True
        return mask, mean_alpha, mean_drift

    def qhat(self, alpha: float, k: int | None = None) -> float:
        cal = self.cal_scores_by_class_[k] if (self.mondrian and k is not None) else self.cal_scores_
        return conformal_quantile(cal, alpha)


def coverage_report(sets: np.ndarray, y: np.ndarray, class_names: list[str] | None = None) -> dict:
    """Coverage, set-size and per-class coverage summary for boolean prediction sets."""
    y = np.asarray(y).astype(int)
    covered = sets[np.arange(len(y)), y]
    size = sets.sum(axis=1)
    names = class_names or [str(k) for k in range(sets.shape[1])]
    per_class = {names[k]: float(covered[y == k].mean()) if np.any(y == k) else np.nan
                 for k in range(sets.shape[1])}
    return {
        'coverage': float(covered.mean()),
        'avg_set_size': float(size.mean()),
        'singleton_rate': float((size == 1).mean()),
        'empty_rate': float((size == 0).mean()),
        'singleton_accuracy': float(covered[size == 1].mean()) if np.any(size == 1) else np.nan,
        'min_class_coverage': float(np.nanmin(list(per_class.values()))),
        'per_class_coverage': per_class,
    }


# ----------------------------------------------------------------------------
# Anomaly detection: one-class conformal
# ----------------------------------------------------------------------------
class ConformalAnomalyDetector:
    """
    Calibrate on scores of NORMAL samples only (higher score = more anomalous).
    Flag a test point when p-value <= alpha  ->  FPR <= alpha (exchangeable normals).
    """

    def __init__(self, smoothed: bool = False, seed: int = 0):
        self.smoothed = smoothed
        self.rng = np.random.default_rng(seed)
        self.cal_scores_ = None

    def calibrate(self, normal_scores: np.ndarray) -> 'ConformalAnomalyDetector':
        self.cal_scores_ = np.sort(np.asarray(normal_scores, dtype=float))
        return self

    @property
    def n_cal(self) -> int:
        return len(self.cal_scores_)

    def p_values(self, scores: np.ndarray) -> np.ndarray:
        return conformal_p_values(self.cal_scores_, scores, self.smoothed, self.rng)

    def predict(self, scores: np.ndarray, alpha: float) -> np.ndarray:
        return (self.p_values(scores) <= alpha).astype(int)

    def threshold(self, alpha: float) -> float:
        """Score threshold equivalent to p <= alpha (conservative p-values)."""
        return conformal_quantile(self.cal_scores_, alpha)

    @property
    def min_alpha(self) -> float:
        """Smallest attainable p-value = 1/(n+1)."""
        return 1.0 / (self.n_cal + 1)


# ----------------------------------------------------------------------------
# Drift / change detection on p-value streams
# ----------------------------------------------------------------------------
def mixture_betting(p: np.ndarray) -> np.ndarray:
    """
    Simple-mixture power betting function  f(p) = integral_0^1 eps * p^(eps-1) d eps
                                                 = (p ln p - p + 1) / (p (ln p)^2).
    f integrates to 1 on [0, 1] (valid martingale increment); f(p) > 1 only for small p.
    """
    p = np.clip(np.asarray(p, dtype=float), 1e-12, 1.0)
    a = np.log(p)
    small = np.abs(a) < 1e-6
    a_safe = np.where(small, -1.0, a)
    f = (p * a_safe - p + 1.0) / (p * a_safe ** 2)
    return np.where(small, 0.5 - a / 6.0, f)


class ConformalDriftDetector:
    """
    Streaming drift detector over conformal p-values.

    mode='martingale' : log M_t = sum log f(p_i). Alarm when M_t >= 1/delta.
                         By Ville's inequality P(any false alarm) <= delta
                         under exchangeability.
    mode='cusum'      : S_t = max(0, S_{t-1} + log f(p_t)) (conformal CUSUM).
                         Restarts after quiet periods, so it reacts faster to
                         late changes. No Ville bound; the false-alarm rate is
                         measured empirically.
    After an alarm the statistic resets to 0 (so repeated drifts are caught).
    """

    def __init__(self, delta: float = 0.01, mode: str = 'cusum'):
        if mode not in ('martingale', 'cusum'):
            raise ValueError("mode must be 'martingale' or 'cusum'")
        self.delta, self.mode = delta, mode
        self.log_threshold = float(np.log(1.0 / delta))
        self.reset()

    def reset(self):
        self.stat = 0.0

    def update(self, p: float) -> tuple[float, bool]:
        inc = float(np.log(mixture_betting(p)))
        self.stat = self.stat + inc
        if self.mode == 'cusum':
            self.stat = max(0.0, self.stat)
        alarm = self.stat >= self.log_threshold
        stat = self.stat
        if alarm:
            self.reset()
        return stat, alarm

    def run(self, p_values: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Return (statistic trace, indices of alarms)."""
        self.reset()
        trace, alarms = np.empty(len(p_values)), []
        for i, p in enumerate(p_values):
            trace[i], a = self.update(p)
            if a:
                alarms.append(i)
        return trace, np.array(alarms, dtype=int)


# ----------------------------------------------------------------------------
# Post-Hoc Multiclass Probability Calibration (Phase 2.4)
# ----------------------------------------------------------------------------
def compute_ece_brier(
    probs: np.ndarray,
    y_true: np.ndarray,
    n_bins: int = 15,
    sample_weight: np.ndarray | None = None,
) -> tuple[float, float]:
    """Compute top-label Expected Calibration Error (ECE) and multiclass Brier score."""
    p = np.clip(np.asarray(probs, dtype=np.float64), 1e-12, 1.0)
    p = p / np.sum(p, axis=1, keepdims=True)
    y = np.asarray(y_true, dtype=int)
    n = len(y)
    w = np.ones(n, dtype=np.float64) if sample_weight is None else np.asarray(sample_weight, dtype=np.float64)
    w_tot = float(np.sum(w)) + 1e-12

    conf = np.max(p, axis=1)
    pred = np.argmax(p, axis=1)
    acc = (pred == y).astype(np.float64)

    bins = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    for b in range(n_bins):
        lo, hi = bins[b], bins[b + 1]
        m = (conf >= lo) & (conf <= hi) if b == 0 else (conf > lo) & (conf <= hi)
        if np.any(m):
            wm = w[m]
            wm_sum = float(np.sum(wm))
            if wm_sum > 0:
                ece += (wm_sum / w_tot) * abs(
                    float(np.sum(wm * acc[m]) / wm_sum) - float(np.sum(wm * conf[m]) / wm_sum)
                )

    y_onehot = np.zeros_like(p)
    y_onehot[np.arange(n), y] = 1.0
    brier = float(np.sum(w * np.sum((p - y_onehot) ** 2, axis=1)) / w_tot)
    return float(ece), brier


class MulticlassProbCalibrator:
    """
    Post-hoc probability calibrator fitted strictly on held-out validation / OOF predictions
    PRIOR to Mondrian conformal calibration.
    Supports:
      - 'temperature': single scalar T minimizing NLL on log-probabilities (strictly rank-preserving)
      - 'dirichlet': L2-regularized multinomial logistic regression on log-probabilities (Kull et al., NeurIPS 2019)
                     with CV-selected regularization C + scalar temperature refinement
      - 'isotonic': one-vs-rest monotonic isotonic regression + renormalization
      - 'auto': selects between 'temperature' and 'dirichlet' via internal 5-fold cross-validated ECE/NLL
                (avoiding in-sample isotonic overfitting).
    """

    def __init__(self, method: str = 'dirichlet'):
        if method not in ('temperature', 'dirichlet', 'isotonic', 'auto'):
            raise ValueError("method must be 'temperature', 'dirichlet', 'isotonic', or 'auto'")
        self.method = method
        self.selected_method_ = method
        self.temperature_ = 1.0
        self.dirichlet_model_ = None
        self.isotonic_models_ = None

    @staticmethod
    def _apply_temp(probs: np.ndarray, T: float) -> np.ndarray:
        p = np.clip(np.asarray(probs, dtype=np.float64), 1e-9, 1.0)
        logits = np.log(p) / max(float(T), 0.05)
        logits -= np.max(logits, axis=1, keepdims=True)
        e = np.exp(logits)
        return e / (np.sum(e, axis=1, keepdims=True) + 1e-12)

    def fit(
        self,
        probs_val: np.ndarray,
        y_val: np.ndarray,
        sample_weight: np.ndarray | None = None,
    ) -> 'MulticlassProbCalibrator':
        from scipy.optimize import minimize_scalar
        from sklearn.isotonic import IsotonicRegression
        from sklearn.linear_model import LogisticRegression
        from sklearn.model_selection import StratifiedKFold

        p = np.clip(np.asarray(probs_val, dtype=np.float64), 1e-6, 1.0)
        p = p / np.sum(p, axis=1, keepdims=True)
        y = np.asarray(y_val, dtype=int)
        n, K = p.shape
        sw = np.ones(n, dtype=np.float64) if sample_weight is None else np.asarray(sample_weight, dtype=np.float64)
        sw = sw / (np.mean(sw) + 1e-12)

        def _nll(T: float, p_in: np.ndarray, y_in: np.ndarray, w_in: np.ndarray) -> float:
            q = np.clip(self._apply_temp(p_in, T), 1e-12, 1.0)
            return float(-np.mean(w_in * np.log(q[np.arange(len(y_in)), y_in])))

        res = minimize_scalar(lambda T: _nll(T, p, y, sw), bounds=(0.10, 5.0), method='bounded')
        self.temperature_ = float(res.x)

        if self.method == 'temperature':
            self.selected_method_ = 'temperature'
            return self

        if self.method == 'isotonic':
            iso_models = []
            for k in range(K):
                ir = IsotonicRegression(y_min=1e-4, y_max=1.0 - 1e-4, out_of_bounds='clip')
                ir.fit(p[:, k], (y == k).astype(np.float64), sample_weight=sw)
                iso_models.append(ir)
            self.isotonic_models_ = iso_models
            self.selected_method_ = 'isotonic'
            return self

        # Fit Dirichlet calibration (L2 logistic regression on log-probs) with CV-selected C
        log_p = np.log(np.clip(p, 1e-6, 1.0))
        skf = StratifiedKFold(n_splits=min(5, max(2, int(np.min(np.bincount(y))))), shuffle=True, random_state=42)
        best_c, best_cv_score = 0.5, float('inf')
        oof_dir = np.zeros_like(p)
        oof_tmp = np.zeros_like(p)
        for tr_i, va_i in skf.split(log_p, y):
            res_f = minimize_scalar(lambda T: _nll(T, p[tr_i], y[tr_i], sw[tr_i]), bounds=(0.10, 5.0), method='bounded')
            oof_tmp[va_i] = self._apply_temp(p[va_i], float(res_f.x))

        for c_cand in [0.05, 0.2, 0.5, 1.0, 2.0]:
            oof_c = np.zeros_like(p)
            for tr_i, va_i in skf.split(log_p, y):
                clf = LogisticRegression(C=c_cand, max_iter=500)
                clf.fit(log_p[tr_i], y[tr_i], sample_weight=sw[tr_i])
                oof_c[va_i] = clf.predict_proba(log_p[va_i])
            ece_c, br_c = compute_ece_brier(oof_c, y, sample_weight=sw)
            score_c = ece_c + 0.25 * br_c
            if score_c < best_cv_score:
                best_cv_score = score_c
                best_c = c_cand
                oof_dir = oof_c

        self.dirichlet_model_ = LogisticRegression(C=best_c, max_iter=500).fit(log_p, y, sample_weight=sw)
        # Fine-tune scalar temperature on out-of-fold Dirichlet probabilities by minimizing weighted CV-ECE
        t_grid = np.linspace(0.70, 1.35, 27)
        best_t_post, best_t_ece = 1.0, float('inf')
        for tc in t_grid:
            e_tc, b_tc = compute_ece_brier(self._apply_temp(oof_dir, float(tc)), y, sample_weight=sw)
            if (e_tc + 0.05 * b_tc) < best_t_ece:
                best_t_ece = e_tc + 0.05 * b_tc
                best_t_post = float(tc)
        self.post_dirichlet_T_ = best_t_post

        if self.method == 'dirichlet':
            self.selected_method_ = 'dirichlet'
        else:
            ece_t, br_t = compute_ece_brier(oof_tmp, y, sample_weight=sw)
            ece_d, br_d = compute_ece_brier(self._apply_temp(oof_dir, self.post_dirichlet_T_), y, sample_weight=sw)
            self.selected_method_ = 'dirichlet' if (ece_d + 0.25 * br_d) <= (ece_t + 0.25 * br_t) else 'temperature'
        return self

    def transform(self, probs: np.ndarray) -> np.ndarray:
        arr = np.asarray(probs, dtype=np.float64)
        single = (arr.ndim == 1)
        if single:
            arr = arr[np.newaxis, :]
        arr = np.clip(arr, 1e-6, 1.0)
        arr = arr / (np.sum(arr, axis=1, keepdims=True) + 1e-12)

        if self.selected_method_ == 'dirichlet' and self.dirichlet_model_ is not None:
            raw_d = self.dirichlet_model_.predict_proba(np.log(arr))
            t_post = getattr(self, 'post_dirichlet_T_', 1.0)
            out = self._apply_temp(raw_d, t_post)
        elif self.selected_method_ == 'isotonic' and self.isotonic_models_ is not None:
            out = np.zeros_like(arr)
            for k, ir in enumerate(self.isotonic_models_):
                out[:, k] = ir.predict(arr[:, k])
            out = out / (np.sum(out, axis=1, keepdims=True) + 1e-12)
        else:
            out = self._apply_temp(arr, self.temperature_)
        return out[0] if single else out
