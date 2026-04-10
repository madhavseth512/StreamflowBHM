"""
metrics.py — Evaluation metrics for streamflow forecasting.

Implements:
  - Nash-Sutcliffe Efficiency (NSE)
  - Kling-Gupta Efficiency (KGE) — primary metric
  - Root Mean Square Error (RMSE)
  - Percent Bias (PBIAS)
  - Continuous Ranked Probability Score (CRPS)
  - Prediction interval coverage
"""

import numpy as np


def compute_nse(Q_obs, Q_sim):
    """
    Nash-Sutcliffe Efficiency.

    NSE = 1 means perfect model.
    NSE = 0 means model is as good as predicting the mean.
    NSE < 0 means model is worse than the mean.
    """
    obs = np.asarray(Q_obs, dtype=float)
    sim = np.asarray(Q_sim, dtype=float)
    mask = np.isfinite(obs) & np.isfinite(sim)
    obs, sim = obs[mask], sim[mask]

    if len(obs) == 0:
        return np.nan

    numerator = np.sum((obs - sim) ** 2)
    denominator = np.sum((obs - np.mean(obs)) ** 2)

    if denominator == 0:
        return np.nan

    return 1.0 - numerator / denominator


def compute_kge(Q_obs, Q_sim):
    """
    Kling-Gupta Efficiency.

    KGE decomposes model performance into three components:
      r  = Pearson correlation (timing)
      alpha = variability ratio std(sim)/std(obs) (spread)
      beta  = mean ratio mean(sim)/mean(obs) (volume bias)

    KGE = 1 - sqrt((r-1)^2 + (alpha-1)^2 + (beta-1)^2)

    KGE = 1 is perfect. Preferred over NSE in modern hydrology.
    """
    obs = np.asarray(Q_obs, dtype=float)
    sim = np.asarray(Q_sim, dtype=float)
    mask = np.isfinite(obs) & np.isfinite(sim)
    obs, sim = obs[mask], sim[mask]

    if len(obs) < 2 or np.std(obs) == 0:
        return np.nan

    r = np.corrcoef(obs, sim)[0, 1]
    alpha = np.std(sim) / np.std(obs)
    beta = np.mean(sim) / np.mean(obs)

    return 1.0 - np.sqrt((r - 1) ** 2 + (alpha - 1) ** 2 + (beta - 1) ** 2)


def compute_rmse(Q_obs, Q_sim):
    """Root Mean Square Error in same units as Q."""
    obs = np.asarray(Q_obs, dtype=float)
    sim = np.asarray(Q_sim, dtype=float)
    mask = np.isfinite(obs) & np.isfinite(sim)
    obs, sim = obs[mask], sim[mask]

    if len(obs) == 0:
        return np.nan

    return np.sqrt(np.mean((obs - sim) ** 2))


def compute_pbias(Q_obs, Q_sim):
    """
    Percent Bias (%).
    Positive = model overestimates. Negative = underestimates.
    """
    obs = np.asarray(Q_obs, dtype=float)
    sim = np.asarray(Q_sim, dtype=float)
    mask = np.isfinite(obs) & np.isfinite(sim)
    obs, sim = obs[mask], sim[mask]

    if len(obs) == 0 or np.sum(obs) == 0:
        return np.nan

    return 100.0 * np.sum(sim - obs) / np.sum(obs)


def compute_crps(Q_obs, predictive_samples):
    """
    Continuous Ranked Probability Score (CRPS).

    Evaluates the entire predictive distribution, not just the point estimate.
    Lower is better. Uses the energy form for computational efficiency.

    Parameters
    ----------
    Q_obs : array-like, shape (n_timesteps,)
        Observed streamflow values.
    predictive_samples : array-like, shape (n_samples, n_timesteps)
        Posterior predictive samples for each timestep.

    Returns
    -------
    float
        Mean CRPS across all timesteps.
    """
    obs = np.asarray(Q_obs, dtype=float)
    samples = np.asarray(predictive_samples, dtype=float)

    n_samples, n_time = samples.shape
    crps_values = np.zeros(n_time)

    for t in range(n_time):
        if not np.isfinite(obs[t]):
            crps_values[t] = np.nan
            continue

        s = samples[:, t]
        valid = np.isfinite(s)
        s = s[valid]

        if len(s) < 2:
            crps_values[t] = np.nan
            continue

        # CRPS = E|X - y| - 0.5 * E|X - X'|
        # where X, X' are independent draws from the predictive distribution
        term1 = np.mean(np.abs(s - obs[t]))

        # Efficient computation of E|X - X'| using sorted samples
        s_sorted = np.sort(s)
        n = len(s_sorted)
        # E|X - X'| = 2 * sum_i( s_i * (2*i - n - 1) ) / n^2
        weights = 2.0 * np.arange(1, n + 1) - n - 1
        term2 = np.sum(s_sorted * weights) / (n * n)

        crps_values[t] = term1 - term2

    return np.nanmean(crps_values)


def compute_coverage(Q_obs, q_lower, q_upper):
    """
    Compute percentage of observations falling within the prediction interval.

    Parameters
    ----------
    Q_obs : array-like
        Observed values.
    q_lower, q_upper : array-like
        Lower and upper bounds of the prediction interval.

    Returns
    -------
    float
        Coverage percentage (0-100). For a 90% CI, target is 85-95%.
    """
    obs = np.asarray(Q_obs, dtype=float)
    lo = np.asarray(q_lower, dtype=float)
    hi = np.asarray(q_upper, dtype=float)

    mask = np.isfinite(obs) & np.isfinite(lo) & np.isfinite(hi)
    obs, lo, hi = obs[mask], lo[mask], hi[mask]

    if len(obs) == 0:
        return np.nan

    inside = (obs >= lo) & (obs <= hi)
    return 100.0 * np.mean(inside)


def compute_sharpness(q_lower, q_upper):
    """
    Compute mean width of prediction intervals (sharpness).
    Narrower intervals are better, as long as coverage is maintained.
    """
    lo = np.asarray(q_lower, dtype=float)
    hi = np.asarray(q_upper, dtype=float)
    mask = np.isfinite(lo) & np.isfinite(hi)
    return np.mean(hi[mask] - lo[mask])
