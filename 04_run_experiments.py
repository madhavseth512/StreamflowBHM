"""
04_run_experiments.py — Run the three validation experiments.

Experiment A: BHM vs SAC-SMA benchmark (overall accuracy)
Experiment B: Uncertainty quantification quality (coverage, CRPS)
Experiment C: Hierarchical pooling vs no-pooling (data-sparse basins)

Loads the saved MCMC trace, generates posterior predictions,
and computes all evaluation metrics.
"""

import os
import sys
import numpy as np
import pickle
import pandas as pd
import arviz as az

from config import (
    DATA_DIR, MODEL_DIR, OUTPUT_DIR, BASIN_IDS,
    DATA_SPARSE_BASINS, LOG_EPSILON, N_POSTERIOR_SAMPLES,
    FEATURE_COLUMNS,
)
from utils.metrics import (
    compute_nse, compute_kge, compute_rmse,
    compute_pbias, compute_crps, compute_coverage,
    compute_sharpness,
)


def load_trace():
    """Load the saved MCMC trace."""
    trace_path = os.path.join(MODEL_DIR, "bhm_trace.nc")
    if not os.path.exists(trace_path):
        print(f"ERROR: Trace not found at {trace_path}")
        print("Please run 03_build_bhm.py first.")
        sys.exit(1)
    return az.from_netcdf(trace_path)


def load_test_data(basin_id):
    """Load processed test data for a basin."""
    proc_dir = os.path.join(DATA_DIR, "processed")
    filepath = os.path.join(proc_dir, f"test_{basin_id}.npz")
    if not os.path.exists(filepath):
        return None
    data = np.load(filepath, allow_pickle=True)
    result = {
        "X_test_scaled": data["X_test_scaled"],
        "y_test": data["y_test"],
        "y_test_log": data["y_test_log"],
        "test_dates": pd.DatetimeIndex(data["test_dates"]),
        "basin_idx": int(data["basin_idx"]),
    }
    sacsma = data["sacsma"]
    result["sacsma"] = sacsma if len(sacsma) > 0 else None
    return result


def predict_bhm(trace, X_test, basin_idx, n_samples=N_POSTERIOR_SAMPLES):
    """
    Generate posterior predictive samples from the BHM.

    Parameters
    ----------
    trace : az.InferenceData
        MCMC trace with posterior samples.
    X_test : np.ndarray, shape (n_test, n_features)
        Standardized test features.
    basin_idx : int
        Index of the basin in the hierarchy.
    n_samples : int
        Number of posterior samples to draw.

    Returns
    -------
    dict with keys:
        mean, median, q05, q95, q25, q75 — point/interval estimates (original scale)
        samples_log — raw posterior samples (log scale)
        samples — raw posterior samples (original scale)
    """
    # Extract posterior arrays: shape (chains, draws, ...)
    beta_post = trace.posterior["beta"].values       # (chains, draws, basins, features)
    alpha_post = trace.posterior["alpha"].values      # (chains, draws, basins)
    sigma_post = trace.posterior["sigma_obs"].values  # (chains, draws, basins)

    # Flatten chains dimension
    beta_flat = beta_post.reshape(-1, *beta_post.shape[2:])
    alpha_flat = alpha_post.reshape(-1, *alpha_post.shape[2:])
    sigma_flat = sigma_post.reshape(-1, *sigma_post.shape[2:])

    total_samples = beta_flat.shape[0]
    idx = np.random.default_rng(42).choice(total_samples, n_samples, replace=False)

    n_test = X_test.shape[0]
    predictions_log = np.zeros((n_samples, n_test))

    for i, s in enumerate(idx):
        mu = alpha_flat[s, basin_idx] + X_test @ beta_flat[s, basin_idx]
        noise = np.random.default_rng(s).normal(0, sigma_flat[s, basin_idx], n_test)
        predictions_log[i] = mu + noise

    # Back-transform from log scale
    predictions = np.exp(predictions_log) - LOG_EPSILON
    predictions = np.maximum(predictions, 0)  # Streamflow can't be negative

    return {
        "mean": np.mean(predictions, axis=0),
        "median": np.median(predictions, axis=0),
        "q05": np.percentile(predictions, 5, axis=0),
        "q95": np.percentile(predictions, 95, axis=0),
        "q25": np.percentile(predictions, 25, axis=0),
        "q75": np.percentile(predictions, 75, axis=0),
        "samples_log": predictions_log,
        "samples": predictions,
    }


def experiment_a(trace, test_data_dict):
    """
    Experiment A: Overall predictive accuracy — BHM vs SAC-SMA.
    """
    print(f"\n{'='*60}")
    print("EXPERIMENT A: BHM vs SAC-SMA Benchmark")
    print(f"{'='*60}")

    results = {}
    header = f"{'Basin':<12} {'BHM_NSE':>8} {'SAC_NSE':>8} {'BHM_KGE':>8} {'SAC_KGE':>8} {'BHM_RMSE':>9}"
    print(f"\n{header}")
    print("-" * len(header))

    for basin_id in BASIN_IDS:
        data = test_data_dict.get(basin_id)
        if data is None:
            continue

        pred = predict_bhm(trace, data["X_test_scaled"], data["basin_idx"])

        bhm_nse = compute_nse(data["y_test"], pred["mean"])
        bhm_kge = compute_kge(data["y_test"], pred["mean"])
        bhm_rmse = compute_rmse(data["y_test"], pred["mean"])
        bhm_pbias = compute_pbias(data["y_test"], pred["mean"])

        sac_nse = sac_kge = np.nan
        if data["sacsma"] is not None:
            sac_nse = compute_nse(data["y_test"], data["sacsma"])
            sac_kge = compute_kge(data["y_test"], data["sacsma"])

        results[basin_id] = {
            "BHM_NSE": bhm_nse, "BHM_KGE": bhm_kge,
            "BHM_RMSE": bhm_rmse, "BHM_PBIAS": bhm_pbias,
            "SACSMA_NSE": sac_nse, "SACSMA_KGE": sac_kge,
            "predictions": pred,
            "test_dates": data["test_dates"],
            "y_test": data["y_test"],
            "sacsma": data["sacsma"],
        }

        print(f"{basin_id:<12} {bhm_nse:>8.3f} {sac_nse:>8.3f} "
              f"{bhm_kge:>8.3f} {sac_kge:>8.3f} {bhm_rmse:>9.2f}")

    return results


def experiment_b(results_a):
    """
    Experiment B: Uncertainty quantification quality.
    Compute prediction interval coverage and CRPS.
    """
    print(f"\n{'='*60}")
    print("EXPERIMENT B: Uncertainty Quantification Quality")
    print(f"{'='*60}")

    # Compute coverage at multiple nominal levels
    nominal_levels = [10, 20, 30, 40, 50, 60, 70, 80, 90]

    all_coverages = {level: [] for level in nominal_levels}
    basin_results = {}

    header = f"{'Basin':<12} {'90%_Cov':>8} {'50%_Cov':>8} {'CRPS':>8} {'Sharpness':>10}"
    print(f"\n{header}")
    print("-" * len(header))

    for basin_id, res in results_a.items():
        pred = res["predictions"]
        y_test = res["y_test"]

        # 90% CI coverage
        cov_90 = compute_coverage(y_test, pred["q05"], pred["q95"])

        # 50% CI coverage
        cov_50 = compute_coverage(y_test, pred["q25"], pred["q75"])

        # CRPS
        crps = compute_crps(y_test, pred["samples"])

        # Sharpness (width of 90% CI)
        sharp = compute_sharpness(pred["q05"], pred["q95"])

        basin_results[basin_id] = {
            "coverage_90": cov_90, "coverage_50": cov_50,
            "crps": crps, "sharpness": sharp,
        }

        print(f"{basin_id:<12} {cov_90:>7.1f}% {cov_50:>7.1f}% "
              f"{crps:>8.3f} {sharp:>10.2f}")

        # Compute coverage at all nominal levels for reliability diagram
        for level in nominal_levels:
            half = level / 2.0
            q_lo = np.percentile(pred["samples"], 50 - half, axis=0)
            q_hi = np.percentile(pred["samples"], 50 + half, axis=0)
            cov = compute_coverage(y_test, q_lo, q_hi)
            all_coverages[level].append(cov)

    # Average across basins for reliability diagram
    avg_coverages = [np.mean(all_coverages[level]) for level in nominal_levels]

    print(f"\nMean 90% CI coverage across basins: {np.mean([r['coverage_90'] for r in basin_results.values()]):.1f}%")
    print(f"(Target: 85-95% for well-calibrated uncertainty)")

    return basin_results, nominal_levels, avg_coverages


def experiment_c(trace, test_data_dict):
    """
    Experiment C: Hierarchical pooling advantage for data-sparse basins.

    Compares:
      1. Full BHM (hierarchical pooling from all basins)
      2. No-pooling BHM (use only global mean, ignore hierarchy)
      3. SAC-SMA (if available)
    """
    print(f"\n{'='*60}")
    print("EXPERIMENT C: Hierarchical Pooling vs No-Pooling")
    print(f"{'='*60}")
    print(f"\nData-sparse basins: {DATA_SPARSE_BASINS}")

    results = {}

    # For "no-pooling" simulation, we use the global mean parameters
    # (mu_beta, mu_alpha) instead of the basin-specific ones.
    # This simulates what would happen without hierarchical information sharing.
    mu_beta_post = trace.posterior["mu_beta"].values.reshape(-1, trace.posterior["mu_beta"].shape[-1])
    mu_alpha_post = trace.posterior["mu_alpha"].values.reshape(-1)
    sigma_obs_post = trace.posterior["sigma_obs"].values.reshape(-1, trace.posterior["sigma_obs"].shape[-1])

    header = f"{'Basin':<12} {'Full_BHM':>9} {'No_Pool':>8} {'SAC-SMA':>8} {'Advantage':>10}"
    print(f"\n{header}")
    print("-" * len(header))

    for basin_id in DATA_SPARSE_BASINS:
        data = test_data_dict.get(basin_id)
        if data is None:
            print(f"  {basin_id}: Test data not available, skipping.")
            continue

        X_test = data["X_test_scaled"]
        y_test = data["y_test"]
        basin_idx = data["basin_idx"]

        # Full BHM prediction (using basin-specific parameters)
        pred_full = predict_bhm(trace, X_test, basin_idx)
        nse_full = compute_nse(y_test, pred_full["mean"])

        # No-pooling prediction (using global mean only)
        n_samples = min(N_POSTERIOR_SAMPLES, len(mu_beta_post))
        rng = np.random.default_rng(42)
        idx = rng.choice(len(mu_beta_post), n_samples, replace=False)

        nopool_preds = np.zeros((n_samples, len(y_test)))
        for i, s in enumerate(idx):
            mu = mu_alpha_post[s] + X_test @ mu_beta_post[s]
            avg_sigma = np.mean(sigma_obs_post[s])
            noise = rng.normal(0, avg_sigma, len(y_test))
            log_pred = np.clip(mu + noise, -10, 10)  # Prevent exp overflow
            nopool_preds[i] = np.exp(log_pred) - LOG_EPSILON

        nopool_preds = np.maximum(nopool_preds, 0)
        nopool_mean = np.mean(nopool_preds, axis=0)
        # Guard against any residual NaN/Inf before computing NSE
        valid = np.isfinite(nopool_mean) & np.isfinite(y_test)
        nse_nopool = compute_nse(y_test[valid], nopool_mean[valid]) if valid.sum() > 10 else np.nan

        # SAC-SMA
        nse_sacsma = np.nan
        if data["sacsma"] is not None:
            nse_sacsma = compute_nse(y_test, data["sacsma"])

        advantage = nse_full - nse_nopool

        results[basin_id] = {
            "nse_full": nse_full,
            "nse_nopool": nse_nopool,
            "nse_sacsma": nse_sacsma,
            "advantage": advantage,
        }

        print(f"{basin_id:<12} {nse_full:>9.3f} {nse_nopool:>8.3f} "
              f"{nse_sacsma:>8.3f} {advantage:>+9.3f}")

    print(f"\nPositive advantage = hierarchical pooling helps the data-sparse basin")

    return results


def main():
    print("=" * 60)
    print("Step 4: Run Validation Experiments")
    print("=" * 60)

    # Load trace
    print("\nLoading MCMC trace...")
    trace = load_trace()
    print("  Trace loaded.")

    # Load test data for all basins
    print("\nLoading test data...")
    test_data = {}
    for basin_id in BASIN_IDS:
        data = load_test_data(basin_id)
        if data is not None:
            test_data[basin_id] = data
            print(f"  {basin_id}: {len(data['y_test'])} test days")
        else:
            print(f"  {basin_id}: Not found, skipping")

    # Run experiments
    results_a = experiment_a(trace, test_data)
    results_b, nominal_levels, avg_coverages = experiment_b(results_a)
    results_c = experiment_c(trace, test_data)

    # Save all results
    results_path = os.path.join(OUTPUT_DIR, "experiment_results.pkl")
    all_results = {
        "experiment_a": results_a,
        "experiment_b": results_b,
        "experiment_b_reliability": (nominal_levels, avg_coverages),
        "experiment_c": results_c,
    }
    with open(results_path, "wb") as f:
        pickle.dump(all_results, f)

    print(f"\nAll results saved to: {results_path}")
    print("Proceed to: python 05_generate_figures.py")


if __name__ == "__main__":
    main()
