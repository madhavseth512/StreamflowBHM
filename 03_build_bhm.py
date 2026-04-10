"""
03_build_bhm.py — Build and train the Bayesian Hierarchical Model via MCMC.

Model structure (3 levels):
  Prior level:    mu_beta ~ Normal(0, 5),  sigma_beta ~ HalfNormal(3)
  Process level:  beta_j = mu_beta + sigma_beta * z_j,  z_j ~ Normal(0, 1)
                  (non-centered parameterization for efficient sampling)
  Data level:     log(Q_jt) ~ Normal(alpha_j + X_jt @ beta_j, sigma_j)

Trains using NUTS sampler with 4 chains, 1500 tuning steps, 2000 draws.
Performs convergence diagnostics and saves the MCMC trace.

Expected runtime: 30-90 minutes depending on hardware.
"""

import os
import sys
import numpy as np
import pickle
import pymc as pm
import arviz as az

from config import (
    DATA_DIR, MODEL_DIR, BASIN_IDS,
    MCMC_CHAINS, MCMC_TUNE, MCMC_DRAWS,
    MCMC_TARGET_ACCEPT, MCMC_RANDOM_SEED,
    PRIOR_MU_BETA_SD, PRIOR_SIGMA_BETA_SD,
    PRIOR_MU_ALPHA_SD, PRIOR_SIGMA_ALPHA_SD,
    PRIOR_SIGMA_OBS_SD,
    RHAT_THRESHOLD, ESS_THRESHOLD,
)


def load_training_data():
    """Load processed training arrays."""
    proc_dir = os.path.join(DATA_DIR, "processed")
    data = np.load(os.path.join(proc_dir, "train_data.npz"), allow_pickle=True)
    return data["X"], data["y"], data["basin_ids"]


def build_bhm(X, y, basin_ids):
    """
    Build the Bayesian Hierarchical Model in PyMC.

    Parameters
    ----------
    X : np.ndarray, shape (N, n_features)
        Standardized feature matrix (all basins concatenated).
    y : np.ndarray, shape (N,)
        Log-transformed streamflow (all basins concatenated).
    basin_ids : np.ndarray, shape (N,)
        Integer index identifying which basin each sample belongs to.

    Returns
    -------
    pm.Model
        The constructed PyMC model, ready for sampling.
    """
    n_basins = len(np.unique(basin_ids))
    n_features = X.shape[1]
    basin_idx = basin_ids.astype(int)

    print(f"\nModel dimensions:")
    print(f"  Basins: {n_basins}")
    print(f"  Features: {n_features}")
    print(f"  Total samples: {len(y)}")
    print(f"  Parameters: ~{n_basins * (n_features + 2) + 2 * n_features + 4}")

    with pm.Model() as model:
        # ========================================
        # PRIOR LEVEL — Hyperpriors
        # ========================================
        # Global mean of regression coefficients
        # (one per feature — the "typical" rainfall-runoff relationship)
        mu_beta = pm.Normal(
            "mu_beta", mu=0, sigma=PRIOR_MU_BETA_SD,
            shape=n_features
        )

        # Between-basin variability of coefficients
        # (how much individual basins deviate from the typical)
        sigma_beta = pm.HalfNormal(
            "sigma_beta", sigma=PRIOR_SIGMA_BETA_SD,
            shape=n_features
        )

        # Global intercept hyperpriors
        mu_alpha = pm.Normal(
            "mu_alpha", mu=0, sigma=PRIOR_MU_ALPHA_SD
        )
        sigma_alpha = pm.HalfNormal(
            "sigma_alpha", sigma=PRIOR_SIGMA_ALPHA_SD
        )

        # ========================================
        # PROCESS LEVEL — Site-specific parameters
        # ========================================
        # NON-CENTERED PARAMETERIZATION
        # Instead of: beta_j ~ Normal(mu_beta, sigma_beta)
        # We sample:  z_j ~ Normal(0, 1)
        # Then compute: beta_j = mu_beta + sigma_beta * z_j
        #
        # This is mathematically identical but avoids the
        # "funnel of doom" geometry that causes MCMC divergences.

        beta_offset = pm.Normal(
            "beta_offset", mu=0, sigma=1,
            shape=(n_basins, n_features)
        )
        beta = pm.Deterministic(
            "beta",
            mu_beta + sigma_beta * beta_offset
        )

        alpha_offset = pm.Normal(
            "alpha_offset", mu=0, sigma=1,
            shape=n_basins
        )
        alpha = pm.Deterministic(
            "alpha",
            mu_alpha + sigma_alpha * alpha_offset
        )

        # Per-basin observation noise
        sigma_obs = pm.HalfNormal(
            "sigma_obs", sigma=PRIOR_SIGMA_OBS_SD,
            shape=n_basins
        )

        # ========================================
        # DATA LEVEL — Likelihood
        # ========================================
        # Linear predictor: mu_jt = alpha_j + X_jt @ beta_j
        mu = alpha[basin_idx] + pm.math.sum(
            X * beta[basin_idx], axis=1
        )

        # Likelihood: log(Q) ~ Normal(mu, sigma_j)
        Q_obs = pm.Normal(
            "Q_obs",
            mu=mu,
            sigma=sigma_obs[basin_idx],
            observed=y
        )

    return model


def run_mcmc(model):
    """
    Run MCMC sampling using the NUTS sampler.

    Returns the InferenceData trace object.
    """
    print(f"\n{'='*60}")
    print(f"MCMC Sampling Configuration")
    print(f"{'='*60}")
    print(f"  Sampler: NUTS (No-U-Turn Sampler)")
    print(f"  Chains: {MCMC_CHAINS}")
    print(f"  Tuning steps: {MCMC_TUNE} (discarded)")
    print(f"  Draws per chain: {MCMC_DRAWS}")
    print(f"  Total posterior samples: {MCMC_CHAINS * MCMC_DRAWS}")
    print(f"  Target acceptance: {MCMC_TARGET_ACCEPT}")
    print(f"  Random seed: {MCMC_RANDOM_SEED}")
    print(f"\n  Starting MCMC... (this will take 30-90 minutes)")
    print(f"  Go get some chai, this is the long step.\n")

    with model:
        trace = pm.sample(
            draws=MCMC_DRAWS,
            tune=MCMC_TUNE,
            chains=MCMC_CHAINS,
            target_accept=MCMC_TARGET_ACCEPT,
            random_seed=MCMC_RANDOM_SEED,
            return_inferencedata=True,
            progressbar=True,
        )

    return trace


def check_convergence(trace):
    """
    Perform mandatory convergence diagnostics.

    Three checks:
      1. R-hat < 1.01 (chains agree)
      2. ESS > 400 (enough independent samples)
      3. 0 divergences (sampler navigated correctly)

    Returns True if all checks pass.
    """
    print(f"\n{'='*60}")
    print(f"Convergence Diagnostics")
    print(f"{'='*60}")

    passed = True

    # --- Check 1: Divergences ---
    n_divergent = int(trace.sample_stats["diverging"].sum())
    if n_divergent == 0:
        print(f"\n  Divergences: {n_divergent} — PASSED")
    else:
        print(f"\n  Divergences: {n_divergent} — FAILED")
        print(f"    Fix: Increase target_accept to 0.95 or check parameterization")
        passed = False

    # --- Check 2 & 3: R-hat and ESS ---
    summary = az.summary(
        trace,
        var_names=["mu_beta", "sigma_beta", "mu_alpha", "sigma_alpha", "sigma_obs"],
    )

    # R-hat
    max_rhat = summary["r_hat"].max()
    if max_rhat < RHAT_THRESHOLD:
        print(f"  Max R-hat: {max_rhat:.4f} — PASSED (threshold: {RHAT_THRESHOLD})")
    else:
        print(f"  Max R-hat: {max_rhat:.4f} — FAILED (threshold: {RHAT_THRESHOLD})")
        worst = summary["r_hat"].idxmax()
        print(f"    Worst parameter: {worst}")
        passed = False

    # ESS
    min_ess = summary["ess_bulk"].min()
    if min_ess >= ESS_THRESHOLD:
        print(f"  Min ESS (bulk): {min_ess:.0f} — PASSED (threshold: {ESS_THRESHOLD})")
    else:
        print(f"  Min ESS (bulk): {min_ess:.0f} — FAILED (threshold: {ESS_THRESHOLD})")
        worst = summary["ess_bulk"].idxmin()
        print(f"    Worst parameter: {worst}")
        passed = False

    # Print summary table for hyperparameters
    print(f"\n  Hyperparameter summary:")
    print(summary.to_string())

    if passed:
        print(f"\n  ALL CONVERGENCE CHECKS PASSED")
    else:
        print(f"\n  SOME CHECKS FAILED — results may be unreliable.")
        print(f"  Consider: longer tuning, higher target_accept, or fewer basins.")

    return passed


def main():
    print("=" * 60)
    print("Step 3: Build and Train Bayesian Hierarchical Model")
    print("=" * 60)

    # Load data
    print("\nLoading processed training data...")
    X, y, basin_ids = load_training_data()
    print(f"  X shape: {X.shape}")
    print(f"  y shape: {y.shape}")
    print(f"  Basins: {len(np.unique(basin_ids))}")

    # Build model
    print("\nBuilding BHM...")
    model = build_bhm(X, y, basin_ids)
    print("  Model built successfully.")

    # Run MCMC
    trace = run_mcmc(model)

    # Convergence diagnostics
    converged = check_convergence(trace)

    # Save trace — ALWAYS save, even if convergence is questionable
    trace_path = os.path.join(MODEL_DIR, "bhm_trace.nc")
    print(f"\nSaving MCMC trace to: {trace_path}")
    az.to_netcdf(trace, trace_path)
    print("  Trace saved. (You can reload with az.from_netcdf(path))")

    if not converged:
        print("\n  WARNING: Convergence checks did not fully pass.")
        print("  The trace is saved — you can inspect and decide whether")
        print("  to re-run with different settings.")

    print("\nDone. Proceed to: python 04_run_experiments.py")


if __name__ == "__main__":
    main()
