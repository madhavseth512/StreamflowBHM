"""
plotting.py — All visualization functions for the BHM streamflow project.

Generates publication-quality figures for the report and presentation.
"""

import numpy as np
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
import os
from config import (
    OUTPUT_DIR, FIGURE_DPI, FIGURE_FORMAT,
    COLOR_OBSERVED, COLOR_BHM_MEAN, COLOR_BHM_CI,
    COLOR_SACSMA, COLOR_NOPOOLING,
)

plt.rcParams.update({
    "font.family": "serif",
    "font.size": 11,
    "axes.labelsize": 12,
    "axes.titlesize": 13,
    "legend.fontsize": 10,
    "figure.dpi": 100,
})


def plot_hydrograph(dates, Q_obs, Q_bhm_mean, Q_bhm_q05, Q_bhm_q95,
                    Q_sacsma=None, basin_id="", nse_bhm=None, nse_sacsma=None,
                    filename=None):
    """
    Plot observed vs BHM predicted hydrograph with uncertainty bands.
    Optionally overlay SAC-SMA benchmark.
    """
    fig, ax = plt.subplots(figsize=(14, 4.5))

    # BHM 90% credible interval
    ax.fill_between(dates, Q_bhm_q05, Q_bhm_q95,
                    alpha=0.35, color=COLOR_BHM_CI, label="BHM 90% CI", zorder=1)

    # Observed
    ax.plot(dates, Q_obs, color=COLOR_OBSERVED, linewidth=0.7,
            label="Observed", zorder=3)

    # BHM mean prediction
    ax.plot(dates, Q_bhm_mean, color=COLOR_BHM_MEAN, linewidth=0.7,
            label="BHM mean", zorder=2)

    # SAC-SMA benchmark (if available)
    if Q_sacsma is not None:
        ax.plot(dates, Q_sacsma, color=COLOR_SACSMA, linewidth=0.7,
                linestyle="--", label="SAC-SMA", zorder=2)

    # Labels and formatting
    title = f"Basin {basin_id}"
    if nse_bhm is not None:
        title += f"  |  NSE: BHM={nse_bhm:.3f}"
    if nse_sacsma is not None:
        title += f", SAC-SMA={nse_sacsma:.3f}"

    ax.set_title(title)
    ax.set_xlabel("Date")
    ax.set_ylabel("Streamflow")
    ax.legend(loc="upper right", framealpha=0.9)
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y-%m"))
    ax.xaxis.set_major_locator(mdates.YearLocator())
    plt.xticks(rotation=30)
    ax.set_xlim(dates[0], dates[-1])
    ax.set_ylim(bottom=0)
    plt.tight_layout()

    if filename:
        filepath = os.path.join(OUTPUT_DIR, filename)
        fig.savefig(filepath, dpi=FIGURE_DPI, bbox_inches="tight")
        print(f"  Saved: {filepath}")

    plt.close(fig)
    return fig


def plot_performance_bars(results_dict, metric="NSE", filename=None):
    """
    Grouped bar chart comparing BHM vs SAC-SMA across basins.

    Parameters
    ----------
    results_dict : dict
        {basin_id: {"BHM_NSE": ..., "SACSMA_NSE": ..., ...}}
    metric : str
        Which metric to plot ("NSE", "KGE", "RMSE").
    """
    basins = list(results_dict.keys())
    bhm_vals = [results_dict[b].get(f"BHM_{metric}", np.nan) for b in basins]
    sacsma_vals = [results_dict[b].get(f"SACSMA_{metric}", np.nan) for b in basins]

    x = np.arange(len(basins))
    width = 0.35

    fig, ax = plt.subplots(figsize=(12, 5))
    bars1 = ax.bar(x - width / 2, bhm_vals, width,
                   label="BHM", color=COLOR_BHM_MEAN, alpha=0.85)
    bars2 = ax.bar(x + width / 2, sacsma_vals, width,
                   label="SAC-SMA", color=COLOR_SACSMA, alpha=0.85)

    ax.set_xlabel("Basin ID")
    ax.set_ylabel(metric)
    ax.set_title(f"Model performance comparison — {metric}")
    ax.set_xticks(x)
    ax.set_xticklabels(basins, rotation=45, ha="right")
    ax.legend()

    if metric in ("NSE", "KGE"):
        ax.axhline(y=0, color="gray", linestyle="--", linewidth=0.5)
        all_vals = [v for v in bhm_vals + sacsma_vals if np.isfinite(v)]
        floor = min(all_vals + [0]) if all_vals else 0
        ax.set_ylim(bottom=floor - 0.1)

    plt.tight_layout()

    if filename:
        filepath = os.path.join(OUTPUT_DIR, filename)
        fig.savefig(filepath, dpi=FIGURE_DPI, bbox_inches="tight")
        print(f"  Saved: {filepath}")

    plt.close(fig)
    return fig


def plot_reliability_diagram(coverages_nominal, coverages_actual, filename=None):
    """
    Reliability diagram: nominal vs actual prediction interval coverage.

    A well-calibrated model falls on the 1:1 diagonal.

    Parameters
    ----------
    coverages_nominal : list of float
        Nominal coverage levels (e.g., [10, 20, ..., 90]).
    coverages_actual : list of float
        Actual observed coverage at each nominal level.
    """
    fig, ax = plt.subplots(figsize=(6, 6))

    # Perfect calibration line
    ax.plot([0, 100], [0, 100], "k--", linewidth=0.8, label="Perfect calibration")

    # Acceptable range (±5%)
    ax.fill_between([0, 100], [0, 100], [5, 105],
                    alpha=0.1, color="gray", label="±5% tolerance")
    ax.fill_between([0, 100], [-5, 95], [0, 100],
                    alpha=0.1, color="gray")

    # Actual coverage
    ax.plot(coverages_nominal, coverages_actual, "o-",
            color=COLOR_BHM_MEAN, markersize=6, linewidth=1.5,
            label="BHM coverage")

    ax.set_xlabel("Nominal coverage (%)")
    ax.set_ylabel("Actual coverage (%)")
    ax.set_title("Reliability diagram — BHM uncertainty calibration")
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 100)
    ax.set_aspect("equal")
    ax.legend(loc="lower right")
    plt.tight_layout()

    if filename:
        filepath = os.path.join(OUTPUT_DIR, filename)
        fig.savefig(filepath, dpi=FIGURE_DPI, bbox_inches="tight")
        print(f"  Saved: {filepath}")

    plt.close(fig)
    return fig


def plot_pooling_comparison(basins, nse_full, nse_nopool, nse_sacsma=None,
                           filename=None):
    """
    Bar chart comparing full hierarchical BHM vs no-pooling BHM
    vs SAC-SMA for data-sparse basins (Experiment C).
    """
    x = np.arange(len(basins))
    width = 0.25

    fig, ax = plt.subplots(figsize=(8, 5))
    ax.bar(x - width, nse_full, width,
           label="BHM (hierarchical)", color=COLOR_BHM_MEAN, alpha=0.85)
    ax.bar(x, nse_nopool, width,
           label="BHM (no pooling)", color=COLOR_NOPOOLING, alpha=0.85)
    if nse_sacsma is not None:
        ax.bar(x + width, nse_sacsma, width,
               label="SAC-SMA", color=COLOR_SACSMA, alpha=0.85)

    ax.set_xlabel("Basin ID")
    ax.set_ylabel("NSE")
    ax.set_title("Experiment C — Hierarchical pooling advantage (data-sparse basins)")
    ax.set_xticks(x)
    ax.set_xticklabels(basins, rotation=45, ha="right")
    ax.legend()
    ax.axhline(y=0, color="gray", linestyle="--", linewidth=0.5)
    plt.tight_layout()

    if filename:
        filepath = os.path.join(OUTPUT_DIR, filename)
        fig.savefig(filepath, dpi=FIGURE_DPI, bbox_inches="tight")
        print(f"  Saved: {filepath}")

    plt.close(fig)
    return fig


def plot_posterior_distributions(trace, var_names=None, filename=None):
    """Plot posterior distributions of key hyperparameters using ArviZ."""
    import arviz as az

    if var_names is None:
        var_names = ["mu_beta", "sigma_beta", "mu_alpha", "sigma_alpha"]

    # ArviZ creates its own figure internally — do NOT create one beforehand
    az.plot_posterior(trace, var_names=var_names, figsize=(14, 8), textsize=10)
    fig = plt.gcf()  # grab the figure ArviZ just created
    plt.suptitle("Posterior distributions of hyperparameters", y=1.02)
    plt.tight_layout()

    if filename:
        filepath = os.path.join(OUTPUT_DIR, filename)
        fig.savefig(filepath, dpi=FIGURE_DPI, bbox_inches="tight")
        print(f"  Saved: {filepath}")

    plt.close(fig)
    return fig


def plot_trace_diagnostics(trace, var_names=None, filename=None):
    """Plot MCMC trace plots for convergence visual inspection."""
    import arviz as az

    if var_names is None:
        var_names = ["mu_beta", "sigma_beta"]

    # ArviZ creates its own figure internally — do NOT create one beforehand
    az.plot_trace(trace, var_names=var_names, figsize=(14, 10))
    fig = plt.gcf()  # grab the figure ArviZ just created
    plt.suptitle("MCMC trace plots — check that chains are mixing well", y=1.02)
    plt.tight_layout()

    if filename:
        filepath = os.path.join(OUTPUT_DIR, filename)
        fig.savefig(filepath, dpi=FIGURE_DPI, bbox_inches="tight")
        print(f"  Saved: {filepath}")

    plt.close(fig)
    return fig
