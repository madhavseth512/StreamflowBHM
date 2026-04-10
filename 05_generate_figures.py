"""
05_generate_figures.py — Generate all publication-quality figures and tables
for the report and presentation.

Figures produced:
  1. Hydrographs (obs vs BHM vs SAC-SMA) for 3 selected basins
  2. Performance bar chart (NSE and KGE across all basins)
  3. Reliability diagram (uncertainty calibration)
  4. Pooling comparison chart (Experiment C)
  5. Posterior distributions of hyperparameters
  6. MCMC trace plots
  7. Summary metrics table (CSV)
"""

import os
import sys
import pickle
import numpy as np
import pandas as pd
import arviz as az

from config import OUTPUT_DIR, MODEL_DIR, BASIN_IDS, DATA_SPARSE_BASINS
from utils.plotting import (
    plot_hydrograph, plot_performance_bars,
    plot_reliability_diagram, plot_pooling_comparison,
    plot_posterior_distributions, plot_trace_diagnostics,
)


def main():
    print("=" * 60)
    print("Step 5: Generate Figures and Tables")
    print("=" * 60)

    # Load results
    results_path = os.path.join(OUTPUT_DIR, "experiment_results.pkl")
    if not os.path.exists(results_path):
        print(f"ERROR: Results not found at {results_path}")
        print("Please run 04_run_experiments.py first.")
        sys.exit(1)

    with open(results_path, "rb") as f:
        all_results = pickle.load(f)

    results_a = all_results["experiment_a"]
    results_b = all_results["experiment_b"]
    nominal_levels, avg_coverages = all_results["experiment_b_reliability"]
    results_c = all_results["experiment_c"]

    # Load trace for posterior plots
    trace_path = os.path.join(MODEL_DIR, "bhm_trace.nc")
    trace = az.from_netcdf(trace_path) if os.path.exists(trace_path) else None

    os.makedirs(OUTPUT_DIR, exist_ok=True)

    # ============================================================
    # Figure 1: Hydrographs for selected basins
    # ============================================================
    print("\n--- Figure 1: Hydrographs ---")
    # Pick 3 basins: one good, one moderate, one data-sparse
    basins_to_plot = [b for b in BASIN_IDS[:3] if b in results_a]

    for basin_id in basins_to_plot:
        res = results_a[basin_id]
        pred = res["predictions"]
        plot_hydrograph(
            dates=res["test_dates"],
            Q_obs=res["y_test"],
            Q_bhm_mean=pred["mean"],
            Q_bhm_q05=pred["q05"],
            Q_bhm_q95=pred["q95"],
            Q_sacsma=res["sacsma"],
            basin_id=basin_id,
            nse_bhm=res["BHM_NSE"],
            nse_sacsma=res["SACSMA_NSE"],
            filename=f"hydrograph_{basin_id}.png",
        )

    # ============================================================
    # Figure 2: Performance bar charts
    # ============================================================
    print("\n--- Figure 2: Performance comparison ---")
    plot_performance_bars(results_a, metric="NSE",
                         filename="performance_NSE.png")
    plot_performance_bars(results_a, metric="KGE",
                         filename="performance_KGE.png")

    # ============================================================
    # Figure 3: Reliability diagram
    # ============================================================
    print("\n--- Figure 3: Reliability diagram ---")
    plot_reliability_diagram(nominal_levels, avg_coverages,
                            filename="reliability_diagram.png")

    # ============================================================
    # Figure 4: Pooling comparison (Experiment C)
    # ============================================================
    print("\n--- Figure 4: Pooling comparison ---")
    sparse_basins = [b for b in DATA_SPARSE_BASINS if b in results_c]
    if sparse_basins:
        nse_full = [results_c[b]["nse_full"] for b in sparse_basins]
        nse_nopool = [results_c[b]["nse_nopool"] for b in sparse_basins]
        nse_sacsma = [results_c[b]["nse_sacsma"] for b in sparse_basins]
        plot_pooling_comparison(
            sparse_basins, nse_full, nse_nopool,
            nse_sacsma=nse_sacsma,
            filename="pooling_comparison.png",
        )

    # ============================================================
    # Figure 5 & 6: Posterior distributions and trace plots
    # ============================================================
    if trace is not None:
        print("\n--- Figure 5: Posterior distributions ---")
        try:
            plot_posterior_distributions(
                trace,
                var_names=["mu_beta", "sigma_beta"],
                filename="posterior_distributions.png",
            )
        except Exception as e:
            print(f"  Warning: Could not plot posteriors: {e}")

        print("\n--- Figure 6: Trace plots ---")
        try:
            plot_trace_diagnostics(
                trace,
                var_names=["mu_beta", "sigma_beta"],
                filename="trace_plots.png",
            )
        except Exception as e:
            print(f"  Warning: Could not plot traces: {e}")

    # ============================================================
    # Table: Summary metrics (CSV)
    # ============================================================
    print("\n--- Table: Summary metrics ---")
    rows = []
    for basin_id in BASIN_IDS:
        if basin_id not in results_a:
            continue
        res_a = results_a[basin_id]
        res_b = results_b.get(basin_id, {})

        row = {
            "Basin_ID": basin_id,
            "BHM_NSE": round(res_a["BHM_NSE"], 3),
            "BHM_KGE": round(res_a["BHM_KGE"], 3),
            "BHM_RMSE": round(res_a["BHM_RMSE"], 3),
            "BHM_PBIAS": round(res_a.get("BHM_PBIAS", np.nan), 2),
            "SACSMA_NSE": round(res_a["SACSMA_NSE"], 3),
            "SACSMA_KGE": round(res_a["SACSMA_KGE"], 3),
            "Coverage_90pct": round(res_b.get("coverage_90", np.nan), 1),
            "Coverage_50pct": round(res_b.get("coverage_50", np.nan), 1),
            "CRPS": round(res_b.get("crps", np.nan), 3),
            "Data_Sparse": basin_id in DATA_SPARSE_BASINS,
        }
        rows.append(row)

    df_results = pd.DataFrame(rows)
    csv_path = os.path.join(OUTPUT_DIR, "results_summary.csv")
    df_results.to_csv(csv_path, index=False)
    print(f"\n  Results table saved to: {csv_path}")
    print(f"\n{df_results.to_string(index=False)}")

    # ============================================================
    # Summary
    # ============================================================
    print(f"\n{'='*60}")
    print(f"All outputs saved to: {OUTPUT_DIR}/")
    print(f"{'='*60}")
    print(f"\nFiles generated:")
    for f in sorted(os.listdir(OUTPUT_DIR)):
        fpath = os.path.join(OUTPUT_DIR, f)
        size = os.path.getsize(fpath)
        print(f"  {f:<40} ({size/1024:.1f} KB)")


if __name__ == "__main__":
    main()
