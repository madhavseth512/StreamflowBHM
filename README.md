# Bayesian Hierarchical Model for Daily Streamflow Forecasting

**Course Project — Statistical and Machine Learning Methods for Hydro-Climatology**  
Department of Civil Engineering, IIT Kharagpur

---

## Overview

This project implements a **Bayesian Hierarchical Model (BHM)** for daily streamflow forecasting across 10 CAMELS basins spanning a broad hydroclimatic gradient — from humid New England rivers to flashy semi-arid Texas streams to snow-dominated Rocky Mountain headwaters. The BHM is trained via MCMC (NUTS sampler, PyMC 5) and validated against the SAC-SMA physically-based benchmark bundled with the CAMELS dataset.

The central research questions are:
1. Can a probabilistic linear BHM produce well-calibrated uncertainty estimates even when point predictions are imperfect?
2. Does hierarchical partial pooling provide a measurable advantage for data-sparse basins?
3. How does a data-driven BHM compare against a physics-based model across contrasting hydroclimatic regimes?

---

## Key Results

### MCMC Training

| Setting | Value |
|---|---|
| Chains | 4 |
| Tuning steps | 1,500 (discarded) |
| Posterior draws | 2,000 per chain = **8,000 total** |
| Max R-hat | **1.0000** (perfect convergence) |
| Min ESS (bulk) | **1,464** (well above 400 threshold) |
| Divergences | 1 (negligible) |
| Training samples | 38,716 daily observations |

All four chains converged to identical posteriors (R-hat = 1.0), validating the MCMC results.

---

### Experiment A — Point Prediction Accuracy (BHM vs SAC-SMA)

| Basin | Climate | BHM NSE | SAC-SMA NSE | BHM KGE | SAC-SMA KGE |
|---|---|---|---|---|---|
| 01013500 — Fish River, ME | Humid | −0.58 | **0.803** | 0.021 | **0.840** |
| 01030500 — Mattawamkeag R., ME | Humid | −8.25 | **0.756** | −1.741 | **0.743** |
| 02064000 — Falling River, VA | Humid | −0.04 | **0.554** | 0.428 | **0.520** |
| 06043500 — Gallatin River, MT | Mountain | −1.66 | **0.873** | −0.364 | **0.887** |
| 07056000 — Buffalo River, AR | Semi-arid | −218.1 | **0.877** | −13.598 | **0.899** |
| 08171300 — Blanco River, TX | Semi-arid | −2.14 | 0.377 | −2.155 | −1.663 |
| 09510200 — Wet Bottom Creek, AZ | Snow/Arid | **0.204** | 0.108 | **0.049** | −0.061 |
| 11264500 — Merced River, CA | Snow | −2.72 | **0.806** | −0.730 | **0.814** |
| 14301000 — Nehalem River, OR | Data-sparse | 0.726 | **0.869** | **0.831** | 0.711 |
| 03015500 — Brokenstraw Ck., PA | Data-sparse | −5.00 | **0.642** | −1.000 | **0.721** |

**Findings:**
- SAC-SMA dominates point prediction for most basins — expected, as it encodes physical water-balance equations tuned for US catchments.
- **BHM outperforms SAC-SMA for Wet Bottom Creek, AZ** (NSE: 0.204 vs 0.108; KGE: 0.049 vs −0.061) — an ephemeral arid basin where SAC-SMA's physical parameters are poorly suited. Empirical calibration adapts better.
- The extreme outlier **Buffalo River, AR (NSE = −218)** reflects the fundamental mismatch between a linear log-space model and a flashy semi-arid basin with ~100× flow spikes during storm events. The PBIAS of +271% confirms chronic overprediction during low-flow periods.
- **Blanco River, TX** is hard for both models — SAC-SMA also has KGE = −1.663 — indicating this episodic karst basin challenges even physics-based approaches.

---

### Experiment B — Uncertainty Quantification

The BHM's strongest result: **mean 90% prediction interval coverage = 90.6%** across all 10 basins (target range: 85–95%).

| Basin | 90% PI Coverage | 50% PI Coverage | CRPS |
|---|---|---|---|
| 01013500 — Fish River, ME | 96.2% | 47.2% | 0.482 |
| 01030500 — Mattawamkeag R., ME | 93.4% | 41.6% | 1.046 |
| 02064000 — Falling River, VA | 96.6% | 77.4% | 0.146 |
| 06043500 — Gallatin River, MT | 90.0% | 46.2% | 0.317 |
| 07056000 — Buffalo River, AR | 91.4% | 54.8% | 2.152 |
| 08171300 — Blanco River, TX | 81.5% | 25.3% | 0.110 |
| 09510200 — Wet Bottom Creek, AZ | 95.5% | 72.1% | 0.035 |
| 11264500 — Merced River, CA | 82.8% | 43.6% | 0.658 |
| 14301000 — Nehalem River, OR | 92.7% | 57.8% | 0.900 |
| 03015500 — Brokenstraw Ck., PA | 86.4% | 54.1% | 0.839 |
| **Mean** | **90.6%** | **52.2%** | — |

**Key insight:** Even Buffalo River (NSE = −218) achieves 91.4% coverage. The model appropriately quantifies its own uncertainty — the large inferred `sigma_obs = 1.364` (log-scale) produces wide enough intervals to bracket observations even when the mean prediction is catastrophically wrong. **A model that knows what it doesn't know is more trustworthy than an overconfident one.**

---

### Experiment C — Hierarchical Pooling vs Complete Pooling

Both "data-sparse" basins used only 5 years of training data (2006–2010) to simulate limited observations.

| Basin | Full BHM (partial pool) | Global-Mean (complete pool) | Advantage |
|---|---|---|---|
| 14301000 — Nehalem River, OR | **NSE = +0.726** | NSE = −82,801 | +82,802 |
| 03015500 — Brokenstraw Ck., PA | **NSE = −4.995** | NSE = −5,126 | +5,121 |

The global-mean baseline applies population-level parameters (μ_β, μ_α) without basin-specific adaptation. The contrast is stark: for Nehalem River, partial pooling delivers NSE = 0.726 — a "good" forecast — while the global mean completely fails. For Brokenstraw Creek, the hierarchy reduces the error from −5,126 to −5, a 1000× improvement even though the final result is still negative.

**Conclusion:** Hierarchical partial pooling provides a massive benefit for data-sparse basins by borrowing statistical strength from all 10 basins in the hierarchy.

---

### Posterior Parameter Insights

The global mean regression coefficients reveal physically interpretable patterns:

| Feature | Global Mean (μ_β) | Interpretation |
|---|---|---|
| API (Antecedent Precip. Index) | **+0.932** | Strongest predictor — antecedent soil moisture drives runoff generation |
| Q_lag1 (1-day lagged flow) | **+0.727** | Strong streamflow persistence — today predicts tomorrow |
| sin(DOY) (seasonality) | **+0.410** | Spring/summer peak signal captured |
| Q_lag3 (3-day lagged flow) | +0.333 | Multi-day persistence |
| precip_7d (7-day cumul. precip) | **−0.342** | Partial correlation negative — redundant with API |
| Global intercept (μ_α) | −0.659 | Baseline ≈ 0.51 mm/day in original scale |
| Between-basin intercept SD (σ_α) | **0.946** | High — basins differ greatly in baseline flow magnitude |
| Between-basin lag SD (σ_β[Q_lag2]) | **0.869** | Highest feature variability — basins respond to flow history very differently |

The negative partial coefficients for 3-day and 7-day cumulative precipitation are not counterintuitive — they reflect multicollinearity with the API term (which already captures antecedent moisture). The linear model distributes negative weight to the redundant features.

---

## Project Structure

```
bhm_streamflow/
├── config.py                  # All settings (paths, basins, MCMC, priors)
├── run_all.py                 # Run entire pipeline end-to-end
├── 01_download_data.py        # Download CAMELS dataset from Zenodo
├── 02_feature_engineering.py  # Feature creation, train/test split, scaling
├── 03_build_bhm.py            # BHM specification and MCMC sampling (PyMC 5)
├── 04_run_experiments.py      # Three validation experiments
├── 05_generate_figures.py     # All publication-quality figures and tables
├── utils/
│   ├── data_loader.py         # CAMELS forcing, streamflow, SAC-SMA loading
│   ├── features.py            # API, lagged flow, seasonality features
│   ├── metrics.py             # NSE, KGE, RMSE, PBIAS, CRPS, coverage
│   └── plotting.py            # Hydrographs, performance bars, reliability diagram
├── data/                      # CAMELS data (gitignored, ~3.5 GB)
├── models/                    # Saved MCMC trace (bhm_trace.nc, gitignored)
└── outputs/                   # All generated figures and results_summary.csv
```

---

## Reproducing the Results

### 1. Install dependencies
```bash
python -m venv bhm_env
# Windows:
bhm_env\Scripts\activate
# Linux/Mac:
source bhm_env/bin/activate

pip install -r requirements.txt
```

### 2. Download CAMELS dataset
```bash
python 01_download_data.py
```
Downloads ~3.5 GB from Zenodo into `data/camels/`.

### 3. Run the full pipeline
```bash
python 02_feature_engineering.py   # < 1 min
python 03_build_bhm.py             # 30-90 min (CPU) / ~10 min (GPU via NumPyro)
python 04_run_experiments.py       # ~5 min
python 05_generate_figures.py      # ~2 min
```

Or all at once:
```bash
python run_all.py
```

### Hardware used
- CPU: Intel Core i7 (training took ~55 hours on CPU)
- RAM: 16 GB
- GPU: NVIDIA RTX 3050 (CUDA-capable; GPU acceleration available via NumPyro backend)

> **Note on runtime**: The 55-hour CPU training is due to 4 parallel chains × 3,500 steps × 38,716 observations with gradient evaluation. With JAX + NumPyro on GPU, the same run takes approximately 20–40 minutes.

---

## Study Basins

10 basins selected across a hydroclimatic gradient from the CAMELS dataset (671 US basins):

| USGS ID | Name | Climate Type | Role |
|---|---|---|---|
| 01013500 | Fish River, ME | Humid | Standard |
| 01030500 | Mattawamkeag River, ME | Humid | Standard |
| 02064000 | Falling River, VA | Humid | Standard |
| 06043500 | Gallatin River, MT | Mountain semi-arid | Standard |
| 07056000 | Buffalo River, AR | Semi-arid flashy | Stress test |
| 08171300 | Blanco River, TX | Semi-arid episodic | Stress test |
| 09510200 | Wet Bottom Creek, AZ | Snow/arid ephemeral | Standard |
| 11264500 | Merced River, CA | Snow-dominated | Standard |
| 14301000 | Nehalem River, OR | Humid | Data-sparse |
| 03015500 | Brokenstraw Creek, PA | Humid | Data-sparse |

---

## Model Architecture

The BHM is a **non-centered hierarchical linear regression** in log-streamflow space:

```
log(Q_t + ε) ~ Normal(α_b + X_t · β_b, σ_obs[b])

α_b = μ_α + σ_α · α_offset_b        # Non-centered parameterization
β_b = μ_β + σ_β ⊙ β_offset_b

μ_β ~ Normal(0, 5)      # Global feature effects
σ_β ~ HalfNormal(3)     # Between-basin feature variability
μ_α ~ Normal(0, 10)     # Global intercept
σ_α ~ HalfNormal(5)     # Between-basin intercept variability
σ_obs ~ HalfNormal(2)   # Per-basin observation noise
```

**Features** (10 total, standardized): 1-day, 3-day, 7-day cumulative precipitation; 7-day mean temperature; Antecedent Precipitation Index (API, decay=0.85); 1-, 2-, 3-day lagged streamflow; sin and cos of day-of-year.

---

## Dataset

**CAMELS** (Catchment Attributes and Meteorology for Large-sample Studies)  
Newman et al. (2015), Addor et al. (2017)  
Daymet meteorological forcing, USGS observed streamflow, SAC-SMA benchmark  
Source: [Zenodo record 15529996](https://zenodo.org/records/15529996)

---

## Dependencies

| Package | Purpose |
|---|---|
| `pymc >= 5.0` | Probabilistic programming, NUTS sampler |
| `arviz` | MCMC diagnostics, posterior visualization |
| `pytensor` | PyMC computational backend |
| `numpy`, `pandas` | Data processing |
| `scikit-learn` | Feature standardization |
| `matplotlib`, `seaborn` | Visualization |
| `xarray` | NetCDF trace storage |

See `requirements.txt` for pinned versions.
