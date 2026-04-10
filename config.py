"""
config.py — Central configuration for the BHM Streamflow project.
All paths, basin selections, date ranges, and model settings in one place.
"""

import os

# ============================================================
# PATHS
# ============================================================
PROJECT_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(PROJECT_DIR, "data")
CAMELS_DIR = os.path.join(DATA_DIR, "camels", "basin_timeseries_v1p2_metForcing_obsFlow", "basin_dataset_public_v1p2")
MODEL_DIR = os.path.join(PROJECT_DIR, "models")
OUTPUT_DIR = os.path.join(PROJECT_DIR, "outputs")

# Create directories if they don't exist
for d in [DATA_DIR, CAMELS_DIR, MODEL_DIR, OUTPUT_DIR]:
    os.makedirs(d, exist_ok=True)

# ============================================================
# BASIN SELECTION
# ============================================================
# 10 basins across hydroclimatic gradient:
#   - 3 humid (eastern US, perennial flow)
#   - 3 semi-arid (western/central US, intermittent)
#   - 2 snow-dominated (Rocky Mountain headwaters)
#   - 2 data-sparse candidates (shorter reliable records)
#
# These are USGS gauge IDs from the CAMELS dataset (671 basins).
# You can swap these for any CAMELS basin IDs you prefer.

STUDY_BASINS = {
    # Humid basins
    "01013500": "Fish River, ME (humid)",
    "01030500": "Mattawamkeag River, ME (humid)",
    "02064000": "Falling River, VA (humid)",
    # Semi-arid basins
    "06043500": "Gallatin River, MT (semi-arid/mountain)",
    "07056000": "Buffalo River, AR (semi-arid)",
    "08171300": "Blanco River, TX (semi-arid)",
    # Snow-dominated basins
    "09510200": "Wet Bottom Creek, AZ (snow/arid)",
    "11264500": "Merced River, CA (snow-dominated)",
    # Data-sparse (still in CAMELS but we simulate sparsity
    # by using only 5 years of training data for these)
    "14301000": "Nehalem River, OR (data-sparse test)",
    "03015500": "Brokenstraw Creek, PA (data-sparse test)",
}

BASIN_IDS = list(STUDY_BASINS.keys())

# Basins where we simulate data sparsity (use only 5 years for training)
DATA_SPARSE_BASINS = ["14301000", "03015500"]

# ============================================================
# DATE RANGES
# ============================================================
# All basins share the SAME calendar window.
# Temporal split (never random — autocorrelation in streamflow).

FULL_START = "1999-01-01"
FULL_END = "2014-12-31"

TRAIN_START = "1999-01-01"
TRAIN_END = "2010-12-31"  # 12 years training

TEST_START = "2011-01-01"
TEST_END = "2014-12-31"   # 4 years testing

# For data-sparse basins, only use last 5 years of training
SPARSE_TRAIN_START = "2006-01-01"
SPARSE_TRAIN_END = "2010-12-31"

# Warmup period to skip (lagged features need lookback)
WARMUP_DAYS = 30

# ============================================================
# FEATURE ENGINEERING
# ============================================================
# Antecedent Precipitation Index decay factor
API_DECAY = 0.85

# Features to create (these column names are used throughout)
FEATURE_COLUMNS = [
    "precip_cum_1d",
    "precip_cum_3d",
    "precip_cum_7d",
    "tmean_7d",
    "API",
    "Q_lag_1",
    "Q_lag_2",
    "Q_lag_3",
    "sin_doy",
    "cos_doy",
]

# Log-transform constant (added to Q before log to handle zeros)
LOG_EPSILON = 0.01

# ============================================================
# BHM MODEL SETTINGS
# ============================================================
# MCMC sampler configuration
MCMC_CHAINS = 4
MCMC_TUNE = 1500      # Tuning (warmup) steps — discarded
MCMC_DRAWS = 2000     # Posterior samples per chain
MCMC_TARGET_ACCEPT = 0.90
MCMC_RANDOM_SEED = 42

# Prior hyperparameters
PRIOR_MU_BETA_SD = 5.0        # Normal(0, 5) for global mean coefficients
PRIOR_SIGMA_BETA_SD = 3.0     # HalfNormal(3) for between-basin variability
PRIOR_MU_ALPHA_SD = 10.0      # Normal(0, 10) for global intercept
PRIOR_SIGMA_ALPHA_SD = 5.0    # HalfNormal(5) for intercept variability
PRIOR_SIGMA_OBS_SD = 2.0      # HalfNormal(2) for observation noise

# Posterior prediction settings
N_POSTERIOR_SAMPLES = 1000  # Samples for prediction intervals

# ============================================================
# CONVERGENCE THRESHOLDS
# ============================================================
RHAT_THRESHOLD = 1.01
ESS_THRESHOLD = 400

# ============================================================
# PLOTTING
# ============================================================
FIGURE_DPI = 300
FIGURE_FORMAT = "png"
COLOR_OBSERVED = "#2C2C2A"
COLOR_BHM_MEAN = "#185FA5"
COLOR_BHM_CI = "#85B7EB"
COLOR_SACSMA = "#D85A30"
COLOR_NOPOOLING = "#534AB7"
