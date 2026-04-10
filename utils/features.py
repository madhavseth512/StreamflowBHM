"""
features.py — Feature engineering for the BHM streamflow project.

Creates input covariates from raw meteorological forcing and streamflow data:
  - Cumulative precipitation (1d, 3d, 7d)
  - Rolling mean temperature (7d)
  - Antecedent Precipitation Index (API)
  - Lagged streamflow (1d, 2d, 3d)
  - Seasonality encoding (sin/cos of day-of-year)
"""

import numpy as np
import pandas as pd
from config import API_DECAY, LOG_EPSILON, FEATURE_COLUMNS


def compute_api(precipitation, k=API_DECAY):
    """
    Compute the Antecedent Precipitation Index.

    API(t) = k * API(t-1) + P(t)

    This is a recursive exponential decay filter that summarizes
    recent catchment wetness. Higher k = longer memory.

    Parameters
    ----------
    precipitation : np.array or pd.Series
        Daily precipitation values (mm/day).
    k : float
        Decay factor (0 < k < 1). Default 0.85 gives ~2-week memory.

    Returns
    -------
    np.array
        API values for each timestep.
    """
    precip = np.asarray(precipitation, dtype=float)
    api = np.zeros(len(precip))
    api[0] = precip[0]
    for i in range(1, len(precip)):
        api[i] = k * api[i - 1] + precip[i]
    return api


def create_features(forcing_df, streamflow_series):
    """
    Create input features for the BHM from raw CAMELS data.

    Parameters
    ----------
    forcing_df : pd.DataFrame
        CAMELS forcing data with columns including precipitation and temperature.
    streamflow_series : pd.Series
        Daily streamflow (mm/day or cfs — units don't matter for features,
        but the log-transform assumes positive values).

    Returns
    -------
    X : pd.DataFrame
        Feature matrix with columns matching config.FEATURE_COLUMNS.
    y : pd.Series
        Raw streamflow (not log-transformed — we do that in the model).
    y_log : pd.Series
        Log-transformed streamflow: log(Q + epsilon).
    """
    df = pd.DataFrame(index=forcing_df.index)

    # --- Extract precipitation and temperature ---
    # CAMELS Daymet column names vary; handle common patterns
    precip_col = None
    tmax_col = None
    tmin_col = None

    for c in forcing_df.columns:
        cl = c.lower()
        if "prcp" in cl or "precip" in cl:
            precip_col = c
        elif "tmax" in cl:
            tmax_col = c
        elif "tmin" in cl:
            tmin_col = c

    if precip_col is None or tmax_col is None or tmin_col is None:
        # Fallback to positional (Daymet standard order after date columns)
        numeric_cols = forcing_df.select_dtypes(include=[np.number]).columns
        if len(numeric_cols) >= 6:
            precip_col = numeric_cols[1]  # prcp is typically 2nd numeric
            tmax_col = numeric_cols[4]    # tmax is typically 5th
            tmin_col = numeric_cols[5]    # tmin is typically 6th

    df["precip"] = forcing_df[precip_col].values
    df["tmax"] = forcing_df[tmax_col].values
    df["tmin"] = forcing_df[tmin_col].values
    df["tmean"] = (df["tmax"] + df["tmin"]) / 2.0

    # Align streamflow with forcing dates
    df["Q"] = streamflow_series.reindex(df.index)

    # --- Meteorological features ---

    # Cumulative precipitation over 1, 3, 7 days
    df["precip_cum_1d"] = df["precip"].rolling(1, min_periods=1).sum()
    df["precip_cum_3d"] = df["precip"].rolling(3, min_periods=1).sum()
    df["precip_cum_7d"] = df["precip"].rolling(7, min_periods=1).sum()

    # Rolling mean temperature over 7 days
    df["tmean_7d"] = df["tmean"].rolling(7, min_periods=1).mean()

    # Antecedent Precipitation Index
    df["API"] = compute_api(df["precip"].fillna(0).values, k=API_DECAY)

    # --- Hydrological features ---

    # Lagged streamflow (most predictive features)
    df["Q_lag_1"] = df["Q"].shift(1)
    df["Q_lag_2"] = df["Q"].shift(2)
    df["Q_lag_3"] = df["Q"].shift(3)

    # --- Seasonality encoding ---
    doy = df.index.dayofyear
    df["sin_doy"] = np.sin(2 * np.pi * doy / 365.25)
    df["cos_doy"] = np.cos(2 * np.pi * doy / 365.25)

    # --- Log-transform target ---
    df["Q_log"] = np.log(df["Q"] + LOG_EPSILON)

    # --- Drop rows with NaN from rolling/lag operations ---
    df.dropna(subset=FEATURE_COLUMNS + ["Q", "Q_log"], inplace=True)

    X = df[FEATURE_COLUMNS].copy()
    y = df["Q"].copy()
    y_log = df["Q_log"].copy()

    return X, y, y_log
