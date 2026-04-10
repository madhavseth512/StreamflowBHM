"""
data_loader.py — Functions to load CAMELS streamflow, forcing, attributes,
and SAC-SMA benchmark simulations.

CAMELS directory structure (after download):
  camels/
    basin_mean_forcing/daymet/          <- meteorological forcings
      01/
        01013500_lump_cida_forcing_leap.txt
      02/
        02064000_lump_cida_forcing_leap.txt
      ...
    usgs_streamflow/                    <- observed streamflow
      01/
        01013500_streamflow_qc.txt
      ...
    camels_attributes_v2.0/             <- static catchment attributes
      camels_topo.txt
      camels_clim.txt
      ...
    model_output/flow_timeseries/daymet/ <- SAC-SMA benchmark outputs
      01/
        01013500_05_model_output.txt
      ...
"""

import os
import glob
import pandas as pd
import numpy as np


def _find_basin_file(base_dir, basin_id, pattern_suffix):
    """
    Find a basin's data file within the CAMELS nested directory structure.
    CAMELS organizes files into subdirectories by the first 2 digits of gauge ID.
    """
    subdir = basin_id[:2]

    # Try common directory structures
    search_patterns = [
        os.path.join(base_dir, subdir, f"{basin_id}{pattern_suffix}"),
        os.path.join(base_dir, f"{basin_id}{pattern_suffix}"),
        os.path.join(base_dir, "**", f"{basin_id}{pattern_suffix}"),
    ]

    for pattern in search_patterns:
        matches = glob.glob(pattern, recursive=True)
        if matches:
            return matches[0]

    return None


def load_camels_streamflow(camels_dir, basin_id):
    """
    Load daily USGS streamflow for a CAMELS basin.

    Parameters
    ----------
    camels_dir : str
        Path to the CAMELS root directory.
    basin_id : str
        8-digit USGS gauge ID (e.g., '01013500').

    Returns
    -------
    pd.Series
        Daily streamflow in cubic feet per second (cfs), indexed by date.
    """
    streamflow_dir = os.path.join(camels_dir, "usgs_streamflow")
    filepath = _find_basin_file(streamflow_dir, basin_id, "_streamflow_qc.txt")

    if filepath is None:
        raise FileNotFoundError(
            f"Streamflow file not found for basin {basin_id} in {streamflow_dir}"
        )

    # CAMELS streamflow format: GAGEID Year Month Day Streamflow(cfs) QC_flag
    df = pd.read_csv(
        filepath,
        sep=r"\s+",
        header=None,
        names=["basin_id", "year", "month", "day", "streamflow_cfs", "qc_flag"],
        dtype={"basin_id": str},
    )

    df["date"] = pd.to_datetime(
        df[["year", "month", "day"]].astype(int).astype(str).agg("-".join, axis=1)
    )
    df.set_index("date", inplace=True)
    df.sort_index(inplace=True)

    # Replace missing values (typically -999) with NaN
    series = df["streamflow_cfs"].copy()
    series[series < 0] = np.nan

    return series


def load_camels_forcing(camels_dir, basin_id):
    """
    Load daily meteorological forcing (Daymet) for a CAMELS basin.

    Returns DataFrame with columns:
        dayl(s), prcp(mm/day), srad(W/m2), swe(mm), tmax(C), tmin(C), vp(Pa)
    """
    forcing_dir = os.path.join(camels_dir, "basin_mean_forcing", "daymet")
    filepath = _find_basin_file(
        forcing_dir, basin_id, "_lump_cida_forcing_leap.txt"
    )

    if filepath is None:
        raise FileNotFoundError(
            f"Forcing file not found for basin {basin_id} in {forcing_dir}"
        )

    # CAMELS forcing files have 3 header lines, then space-separated data
    # Line 1: latitude of basin centroid
    # Line 2: elevation of basin
    # Line 3: area of basin
    # Then columns: Year Mnth Day Hr dayl prcp srad swe tmax tmin vp
    df = pd.read_csv(filepath, sep=r"\s+", skiprows=3)

    # Handle column naming variations
    col_map = {}
    for c in df.columns:
        cl = c.lower()
        if "year" in cl:
            col_map[c] = "Year"
        elif "mnth" in cl or "month" in cl:
            col_map[c] = "Mnth"
        elif cl == "day":
            col_map[c] = "Day"
    df.rename(columns=col_map, inplace=True)

    df["date"] = pd.to_datetime(
        df["Year"].astype(int).astype(str)
        + "-"
        + df["Mnth"].astype(int).astype(str)
        + "-"
        + df["Day"].astype(int).astype(str)
    )
    df.set_index("date", inplace=True)
    df.sort_index(inplace=True)

    return df


def load_camels_attributes(camels_dir):
    """
    Load static catchment attributes for all CAMELS basins.
    Returns a single DataFrame with gauge_id as index.
    """
    attr_dir = os.path.join(camels_dir, "camels_attributes_v2.0")

    if not os.path.exists(attr_dir):
        # Try alternative naming
        attr_dir = os.path.join(camels_dir, "camels_attributes")

    attr_files = [
        "camels_topo.txt",
        "camels_clim.txt",
        "camels_soil.txt",
        "camels_vege.txt",
        "camels_hydro.txt",
        "camels_geol.txt",
    ]

    dfs = []
    for fname in attr_files:
        fpath = os.path.join(attr_dir, fname)
        if os.path.exists(fpath):
            df = pd.read_csv(fpath, sep=";", index_col="gauge_id", dtype={"gauge_id": str})
            # Ensure index is zero-padded 8-digit string
            df.index = df.index.astype(str).str.zfill(8)
            dfs.append(df)

    if not dfs:
        raise FileNotFoundError(f"No attribute files found in {attr_dir}")

    # Concatenate, dropping duplicate columns
    combined = pd.concat(dfs, axis=1)
    combined = combined.loc[:, ~combined.columns.duplicated()]
    return combined


def load_sacsma_benchmark(camels_dir, basin_id):
    """
    Load pre-computed SAC-SMA + SNOW-17 model output from CAMELS.

    These are the benchmark physically-based model simulations from
    Newman et al. (2015). Available for all 671 CAMELS basins.

    Returns
    -------
    pd.Series
        Simulated streamflow (cfs or mm/day depending on CAMELS version),
        indexed by date.
    """
    model_dir = os.path.join(camels_dir, "model_output", "flow_timeseries", "daymet")
    filepath = _find_basin_file(model_dir, basin_id, "_05_model_output.txt")

    if filepath is None:
        # Try alternative patterns
        filepath = _find_basin_file(model_dir, basin_id, "_model_output.txt")

    if filepath is None:
        print(f"  Warning: SAC-SMA output not found for basin {basin_id}")
        return None

    # SAC-SMA output format (v1p2): YR MNTH DY HR SWE PRCP RAIM TAIR PET ET MOD_RUN OBS_RUN
    df = pd.read_csv(filepath, sep=r"\s+")

    # Normalise column names to lowercase for robustness
    df.columns = [c.strip().lower() for c in df.columns]

    # Map to standard names
    col_map = {}
    for c in df.columns:
        if c in ("yr", "year"):
            col_map[c] = "year"
        elif c in ("mnth", "month"):
            col_map[c] = "month"
        elif c in ("dy", "day"):
            col_map[c] = "day"
        elif c == "mod_run":
            col_map[c] = "mod_runoff"
        elif c == "obs_run":
            col_map[c] = "obs_runoff"
    df.rename(columns=col_map, inplace=True)

    df["date"] = pd.to_datetime(
        df[["year", "month", "day"]].astype(int).astype(str).agg("-".join, axis=1)
    )
    df.set_index("date", inplace=True)
    df.sort_index(inplace=True)

    series = df["mod_runoff"].copy()
    series[series < 0] = np.nan

    return series


def convert_cfs_to_mm(streamflow_cfs, basin_area_km2):
    """
    Convert streamflow from cubic feet per second to mm/day.

    Parameters
    ----------
    streamflow_cfs : pd.Series or np.array
        Streamflow in cfs.
    basin_area_km2 : float
        Basin area in square kilometers.

    Returns
    -------
    Streamflow in mm/day.
    """
    # 1 cfs = 0.0283168 m³/s
    # mm/day = (m³/s * 86400 s/day * 1000 mm/m) / (area_km2 * 1e6 m²/km²)
    return streamflow_cfs * 0.0283168 * 86400 / (basin_area_km2 * 1e6) * 1000
