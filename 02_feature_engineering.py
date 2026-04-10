"""
02_feature_engineering.py — Load CAMELS data, create features, split into
train/test, and save processed arrays for model training.

This script:
  1. Loads streamflow and forcing for each selected basin
  2. Converts streamflow to mm/day using basin area
  3. Creates 10 input features (cumulative precip, temperature, API, lags, seasonality)
  4. Applies temporal split: 1999-2010 (train) / 2011-2014 (test)
  5. Standardizes features using training-set statistics
  6. Saves everything to data/processed/ as .npz files
"""

import os
import sys
import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler
import pickle

from config import (
    CAMELS_DIR, DATA_DIR, BASIN_IDS, STUDY_BASINS,
    DATA_SPARSE_BASINS, FEATURE_COLUMNS,
    TRAIN_START, TRAIN_END, TEST_START, TEST_END,
    SPARSE_TRAIN_START, SPARSE_TRAIN_END, WARMUP_DAYS,
)
from utils.data_loader import (
    load_camels_streamflow, load_camels_forcing,
    load_camels_attributes, load_sacsma_benchmark, convert_cfs_to_mm,
)
from utils.features import create_features


def main():
    print("=" * 60)
    print("Step 2: Feature Engineering")
    print("=" * 60)

    # Output directory for processed data
    proc_dir = os.path.join(DATA_DIR, "processed")
    os.makedirs(proc_dir, exist_ok=True)

    # --- Load catchment attributes (for basin area) ---
    print("\nLoading catchment attributes...")
    try:
        attributes = load_camels_attributes(CAMELS_DIR)
        print(f"  Loaded attributes for {len(attributes)} basins.")
    except FileNotFoundError as e:
        print(f"  ERROR: {e}")
        print("  Please run 01_download_data.py first.")
        sys.exit(1)

    # --- Process each basin ---
    all_train_X = []
    all_train_y = []
    all_train_basin_idx = []
    all_test_data = {}

    scaler = StandardScaler()
    basin_metadata = {}

    print(f"\nProcessing {len(BASIN_IDS)} basins...\n")

    for i, basin_id in enumerate(BASIN_IDS):
        basin_name = STUDY_BASINS[basin_id]
        print(f"  [{i+1}/{len(BASIN_IDS)}] {basin_id} — {basin_name}")

        # Load raw data
        try:
            forcing = load_camels_forcing(CAMELS_DIR, basin_id)
            streamflow_cfs = load_camels_streamflow(CAMELS_DIR, basin_id)
        except FileNotFoundError as e:
            print(f"    SKIPPED: {e}")
            continue

        # Get basin area for unit conversion
        if basin_id in attributes.index:
            area_col = None
            for col in ["area_gages2", "area_geospa_fabric"]:
                if col in attributes.columns:
                    area_col = col
                    break

            if area_col and not np.isnan(attributes.loc[basin_id, area_col]):
                basin_area = attributes.loc[basin_id, area_col]  # km²
                streamflow = convert_cfs_to_mm(streamflow_cfs, basin_area)
                print(f"    Area: {basin_area:.1f} km², converted to mm/day")
            else:
                # If area not found, use cfs directly (less ideal but works)
                streamflow = streamflow_cfs
                basin_area = np.nan
                print(f"    Warning: Area not found, using cfs units")
        else:
            streamflow = streamflow_cfs
            basin_area = np.nan

        # Create features
        X, y, y_log = create_features(forcing, streamflow)

        # Restrict to study period
        period_mask = (X.index >= TRAIN_START) & (X.index <= TEST_END)
        X = X[period_mask]
        y = y[period_mask]
        y_log = y_log[period_mask]

        if len(X) == 0:
            print(f"    SKIPPED: No data in study period")
            continue

        print(f"    Features: {len(X)} days, {X.shape[1]} covariates")

        # --- Split into train/test ---
        train_mask = (X.index >= TRAIN_START) & (X.index <= TRAIN_END)
        test_mask = (X.index >= TEST_START) & (X.index <= TEST_END)

        # For data-sparse basins, use only last 5 years of training
        if basin_id in DATA_SPARSE_BASINS:
            sparse_mask = (X.index >= SPARSE_TRAIN_START) & (X.index <= SPARSE_TRAIN_END)
            train_mask = train_mask & sparse_mask
            print(f"    ** Data-sparse basin: using only {SPARSE_TRAIN_START} to {SPARSE_TRAIN_END} for training **")

        X_train = X[train_mask]
        y_train_log = y_log[train_mask]
        X_test = X[test_mask]
        y_test = y[test_mask]
        y_test_log = y_log[test_mask]

        print(f"    Train: {len(X_train)} days | Test: {len(X_test)} days")

        # Store training data (for BHM)
        all_train_X.append(X_train.values)
        all_train_y.append(y_train_log.values)
        all_train_basin_idx.append(np.full(len(X_train), i))

        # Store test data
        all_test_data[basin_id] = {
            "X_test": X_test.values,
            "y_test": y_test.values,
            "y_test_log": y_test_log.values,
            "test_dates": X_test.index.values,
            "basin_idx": i,
        }

        # Load SAC-SMA benchmark (if available)
        sacsma = load_sacsma_benchmark(CAMELS_DIR, basin_id)
        if sacsma is not None:
            # Align to test period
            sacsma_test = sacsma.reindex(X_test.index)
            all_test_data[basin_id]["sacsma"] = sacsma_test.values
            print(f"    SAC-SMA benchmark: loaded")
        else:
            all_test_data[basin_id]["sacsma"] = None
            print(f"    SAC-SMA benchmark: not available")

        basin_metadata[basin_id] = {
            "name": basin_name,
            "basin_idx": i,
            "area_km2": basin_area,
            "n_train": len(X_train),
            "n_test": len(X_test),
            "is_sparse": basin_id in DATA_SPARSE_BASINS,
        }

    # --- Concatenate all training data ---
    if not all_train_X:
        print("\nERROR: No basins were successfully processed.")
        print("Please check that CAMELS data is properly installed.")
        sys.exit(1)

    X_all = np.vstack(all_train_X)
    y_all = np.concatenate(all_train_y)
    basin_ids_all = np.concatenate(all_train_basin_idx)

    print(f"\n--- Training data summary ---")
    print(f"  Total training samples: {len(y_all)}")
    print(f"  Features per sample: {X_all.shape[1]}")
    print(f"  Number of basins: {len(np.unique(basin_ids_all))}")

    # --- Standardize features ---
    print("\nStandardizing features (fit on training data only)...")
    X_all_scaled = scaler.fit_transform(X_all)

    # Also scale test data using training statistics
    for basin_id in all_test_data:
        all_test_data[basin_id]["X_test_scaled"] = scaler.transform(
            all_test_data[basin_id]["X_test"]
        )

    # --- Save everything ---
    print("\nSaving processed data...")

    # Training arrays
    np.savez(
        os.path.join(proc_dir, "train_data.npz"),
        X=X_all_scaled,
        y=y_all,
        basin_ids=basin_ids_all,
        feature_names=FEATURE_COLUMNS,
    )

    # Test data per basin
    for basin_id, data in all_test_data.items():
        np.savez(
            os.path.join(proc_dir, f"test_{basin_id}.npz"),
            X_test_scaled=data["X_test_scaled"],
            y_test=data["y_test"],
            y_test_log=data["y_test_log"],
            test_dates=data["test_dates"],
            basin_idx=data["basin_idx"],
            sacsma=data["sacsma"] if data["sacsma"] is not None else np.array([]),
        )

    # Scaler (needed for predictions)
    with open(os.path.join(proc_dir, "scaler.pkl"), "wb") as f:
        pickle.dump(scaler, f)

    # Basin metadata
    with open(os.path.join(proc_dir, "basin_metadata.pkl"), "wb") as f:
        pickle.dump(basin_metadata, f)

    print(f"\nAll processed data saved to: {proc_dir}")
    print("Ready for model training (03_build_bhm.py)")


if __name__ == "__main__":
    main()
