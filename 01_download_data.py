"""
01_download_data.py — Download the CAMELS dataset.

CAMELS (Catchment Attributes and Meteorology for Large-sample Studies)
is now hosted on Zenodo (DOI: 10.5065/D6MW2F4D → zenodo.org/records/15529996).

Downloads:
  1. basin_timeseries_v1p2_metForcing_obsFlow.zip  — forcing + streamflow (3.4 GB)
  2. basin_timeseries_v1p2_modelOutput_daymet.zip  — SAC-SMA benchmark (4.2 GB)
  3. Individual attribute txt files                 — catchment attributes (~600 kB)

Total download: ~7.6 GB compressed; ~14 GB extracted.

The zips extract into basin_dataset_public_v1p2/ which is the configured CAMELS_DIR.
"""

import os
import sys
import requests
import zipfile
import tarfile
from tqdm import tqdm
from config import CAMELS_DIR, DATA_DIR


ZENODO_BASE = "https://zenodo.org/records/15529996/files"

# Main zip archives (extracted directly into DATA_DIR/camels/)
CAMELS_ZIPS = {
    "forcing_and_streamflow": (
        f"{ZENODO_BASE}/basin_timeseries_v1p2_metForcing_obsFlow.zip?download=1"
    ),
    "model_output": (
        f"{ZENODO_BASE}/basin_timeseries_v1p2_modelOutput_daymet.zip?download=1"
    ),
}

# Individual attribute txt files (downloaded directly into CAMELS_DIR/camels_attributes_v2.0/)
CAMELS_ATTR_FILES = [
    "camels_topo.txt",
    "camels_clim.txt",
    "camels_soil.txt",
    "camels_vege.txt",
    "camels_hydro.txt",
    "camels_geol.txt",
    "camels_name.txt",
]


def download_file(url, dest_path, desc="Downloading"):
    """Download a file with progress bar."""
    try:
        response = requests.get(url, stream=True, timeout=30)
        response.raise_for_status()
    except (requests.exceptions.RequestException, Exception) as e:
        print(f"  Download failed: {e}")
        return False

    total_size = int(response.headers.get("content-length", 0))

    with open(dest_path, "wb") as f:
        with tqdm(total=total_size, unit="iB", unit_scale=True, desc=desc) as pbar:
            for chunk in response.iter_content(chunk_size=8192):
                size = f.write(chunk)
                pbar.update(size)

    return True


def extract_archive(filepath, dest_dir):
    """Extract zip or tar.gz archive."""
    print(f"  Extracting {os.path.basename(filepath)}...")

    if filepath.endswith(".zip"):
        with zipfile.ZipFile(filepath, "r") as zf:
            zf.extractall(dest_dir)
    elif filepath.endswith(".tar.gz") or filepath.endswith(".tgz"):
        with tarfile.open(filepath, "r:gz") as tf:
            tf.extractall(dest_dir)
    else:
        print(f"  Unknown archive format: {filepath}")
        return False

    return True


def print_manual_instructions():
    """Print manual download instructions if automatic download fails."""
    print("\n" + "=" * 70)
    print("MANUAL DOWNLOAD INSTRUCTIONS")
    print("=" * 70)
    print("""
The CAMELS dataset requires manual download from NCAR.
Please follow these steps:

1. Go to: https://gdex.ucar.edu/dataset/camels.html

2. Download these files:
   a) basin_mean_forcing_daymet.zip    (meteorological forcing)
   b) usgs_streamflow.zip              (observed streamflow)
   c) camels_attributes_v2.0.zip       (catchment attributes)
   d) model_output_daymet.zip          (SAC-SMA benchmark)

3. Place the ZIP files in:
   {data_dir}

4. Extract them into:
   {camels_dir}

   The final directory structure should look like:
   {camels_dir}/
     basin_mean_forcing/daymet/
       01/
         01013500_lump_cida_forcing_leap.txt
         ...
     usgs_streamflow/
       01/
         01013500_streamflow_qc.txt
         ...
     camels_attributes_v2.0/
       camels_topo.txt
       camels_clim.txt
       ...
     model_output/flow_timeseries/daymet/
       01/
         01013500_05_model_output.txt
         ...

5. Then re-run: python 02_feature_engineering.py
""".format(data_dir=DATA_DIR, camels_dir=CAMELS_DIR))


def check_existing_data():
    """Check if CAMELS data already exists."""
    required_dirs = [
        os.path.join(CAMELS_DIR, "usgs_streamflow"),
        os.path.join(CAMELS_DIR, "basin_mean_forcing"),
    ]

    for d in required_dirs:
        if os.path.exists(d):
            # Check if there are actual data files
            for root, dirs, files in os.walk(d):
                if any(f.endswith(".txt") for f in files):
                    return True
    return False


def main():
    print("=" * 60)
    print("CAMELS Dataset Download")
    print("=" * 60)

    if check_existing_data():
        print("\nCAMELS data already found in:")
        print(f"  {CAMELS_DIR}")
        print("Skipping download. Delete the folder to re-download.")
        return

    os.makedirs(CAMELS_DIR, exist_ok=True)

    # Attempt automatic download
    print("\nAttempting automatic download from NCAR...")
    print("(This may fail if NCAR requires authentication)\n")

    success_count = 0
    for name, url in CAMELS_URLS.items():
        filename = url.split("/")[-1]
        dest = os.path.join(DATA_DIR, filename)

        print(f"\n--- {name} ---")

        if os.path.exists(dest):
            print(f"  {filename} already downloaded.")
        else:
            ok = download_file(url, dest, desc=f"  {filename}")
            if not ok:
                print(f"  Failed to download {name}.")
                continue

        # Extract
        if extract_archive(dest, CAMELS_DIR):
            success_count += 1
            # Clean up zip
            # os.remove(dest)  # Uncomment to delete ZIPs after extraction

    if success_count < 2:
        print("\nAutomatic download incomplete.")
        print_manual_instructions()
    else:
        print(f"\nSuccessfully downloaded and extracted {success_count} components.")
        print(f"Data location: {CAMELS_DIR}")

    # Verify
    if check_existing_data():
        print("\nData verification: PASSED")
    else:
        print("\nData verification: FAILED — see manual instructions above.")
        print_manual_instructions()


if __name__ == "__main__":
    main()
