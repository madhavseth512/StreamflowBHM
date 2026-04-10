# Bayesian Hierarchical Model for Daily Streamflow Forecasting

## Course Project: Statistical and Machine Learning Methods for Water Resource Engineering
### IIT Kharagpur — Department of Civil Engineering

---

## Project Overview
This project implements a Bayesian Hierarchical Model (BHM) for forecasting daily 
streamflow across multiple catchments using the CAMELS dataset. The BHM is validated 
against pre-computed SAC-SMA physically-based model outputs bundled with CAMELS.

## Setup Instructions

### 1. Install Python (3.10 or higher recommended)

### 2. Create a virtual environment
```bash
python -m venv bhm_env
# On Windows:
bhm_env\Scripts\activate
# On Linux/Mac:
source bhm_env/bin/activate
```

### 3. Install dependencies
```bash
pip install -r requirements.txt
```

### 4. Download CAMELS dataset
```bash
python 01_download_data.py
```
This will download the CAMELS dataset (~3.5 GB) into the `data/` folder.

### 5. Run the full pipeline
```bash
# Step-by-step execution (recommended first time):
python 01_download_data.py
python 02_feature_engineering.py
python 03_build_bhm.py
python 04_run_experiments.py
python 05_generate_figures.py

# Or run everything at once:
python run_all.py
```

## Project Structure
```
bhm_streamflow/
├── README.md
├── requirements.txt
├── config.py                  # All project settings in one place
├── run_all.py                 # Run entire pipeline
├── 01_download_data.py        # Download and organize CAMELS
├── 02_feature_engineering.py  # Create features, split data
├── 03_build_bhm.py            # Build and train BHM via MCMC
├── 04_run_experiments.py      # Three validation experiments
├── 05_generate_figures.py     # All plots and tables
├── utils/
│   ├── __init__.py
│   ├── data_loader.py         # CAMELS data loading utilities
│   ├── features.py            # Feature engineering functions
│   ├── metrics.py             # NSE, KGE, RMSE, CRPS, etc.
│   └── plotting.py            # All visualization functions
├── data/                      # Downloaded CAMELS data (gitignored)
├── models/                    # Saved MCMC traces
└── outputs/                   # Figures, tables, results
```

## Expected Runtime
- Data download: 10-30 min (depends on internet speed)
- Feature engineering: < 1 min
- BHM training (MCMC): 30-90 min (depends on hardware)
- Experiments & figures: < 5 min

## Hardware Requirements
- RAM: 8 GB minimum, 16 GB recommended
- CPU: 4+ cores (MCMC runs 4 parallel chains)
- Disk: 5 GB free space for CAMELS data
- GPU: Not required (but helps if using NumPyro backend)
