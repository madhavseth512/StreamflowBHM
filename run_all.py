"""
run_all.py — Execute the entire BHM streamflow pipeline end-to-end.

Steps:
  1. Download CAMELS dataset
  2. Feature engineering
  3. Build and train BHM (MCMC)
  4. Run validation experiments
  5. Generate figures and tables

Usage:
  python run_all.py           # Run everything
  python run_all.py --skip-download  # Skip data download
  python run_all.py --from 3  # Resume from step 3 (model training)
"""

import sys
import time
import argparse


def run_step(step_num, name, module_name):
    """Run a pipeline step and report timing."""
    print(f"\n{'#'*60}")
    print(f"# STEP {step_num}: {name}")
    print(f"{'#'*60}\n")

    start = time.time()

    try:
        # Import and run the step's main function
        module = __import__(module_name)
        module.main()
    except SystemExit:
        print(f"\n  Step {step_num} exited (may need manual intervention).")
        return False
    except Exception as e:
        print(f"\n  ERROR in step {step_num}: {e}")
        import traceback
        traceback.print_exc()
        return False

    elapsed = time.time() - start
    mins, secs = divmod(int(elapsed), 60)
    print(f"\n  Step {step_num} completed in {mins}m {secs}s")
    return True


def main():
    parser = argparse.ArgumentParser(description="Run BHM streamflow pipeline")
    parser.add_argument("--skip-download", action="store_true",
                        help="Skip data download step")
    parser.add_argument("--from", dest="from_step", type=int, default=1,
                        help="Start from this step number (1-5)")
    args = parser.parse_args()

    steps = [
        (1, "Download CAMELS Data", "01_download_data"),
        (2, "Feature Engineering", "02_feature_engineering"),
        (3, "Build & Train BHM (MCMC)", "03_build_bhm"),
        (4, "Run Validation Experiments", "04_run_experiments"),
        (5, "Generate Figures & Tables", "05_generate_figures"),
    ]

    print("=" * 60)
    print("BHM STREAMFLOW — Full Pipeline")
    print("=" * 60)

    total_start = time.time()

    for step_num, name, module in steps:
        if step_num < args.from_step:
            print(f"\n  Skipping step {step_num}: {name}")
            continue
        if step_num == 1 and args.skip_download:
            print(f"\n  Skipping step 1: Download (--skip-download)")
            continue

        success = run_step(step_num, name, module)
        if not success and step_num <= 3:
            print(f"\n  Pipeline stopped at step {step_num}.")
            print(f"  Fix the issue and re-run with: python run_all.py --from {step_num}")
            sys.exit(1)

    total_elapsed = time.time() - total_start
    mins, secs = divmod(int(total_elapsed), 60)
    hrs, mins = divmod(mins, 60)

    print(f"\n{'='*60}")
    print(f"PIPELINE COMPLETE — Total time: {hrs}h {mins}m {secs}s")
    print(f"{'='*60}")
    print(f"\nOutputs are in the outputs/ folder.")
    print(f"MCMC trace is in the models/ folder.")
    print(f"\nNext steps:")
    print(f"  - Review figures in outputs/")
    print(f"  - Check results_summary.csv for all metrics")
    print(f"  - Bring these to Claude for report/presentation generation")


if __name__ == "__main__":
    main()
