#!/usr/bin/env python
"""
Wind Forecast Post-Processing — Pipeline Runner
================================================

Orchestrates all phases sequentially.  Each phase can also be run
independently (see docstring at the top of each file).

Usage:
    python run_pipeline.py              # run all phases
    python run_pipeline.py --phase 1    # run only Phase 1
    python run_pipeline.py --phase 2-3  # run Phases 2 and 3
"""

import argparse
import sys
from pathlib import Path

# Ensure the project root is on sys.path for imports
ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

HAS_DEPS = True
try:
    import pandas as pd
    import numpy as np
    from src.utils import PROCESSED, FEATURES
except ImportError as e:
    HAS_DEPS = False
    print(f"Missing dependency: {e}")
    print("Run: conda activate windforecast")
    sys.exit(1)


def run_phase(phase: int, df=None):
    """Run a single phase, passing the dataframe forward if appropriate."""
    if phase == 1:
        from src.phase1_data_prep import run_phase1
        return run_phase1()
    elif phase == 2:
        from src.phase2_feature_engineering import run_phase2
        if df is None:
            df = pd.read_parquet(PROCESSED)
        return run_phase2(df)
    elif phase == 3:
        from src.phase3_baselines import run_phase3
        if df is None:
            df = pd.read_parquet(FEATURES)
        return run_phase3(df)
    elif phase == 4:
        from src.phase4_gradient_boosted import run_phase4
        if df is None:
            df = pd.read_parquet(FEATURES)
        return run_phase4(df)
    elif phase == 5:
        from src.phase5_evaluation import run_phase5
        if df is None:
            df = pd.read_parquet(FEATURES)
        return run_phase5(df)
    else:
        print(f"Unknown phase: {phase}")
        return None


def parse_range(s: str):
    """Parse a phase spec like '1', '2', or '2-4' into a list."""
    if "-" in s:
        a, b = s.split("-", 1)
        return list(range(int(a), int(b) + 1))
    return [int(s)]


def main():
    parser = argparse.ArgumentParser(
        description="Run the wind forecast post-processing pipeline"
    )
    parser.add_argument("--phase", "-p", type=str, default="1-5",
                        help="Phase(s) to run, e.g. 1, 2-4, or 1-5 (default)")
    args = parser.parse_args()

    phases = parse_range(args.phase)
    print(f"Running phases: {phases}\n")

    df = None
    for p in phases:
        result = run_phase(p, df)
        # Pass data between phases where applicable
        if p == 1 and isinstance(result, pd.DataFrame):
            df = result
        elif p == 2 and isinstance(result, tuple):
            df = result[0]  # the full feature matrix

    print("\nPipeline complete. ✓")


if __name__ == "__main__":
    main()
