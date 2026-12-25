"""Wrapper to run model comparison and plot generation."""
import sys
from pathlib import Path
EXP_DIR = Path(__file__).resolve().parent.parent
if str(EXP_DIR) not in sys.path:
    sys.path.insert(0, str(EXP_DIR))
from evaluation.evaluate import run_evaluation_plots

if __name__ == "__main__":
    run_evaluation_plots()
