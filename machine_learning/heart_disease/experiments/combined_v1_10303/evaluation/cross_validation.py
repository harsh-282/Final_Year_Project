"""5-fold Stratified Cross-Validation verification helper for Combined V1."""
import json
import sys
from pathlib import Path
EXP_DIR = Path(__file__).resolve().parent.parent
if str(EXP_DIR) not in sys.path:
    sys.path.insert(0, str(EXP_DIR))
from common_utils import REPORTS_DIR, safe_path

if __name__ == "__main__":
    with open(safe_path(REPORTS_DIR / "final_evaluation_report.json"), "r", encoding="utf-8") as f:
        rep = json.load(f)
    print(json.dumps(rep["candidate_comparison"], indent=2))
