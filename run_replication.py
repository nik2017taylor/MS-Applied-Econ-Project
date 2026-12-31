"""Rerun the paper's estimates (analysis run 20260929T030053973839Z) from this repository.

LMP_Bitcoin_Controls_Spyder.py is kept exactly as it was run. This wrapper only
points its folder settings at the repository's data/ and outputs/ folders and
turns off the Bitcoin download, so the pinned Coin Metrics snapshot is used.

    python run_replication.py
"""
from pathlib import Path
import LMP_Bitcoin_Controls_Spyder as study

ROOT = Path(__file__).resolve().parent
study.CACHE_DIR = ROOT / "data"
study.CHECKPOINT_DIRECTORY_OVERRIDES = {
    key: ROOT / "data" / "site_inputs" / key for key in ("massena", "rockdale", "nautilus")
}
study.BTC_CACHE_DIR = ROOT / "data" / "bitcoin"
study.BTC_ALLOW_DOWNLOAD = False
study.BTC_RESULTS_DIR = ROOT / "outputs" / "reruns"

if __name__ == "__main__":
    study.main()
