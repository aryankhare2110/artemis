"""Step 1: match SIFT spots between every pair of same-species photos.

Classical keypoint matching (RootSIFT, ratio test, mutual check, RANSAC); the count of geometrically
consistent matches ("inliers") for every pair is saved to cache/sift_inliers_r0.8_t8.npy.
Slow: about an hour on 64 cores. Run once from the repository root:

    python3 scripts/01_match_sift.py
"""

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from reid.sift_allpairs import main  # noqa: E402

if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="Match SIFT spots between all same-species photo pairs (slow).")
    ap.add_argument("--processes", type=int, default=None, help="worker processes (default: all CPU cores)")
    main(ap.parse_args().processes)
