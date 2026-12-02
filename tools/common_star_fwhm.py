"""Star width on the same stars in two stacks: moved to ``src/shared_stars.py`` (the desktop app
uses it to compare with the Origin's own stack). Re-exported here for the tools and tests."""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.shared_stars import _FWHM_PER_SIGMA, _HALF, _gauss_fit, _luma, common_star_fwhm  # noqa: E402,F401
