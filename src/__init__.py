"""OriginStack's library. This file runs before any module of the package imports numpy, and must
not import numpy itself: the setting below only counts when numpy loads."""
import os

# numpy and scipy each load an OpenBLAS that reserves ~32 MB per thread, whether or not it is ever
# used: 1 GB per process on a 16-thread CPU, in the main process and in every Phase 1 worker
# (tests/test_memory_use.py). The pixel work is in the native kernels and the matrices are small, so
# more BLAS threads gain nothing on a normal run. Worker processes inherit the variable.
# A value the user set stays.
os.environ.setdefault('OPENBLAS_NUM_THREADS', '1')
