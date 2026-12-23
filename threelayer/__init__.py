"""Three-layer model of the upper ocean, its stability, and its inversion from Argo profiles."""
import os

# One thread for the linear algebra. SLSQP follows a slightly different path when the rounding of a
# threaded routine changes, and on a few profiles that path ends in another local minimum. The
# variables are read when NumPy is loaded, so they are set here, before any other import.
for _variable in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[_variable] = "1"
