import os

# Keep tests on the CPU; the package turns on float64 on import.
os.environ.setdefault("JAX_PLATFORMS", "cpu" if not os.environ.get("SIGSSFM_TEST_GPU") else "")

# Draw figures without opening windows. Under pytest on Windows, opening a Tk window fails now and then.
os.environ.setdefault("MPLBACKEND", "Agg")

import sigssfm  # noqa: E402,F401
