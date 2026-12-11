"""Run this file to complete augmentation for the selected training songs."""

import os

if __name__ == "__main__":
    for variable in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS"):
        os.environ.setdefault(variable, "1")
    from src.audio.composite_full import main

    raise SystemExit(main())
