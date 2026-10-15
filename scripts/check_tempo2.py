"""Check native Tempo2 execution and precision without fitting or saving inputs.

Run inside the timing container with a par file and its matching tim file.
Successful numerical checks do not certify clock coverage or atmospheric models;
review the native Tempo2 diagnostics before accepting timing results.
"""

from __future__ import annotations

import argparse
import os
import sys
from importlib.metadata import version
from pathlib import Path


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("parfile", type=Path, help="Tempo2 parameter file")
    parser.add_argument("timfile", type=Path, help="Matching timing observations")
    args = parser.parse_args(argv)

    import numpy as np

    if np.finfo(np.longdouble).nmant <= np.finfo(np.float64).nmant:
        raise RuntimeError(
            "This check requires longdouble precision beyond float64. "
            "Run it in the x86_64 timing container on OzSTAR."
        )

    import libstempo as t2

    print("Python:", sys.executable)
    print("libstempo package metadata version:", version("libstempo"))
    print("libstempo module:", t2.__file__)
    print("Tempo2 header version:", t2.tempo2version())
    print("TEMPO2:", os.environ.get("TEMPO2"))
    print("Parameter file:", args.parfile)
    print("Timing file:", args.timfile, flush=True)

    psr = t2.tempopulsar(
        parfile=str(args.parfile),
        timfile=str(args.timfile),
        dofit=False,
        warnings=True,
    )
    print("Pulsar:", psr.name)
    print("Binary:", psr.binarymodel)
    print("Ephemeris:", psr.ephemeris)
    print("Clock:", psr.clock)
    print("F0 [Hz]:", psr["F0"].val)
    print("TOAs:", psr.nobs)
    print("Deletion statuses/counts:", np.unique(psr.deleted, return_counts=True))
    if psr.nobs < 1:
        raise ValueError("Tempo2 loaded no observations.")

    stoas = psr.stoas.copy()
    bats = psr.toas()
    # Keep the phase offset visible for diagnosis; do not center residuals.
    residuals = psr.residuals(removemean=False)
    for name, values in (
        ("Site TOAs [MJD]", stoas),
        ("Barycentric TOAs [MJD]", bats),
        ("Residuals [s]", residuals),
    ):
        mantissa_bits = np.finfo(values.dtype).nmant
        print(name, "dtype:", values.dtype, "mantissa bits:", mantissa_bits)
        if values.shape != (psr.nobs,):
            raise ValueError(f"{name}: expected {psr.nobs} rows, got {values.shape}.")
        if not np.isfinite(values).all():
            raise ValueError(f"{name} contains non-finite values.")
        if mantissa_bits <= np.finfo(np.float64).nmant:
            raise RuntimeError(f"{name} does not retain extended precision.")

    print("Site MJD range:", stoas.min(), stoas.max())
    print("Residual mean [s]:", residuals.mean())
    print("Residual standard deviation [us]:", residuals.std() * 1e6)
    rounded_stoas = stoas.astype(np.float64).astype(stoas.dtype)
    loss_ns = np.max(np.abs(stoas - rounded_stoas)) * np.longdouble("86400e9")
    print("Maximum site-TOA precision lost through float64 [ns]:", loss_ns)

    matrix = psr.designmatrix()
    expected_shape = (psr.nobs, len(psr.pars()) + 1)
    if matrix.shape != expected_shape:
        raise ValueError(
            f"Design matrix: expected {expected_shape}, got {matrix.shape}."
        )
    if not np.isfinite(matrix).all():
        raise ValueError("Design matrix contains non-finite values.")
    print("Design matrix shape:", matrix.shape)
    print(
        "Numerical smoke checks passed. Review Tempo2 diagnostics for clock "
        "and atmosphere approximations before accepting these timing results."
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
