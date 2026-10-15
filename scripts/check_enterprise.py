"""Check Enterprise's adapter against its native timing engine without fitting.

Use `pint` with the original J0740 PINT par/tim pair, or `tempo2` with the
J0437 par/tim pair. These checks use backend flags `f` and `group`, respectively.
Inputs are not saved or modified. PINT may download clock/ephemeris data into
its external cache. Adapter agreement does not certify the timing model or
clock coverage; review the native engine's diagnostics as well.
"""

from __future__ import annotations

import argparse
import os
import sys
from importlib.metadata import version
from pathlib import Path


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("engine", choices=("pint", "tempo2"))
    parser.add_argument("parfile", type=Path, help="Parameter file for this engine")
    parser.add_argument("timfile", type=Path, help="Matching timing observations")
    args = parser.parse_args(argv)

    import numpy as np

    if np.finfo(np.longdouble).nmant <= np.finfo(np.float64).nmant:
        raise RuntimeError(
            "This check requires longdouble precision beyond float64. "
            "Run it in the x86_64 timing container on OzSTAR."
        )

    print("Python:", sys.executable)
    print("Enterprise:", version("enterprise-pulsar"))
    print("Timing engine:", args.engine)
    print("Parameter file:", args.parfile)
    print("Timing file:", args.timfile)
    print("longdouble mantissa bits:", np.finfo(np.longdouble).nmant, flush=True)

    # Capture native arrays before constructing the adapter. Enterprise casts
    # MJDs to float64 before converting to seconds; match that operation order.
    # Residuals use each engine's defaults, as Enterprise does (no extra centering).
    if args.engine == "tempo2":
        import libstempo as t2
        from enterprise.pulsar import Tempo2Pulsar

        print("libstempo package metadata version:", version("libstempo"))
        print("libstempo module:", t2.__file__)
        print("Tempo2 header version:", t2.tempo2version())
        print("TEMPO2:", os.environ.get("TEMPO2"), flush=True)
        native = t2.tempopulsar(
            parfile=str(args.parfile),
            timfile=str(args.timfile),
            dofit=False,
            warnings=True,
        )
        print("Binary:", native.binarymodel)
        print("Ephemeris:", native.ephemeris)
        print("Clock:", native.clock)
        print("Deletion statuses/counts:", np.unique(native.deleted, return_counts=True))
        reference = {
            "toas": np.array(native.toas(), dtype=np.float64) * 86400,
            "stoas": np.array(native.stoas, dtype=np.float64) * 86400,
            "residuals": np.array(native.residuals(), dtype=np.float64),
            "toaerrs": np.array(native.toaerrs, dtype=np.float64) * 1e-6,
            "freqs": np.array(native.ssbfreqs(), dtype=np.float64) / 1e6,
            "Mmat": np.array(native.designmatrix(), dtype=np.float64),
        }
        labels = ["Offset", *map(str, native.pars())]
        flag_key = "group"
        flag_values = native.flagvals(flag_key).copy()
        psr = Tempo2Pulsar(native, sort=True, drop_t2pulsar=False, planets=True)
    else:
        import astropy.units as u
        from enterprise.pulsar import PintPulsar
        from pint.models import get_model_and_toas
        from pint.residuals import Residuals

        print("PINT:", version("pint-pulsar"), flush=True)
        model, toas = get_model_and_toas(
            str(args.parfile),
            str(args.timfile),
            planets=True,
            usepickle=False,
            limits="error",
            allow_tcb=False,
            allow_T2=False,
        )
        print("Binary:", model.BINARY.value)
        print("Ephemeris:", model.EPHEM.value)
        print("Clock:", model.CLOCK.value)
        print("Time units:", model.UNITS.value)
        print("PINT clock corrections:", toas.clock_corr_info)
        matrix, labels, _ = model.designmatrix(toas)
        reference = {
            "toas": np.array(
                model.get_barycentric_toas(toas).to_value(u.day), dtype=np.float64
            ) * 86400,
            "stoas": np.array(toas.get_mjds().value, dtype=np.float64) * 86400,
            "residuals": np.array(
                Residuals(toas, model).time_resids.to_value(u.s), dtype=np.float64
            ),
            "toaerrs": np.array(toas.get_errors().to_value(u.s), dtype=np.float64),
            "freqs": np.array(
                model.barycentric_radio_freq(toas).to_value(u.MHz), dtype=np.float64
            ),
            "Mmat": np.array(matrix),
        }
        flag_key = "f"
        flag_values = np.array([flags[flag_key] for flags in toas.get_flags()])
        psr = PintPulsar(toas, model, sort=True, drop_pintpsr=False, planets=True)

    order = np.argsort(reference["toas"], kind="stable")
    nobs = len(order)
    if nobs < 1:
        raise ValueError("The timing engine loaded no observations.")
    np.testing.assert_array_equal(psr.isort, order, err_msg="TOA sorting")
    for name, values in reference.items():
        actual = getattr(psr, name)
        expected_shape = (nobs, len(labels)) if name == "Mmat" else (nobs,)
        if actual.shape != expected_shape:
            raise ValueError(f"{name}: expected {expected_shape}, got {actual.shape}.")
        if not np.isfinite(actual).all():
            raise ValueError(f"{name} contains non-finite values.")
        np.testing.assert_array_equal(actual, values[order], err_msg=name)
        print(f"Native/Enterprise agreement: {name} ({actual.dtype})")

    np.testing.assert_array_equal(
        psr.fitpars, labels, err_msg="Design-matrix column labels"
    )
    np.testing.assert_array_equal(
        psr.flags[flag_key], flag_values[order], err_msg="Backend flags"
    )
    if flag_values.shape != (nobs,) or not np.all(flag_values != ""):
        raise ValueError(f"Every TOA must have a nonempty '{flag_key}' backend flag.")
    if not np.all(psr.toaerrs > 0) or not np.all(psr.freqs > 0):
        raise ValueError("TOA errors and barycentric observing frequencies must be positive.")

    # PINT supplies only some planet positions, with NaNs for unavailable
    # positions and velocities. Do not treat those placeholders as a failure.
    if psr.planetssb.shape != (nobs, 9, 6) or psr.sunssb.shape != (nobs, 6):
        raise ValueError("Unexpected planetary or solar position/velocity array shape.")

    print("Adapter:", type(psr).__name__)
    print("Pulsar:", psr.name)
    print("TOAs:", nobs)
    print("Design matrix shape:", psr.Mmat.shape)
    print(
        f"Backend '{flag_key}' values/counts:",
        np.unique(psr.flags[flag_key], return_counts=True),
    )
    print("Site MJD range:", psr.stoas.min() / 86400, psr.stoas.max() / 86400)
    print("Residual mean [s] (engine default):", psr.residuals.mean())
    print("Residual standard deviation [us]:", psr.residuals.std() * 1e6)
    print("Planet/Sun array shapes:", psr.planetssb.shape, psr.sunssb.shape)
    print(
        "Enterprise adapter checks passed against the native engine. "
        "Review timing-engine diagnostics for clock and atmosphere approximations "
        "before accepting these timing results."
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
