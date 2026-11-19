#!/bin/bash
set -euo pipefail

IMAGE="${1:?Usage: bash containers/check_image.sh IMAGE.sif}"

apptainer run --cleanenv "$IMAGE"

apptainer exec --cleanenv "$IMAGE" \
    sha256sum --check --quiet /opt/tau_eos_radius/clock-files.sha256

apptainer exec --cleanenv "$IMAGE" python - <<'PY'
import os
import platform
import sys
from pathlib import Path

import discovery, enterprise.pulsar, jax, libstempo, pint
import numpy as np
from scipy.sparse import csc_matrix
from sksparse.cholmod import cholesky

print("Python:", sys.executable)
print("Architecture:", platform.machine())
print("libstempo:", libstempo.__file__)

runtime = Path(os.environ["TEMPO2"])
print("TEMPO2:", runtime)
assert (runtime / "clock").is_dir()
assert (runtime / "ephemeris").is_dir()

double_bits = np.finfo(np.float64).nmant
longdouble_bits = np.finfo(np.longdouble).nmant
print("Mantissa bits:", double_bits, longdouble_bits)
assert longdouble_bits > double_bits
assert np.longdouble("1.0000000000000001") > np.longdouble("1")

factor = cholesky(csc_matrix([[2.0, 0.0], [0.0, 3.0]]))
np.testing.assert_allclose(factor(np.ones(2)), [0.5, 1.0 / 3.0])

assert jax.config.x64_enabled
if os.environ.get("BUILD_RECIPE") == "containers/timing_env-rust.def":
    import psrspin_core

    print("Rust extension:", psrspin_core.__file__)
    registrations = psrspin_core.ffi_registrations()
    assert set(registrations) == {"psrspin_whiten", "psrspin_whiten_pullback"}
    for name, capsule in registrations.items():
        jax.ffi.register_ffi_target(name, capsule, platform="cpu")
    print("Rust FFI targets registered")
print("JAX:", jax.devices())
print("Environment checks passed")
PY
