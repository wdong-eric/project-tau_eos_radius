# apptainer exec \
#   --cleanenv \
#   -B /fred/oz022:/fred/oz022 \
#   /fred/oz022/wdong/tau_eos_radius/containers/<env_img_name>.sif \
#   python /fred/oz022/wdong/tau_eos_radius/scripts/check_environment.py 

import os
import sys
import shutil

print("Python executable:", sys.executable)
print("Python version:", sys.version)
print("TEMPO2:", os.environ.get("TEMPO2"))
print("T2RUNTIME:", os.environ.get("T2RUNTIME"))
print("tempo2 executable:", shutil.which("tempo2"))

try:
    import numpy as np
    print("numpy:", np.__version__)
except Exception as exc:
    print("numpy import failed:", repr(exc))

try:
    import astropy
    print("astropy:", astropy.__version__)
except Exception as exc:
    print("astropy import failed:", repr(exc))

try:
    import libstempo
    print("libstempo:", libstempo.__file__)
except Exception as exc:
    print("libstempo import failed:", repr(exc))

try:
    import jax
    print("jax:", jax.__version__)
    print("jax devices:", jax.devices())
except Exception as exc:
    print("jax import/check failed:", repr(exc))
