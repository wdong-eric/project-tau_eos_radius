"""Core package setup for the PINT--Discovery--Kalman timing workflow.

The package-level surface is intentionally small: it configures logging and
exposes `NP_LONGDOUBLE_TYPE`, the NumPy dtype selected for high-precision array
construction when the local platform supports it. Most runtime entry points live in the subpackages:

- `timkf.runtime` for the canonical configured likelihood and sampler path
- `timkf.models` for the physical two- and one-component timing models
- `timkf.adapters` for the PINT and Discovery boundaries
- `timkf.kalman` for innovation whitening and dense numerical oracles
- `timkf.sampling`, `timkf.simulation`, and `timkf.diagnostics` for inference,
  synthetic data, and analysis helpers
"""

import logging
from typing import Any

logging.basicConfig(
    format="%(asctime)s %(message)s",
    datefmt="%d/%m/%Y %H:%M:%S",
)  # see time.strftime() for datefmt
src_logger = logging.getLogger(__name__)
src_logger.setLevel(logging.INFO)


def _linalg_supports_dtype(np: Any, dtype: Any) -> bool:
    """Return whether key numpy.linalg ops accept this dtype on this platform."""
    try:
        A = np.eye(1, dtype=dtype)
        b = np.ones(1, dtype=dtype)
        np.linalg.solve(A, b)
        np.linalg.slogdet(A)
    except Exception:
        return False
    return True


def _select_np_longdouble_type():
    """Choose longdouble only when it provides extra precision and linalg support."""
    import numpy as np

    if not hasattr(np, "longdouble"):
        src_logger.info("np.longdouble unavailable; using np.float64.")
        return np.float64

    longdouble = np.longdouble
    try:
        longdouble_eps = np.finfo(longdouble).eps
        float64_eps = np.finfo(np.float64).eps
    except Exception:
        src_logger.info("np.finfo(np.longdouble) unavailable; using np.float64.")
        return np.float64

    if longdouble_eps == float64_eps:
        src_logger.info("np.longdouble has float64 precision on this platform; downcasting to np.float64.")
        return np.float64

    if not _linalg_supports_dtype(np, longdouble):
        src_logger.warning(
            "np.longdouble is unsupported by numpy.linalg on this platform; using np.float64."
        )
        return np.float64

    return longdouble


def _configure_jax_x64() -> None:
    try:
        import jax
        import jax.numpy as jnp
    except ModuleNotFoundError as exc:
        if exc.name not in {"jax", "jaxlib"}:
            raise
        src_logger.info("JAX unavailable at timkf package import; skipping JAX x64 setup.")
    else:
        jax.config.update("jax_enable_x64", True)
        src_logger.info("Always using jnp.float64 for jax arrays: %s", jnp.float64)


def __getattr__(name: str) -> Any:
    if name != "NP_LONGDOUBLE_TYPE":
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")

    value = _select_np_longdouble_type()
    globals()[name] = value
    src_logger.info("Using NP_LONGDOUBLE_TYPE for numpy arrays: %s", value)
    return value


__all__ = ["NP_LONGDOUBLE_TYPE"]

_configure_jax_x64()
