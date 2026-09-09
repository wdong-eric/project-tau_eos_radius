from typing import TypeAlias

import jax
import numpy as np
from jaxtyping import Bool, Float, Integer

# jaxtyping.ArrayLike also includes Python scalars.
# Vectors and matrices must instead support array operations;
# both NumPy inputs and JAX evaluation are supported.
Array: TypeAlias = jax.Array | np.ndarray

# Scalars
Scalar: TypeAlias = float | np.floating | Float[Array, ""]
IntScalar: TypeAlias = int | np.integer | Integer[Array, ""]
# State types
VectorS: TypeAlias = Float[Array, "n_states"]  # noqa: F821
MatrixSxS: TypeAlias = Float[Array, "n_states n_states"]
MatrixSxM: TypeAlias = Float[Array, "n_states obs_dim"]
# Measurement types
VectorM: TypeAlias = Float[Array, "obs_dim"]  # noqa: F821
MatrixMxM: TypeAlias = Float[Array, "obs_dim obs_dim"]
MatrixMxS: TypeAlias = Float[Array, "obs_dim n_states"]
# Design matrix types
VectorD: TypeAlias = Float[Array, "n_design_coeffs"]  # noqa: F821
MatrixSxD: TypeAlias = Float[Array, "n_states n_design_coeffs"]
MatrixMxD: TypeAlias = Float[Array, "obs_dim n_design_coeffs"]
# Arrays of the above types, specifically with length n_transitions = n_epochs - 1
ScalarByTransition: TypeAlias = Float[Array, "n_transitions"]  # noqa: F821
BoolByTransition: TypeAlias = Bool[Array, "n_transitions"]  # noqa: F821
VectorSByTransition: TypeAlias = Float[Array, "n_transitions n_states"]
MatrixSxSByTransition: TypeAlias = Float[Array, "n_transitions n_states n_states"]
# Arrays of the above types, specifically with length n_epochs
IntegerByEpoch: TypeAlias = Integer[Array, "n_epochs"]  # noqa: F821
ScalarByEpoch: TypeAlias = Float[Array, "n_epochs"]  # noqa: F821
VectorMByEpoch: TypeAlias = Float[Array, "n_epochs obs_dim"]
VectorSByEpoch: TypeAlias = Float[Array, "n_epochs n_states"]
MatrixMxMByEpoch: TypeAlias = Float[Array, "n_epochs obs_dim obs_dim"]
MatrixMxSByEpoch: TypeAlias = Float[Array, "n_epochs obs_dim n_states"]
MatrixMxDByEpoch: TypeAlias = Float[Array, "n_epochs obs_dim n_design_coeffs"]
MatrixSxDByEpoch: TypeAlias = Float[Array, "n_epochs n_states n_design_coeffs"]
MatrixSxSByEpoch: TypeAlias = Float[Array, "n_epochs n_states n_states"]
MatrixSxMByEpoch: TypeAlias = Float[Array, "n_epochs n_states obs_dim"]
