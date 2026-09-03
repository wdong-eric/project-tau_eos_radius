from typing import TypeAlias

from jaxtyping import ArrayLike, Bool, Float, Integer

# Scalars
Scalar: TypeAlias = Float[ArrayLike, ""]
IntegerScalar: TypeAlias = Integer[ArrayLike, ""]
# State types
VectorS: TypeAlias = Float[ArrayLike, "n_states"]  # noqa: F821
MatrixSxS: TypeAlias = Float[ArrayLike, "n_states n_states"]
MatrixSxM: TypeAlias = Float[ArrayLike, "n_states obs_dim"]
# Measurement types
VectorM: TypeAlias = Float[ArrayLike, "obs_dim"]  # noqa: F821
MatrixMxM: TypeAlias = Float[ArrayLike, "obs_dim obs_dim"]
MatrixMxS: TypeAlias = Float[ArrayLike, "obs_dim n_states"]
# Design matrix types
VectorD: TypeAlias = Float[ArrayLike, "n_design_coeffs"]  # noqa: F821
MatrixSxD: TypeAlias = Float[ArrayLike, "n_states n_design_coeffs"]
MatrixMxD: TypeAlias = Float[ArrayLike, "obs_dim n_design_coeffs"]
# Arrays of the above types, specifically with length n_transitions = n_epochs - 1
ScalarByTransition: TypeAlias = Float[ArrayLike, "n_transitions"]  # noqa: F821
BoolByTransition: TypeAlias = Bool[ArrayLike, "n_transitions"]  # noqa: F821
VectorSByTransition: TypeAlias = Float[ArrayLike, "n_transitions n_states"]
MatrixSxSByTransition: TypeAlias = Float[ArrayLike, "n_transitions n_states n_states"]
# Arrays of the above types, specifically with length n_epochs
IntegerByEpoch: TypeAlias = Integer[ArrayLike, "n_epochs"]  # noqa: F821
ScalarByEpoch: TypeAlias = Float[ArrayLike, "n_epochs"]  # noqa: F821
VectorMByEpoch: TypeAlias = Float[ArrayLike, "n_epochs obs_dim"]
VectorSByEpoch: TypeAlias = Float[ArrayLike, "n_epochs n_states"]
MatrixMxMByEpoch: TypeAlias = Float[ArrayLike, "n_epochs obs_dim obs_dim"]
MatrixMxSByEpoch: TypeAlias = Float[ArrayLike, "n_epochs obs_dim n_states"]
MatrixMxDByEpoch: TypeAlias = Float[ArrayLike, "n_epochs obs_dim n_design_coeffs"]
MatrixSxDByEpoch: TypeAlias = Float[ArrayLike, "n_epochs n_states n_design_coeffs"]
MatrixSxSByEpoch: TypeAlias = Float[ArrayLike, "n_epochs n_states n_states"]
MatrixSxMByEpoch: TypeAlias = Float[ArrayLike, "n_epochs n_states obs_dim"]
