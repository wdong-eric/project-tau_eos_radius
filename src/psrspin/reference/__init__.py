"""Independent dense-covariance and Van Loan numerical references.

These NumPy/SciPy/JAX routines are transparent correctness oracles for tests and
scientific validation. They are intentionally not configurable production
backends: the runtime uses the closed-form physical dynamics and implicit
innovation-whitening path exposed through :mod:`psrspin.statespace`.
"""

from .dense_likelihood import (
    StateSpaceObservationMoments,
    dense_hybrid_loglike,
    materialize_state_space_observation_moments,
)
from .discovery_measurement import (
    materialize_ecorr_support_matrix_oracle,
    materialize_flat_covariance_oracle,
    validate_discovery_measurement_covariance,
)
from .two_component_van_loan import (
    make_two_component_fqb_van_loan,
    make_two_component_fqb_van_loan_four_state,
    project_four_state_to_observed_three_state,
)

__all__ = [
    "StateSpaceObservationMoments",
    "dense_hybrid_loglike",
    "make_two_component_fqb_van_loan",
    "make_two_component_fqb_van_loan_four_state",
    "materialize_ecorr_support_matrix_oracle",
    "materialize_flat_covariance_oracle",
    "materialize_state_space_observation_moments",
    "project_four_state_to_observed_three_state",
    "validate_discovery_measurement_covariance",
]
