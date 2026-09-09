"""Fixed temporal grouping and padded measurement blocks for timing residuals."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import InitVar, dataclass, field
from types import SimpleNamespace
from typing import Any

import jax.numpy as jnp
import numpy as np

from psrspin.config import MeasurementConfig
from psrspin.observations.measurement_noise import (
    DiscoveryMeasurementAdapter,
    DiscoveryMeasurementEvaluation,
    build_discovery_measurement_adapter,
)
from psrspin.parameters import ParameterDomain
from psrspin.statespace._shapes import (
    MatrixMxDByEpoch,
    MatrixSxDByEpoch,
    VectorSByEpoch,
)

PADDED_VARIANCE_S2 = 1.0


def _union_rows(parent: np.ndarray, rows: np.ndarray) -> None:
    r"""Merge the selected rows into one union-find component.

    Notes
    -----
    This helper contributes to physical blocks formed from the connected
    components of two potentially overlapping relations:

    - global Discovery epochs, constructed using all backends; and
    - backend-specific ECORR supports.

    For example, consider

    .. code-block:: text

        translated TOAs:  [2.0, 2.2, 3.1] s
        backends:         [B, A, A]

        global epochs:    G = {0, 1}, {2}
        ECORR supports:   E = {0}, {1, 2}

        physical blocks:  connected components of G union E = {0, 1, 2}

    The resulting block later permits ``TimingMeasurementBlockLayout.evaluate``
    to assemble

    .. code-block:: text

        R_i = [[n_0 + J_B^2, 0,           0             ],
               [0,           n_1 + J_A^2, J_A^2         ],
               [0,           J_A^2,       n_2 + J_A^2   ]]

    Here ``n_j`` is row ``j``'s diagonal measurement variance and ``J_A`` or
    ``J_B`` is its backend's ECORR amplitude. The covariance is downstream
    context: ``_union_rows`` itself only mutates the union-find parent array.

    Examples
    --------
    Overlapping merges are transitive:

    >>> parent = np.arange(4, dtype=np.int64)
    >>> _union_rows(parent, np.array([0, 1]))
    >>> _union_rows(parent, np.array([1, 2]))
    >>> parent
    array([0, 0, 0, 3])
    """
    if rows.size < 2:
        return
    roots: list[int] = []
    for row in rows:
        root = int(row)
        while parent[root] != root:
            parent[root] = parent[parent[root]]
            root = int(parent[root])
        roots.append(root)
    target = min(roots)
    for root in roots:
        parent[root] = target


def _stable_groups(labels: np.ndarray) -> tuple[np.ndarray, ...]:
    """Group row indices by sorted label, preserving order within each group.

    The timing-block builder first uses this helper for Discovery epoch labels,
    then uses it again for the final union-find roots.

    Examples
    --------
    Interleaved labels are returned in label order, while the row order within
    each label remains unchanged:

    >>> labels = np.array([20, 10, 20, 10])
    >>> tuple(group.tolist() for group in _stable_groups(labels))
    ([1, 3], [0, 2])
    """
    labels = np.asarray(labels)
    ordering = np.argsort(labels, kind="stable")
    ordered_labels = labels[ordering]
    boundaries = np.flatnonzero(ordered_labels[1:] != ordered_labels[:-1]) + 1
    return tuple(np.split(ordering, boundaries))


@dataclass(frozen=True)
class TimingMeasurementBlocks:
    """Evaluated full-``R_i`` observation blocks and their padded KF tensors.

    ``obs_dim_by_epoch`` retains the established Kalman-filter interface name.
    Here each "epoch" is a final physical measurement block: one connected
    component of the union of Discovery's global-epoch and backend-specific
    ECORR-support relations. It can therefore contain rows from more than one
    Discovery global epoch.
    """

    y_padded: Any
    H_padded: Any
    R_padded: Any
    obs_dim_by_epoch: np.ndarray


@dataclass(frozen=True)
class TimingMeasurementBlockLayout:
    """Parameter-independent grouping of row-aligned timing data.

    ``row_indices_by_block`` and ``_padded_row_index`` contain zero-based
    positions in the canonical row-aligned dataset arrays.
    """

    row_indices_by_block: tuple[np.ndarray, ...]
    state_time_s: np.ndarray
    max_state_time_span_s: np.ndarray
    max_unaveraged_ssb_span_s: np.ndarray
    ecorr_local_supports_by_block: tuple[tuple[np.ndarray, ...], ...]
    ecorr_coefficient_indices_by_block: tuple[np.ndarray, ...]
    n_rows: int
    residual_s: InitVar[np.ndarray]
    omega_ref_rad_s: InitVar[float]
    _padded_row_index: np.ndarray = field(init=False, repr=False, compare=False)
    _padded_row_mask: np.ndarray = field(init=False, repr=False, compare=False)
    _padded_residual_s: np.ndarray = field(init=False, repr=False, compare=False)
    _padded_phase_response_s_rad: np.ndarray = field(
        init=False, repr=False, compare=False
    )
    _padded_ecorr_coefficient_index: np.ndarray = field(
        init=False, repr=False, compare=False
    )
    _padded_ecorr_support_mask: np.ndarray = field(
        init=False, repr=False, compare=False
    )
    _obs_dim_by_epoch: np.ndarray = field(init=False, repr=False, compare=False)

    def __post_init__(self, residual_s: np.ndarray, omega_ref_rad_s: float) -> None:
        """Precompute fixed-width gathers, masks, and phase responses.

        Examples
        --------
        If the physical blocks contain array positions ``[0, 2]`` and ``[1]``,
        the maximum block width is two and the static packing begins as

        .. code-block:: text

            obs_dim          = [2, 1]
            padded row index (position) = [[0, 2],
                                           [1, 0]]
            padded row mask             = [[T, T],
                                           [T, F]]

        The repeated position 0 is only a safe gather index. The cached
        residual and phase-response arrays remain zero in padded slots because
        only their realized prefixes are filled. The false mask later zeros
        arbitrary gathered response columns, excludes padded ECORR pairs, and
        lets ``evaluate`` assign ``PADDED_VARIANCE_S2`` to padded covariance
        diagonals. The corresponding packed physical quantities are

        .. code-block:: text

            residual       = [[r_0,                 r_2],
                              [r_1,                   0]]
            phase response = [[-1 / omega_ref, -1 / omega_ref],
                              [-1 / omega_ref,              0]]

        Equal ECORR coefficient indices identify realized row pairs receiving
        the same ECORR covariance contribution; padded pairs are excluded by
        the mask.
        """
        obs_dim = np.asarray(
            [rows.size for rows in self.row_indices_by_block], dtype=np.int32
        )
        max_rows = int(obs_dim.max())
        padded_index = np.zeros(
            (len(self.row_indices_by_block), max_rows), dtype=np.int64
        )
        padded_mask = np.zeros_like(padded_index, dtype=bool)
        padded_residual = np.zeros_like(padded_index, dtype=np.float64)
        padded_phase_response = np.zeros_like(padded_index, dtype=np.float64)
        padded_coefficient_index = np.zeros_like(padded_index, dtype=np.int64)
        # fill entries
        for block, rows in enumerate(self.row_indices_by_block):
            padded_index[block, : rows.size] = rows
            padded_mask[block, : rows.size] = True
            padded_residual[block, : rows.size] = residual_s[rows]
            padded_phase_response[block, : rows.size] = -1.0 / omega_ref_rad_s
            for support, coefficient in zip(
                self.ecorr_local_supports_by_block[block],
                self.ecorr_coefficient_indices_by_block[block],
            ):
                padded_coefficient_index[block, support] = coefficient
        same_support = (
            padded_coefficient_index[:, :, None] == padded_coefficient_index[:, None, :]
        )
        same_support &= padded_mask[:, :, None] & padded_mask[:, None, :]

        object.__setattr__(self, "_padded_row_index", padded_index)
        object.__setattr__(self, "_padded_row_mask", padded_mask)
        object.__setattr__(self, "_padded_residual_s", padded_residual)
        object.__setattr__(self, "_padded_phase_response_s_rad", padded_phase_response)
        object.__setattr__(
            self, "_padded_ecorr_coefficient_index", padded_coefficient_index
        )
        object.__setattr__(self, "_padded_ecorr_support_mask", same_support)
        object.__setattr__(self, "_obs_dim_by_epoch", obs_dim)

    def pad_row_responses(self, flat_responses: Any):
        """Pack row-aligned responses into zero-padded physical blocks.

        The input shape is ``(n_rows, n_columns)`` and the output shape is
        ``(n_blocks, max_rows, n_columns)``. This gives linear-model design
        columns the same block ordering as ``y``, ``H``, and ``R``.

        Examples
        --------
        For blocks containing array positions ``[0, 2]`` and ``[1]``:

        .. code-block:: text

            flat responses = [[10, 100],
                              [20, 200],
                              [30, 300]]

            padded result  = [[[10, 100],
                               [30, 300]],

                              [[20, 200],
                               [ 0,   0]]]
        """
        flat = jnp.asarray(flat_responses, dtype=jnp.float64)
        if flat.ndim != 2 or flat.shape[0] != self.n_rows:
            raise ValueError("flat responses must have shape (n_rows, n_columns)")
        return (
            flat[jnp.asarray(self._padded_row_index)]
            * jnp.asarray(self._padded_row_mask)[..., None]
        )

    def map_state_responses_to_design(
        self, state_responses: MatrixSxDByEpoch
    ) -> MatrixMxDByEpoch:
        # Each observation row responds only to the phase state, so
        # H_i = h_i (1, 0, ...) and therefore H_i S_i = h_i S_i[0, :].
        # The inserted singleton dimensions broadcast this product over every
        # row and response column.
        # Here h_i is -1 / omega_ref for realized rows and zero for padding.
        # shapes: (blocks, rows, 1) * (blocks, 1, columns) -> (blocks, rows, columns)
        state_responses = jnp.asarray(state_responses, dtype=jnp.float64)
        M_phase_spin_spindown = (
            jnp.asarray(self._padded_phase_response_s_rad)[..., None]
            * state_responses[:, None, 0, :]
        )
        return M_phase_spin_spindown

    def evaluate(
        self,
        measurement_evaluation: DiscoveryMeasurementEvaluation,
        *,
        n_states: int,
    ) -> TimingMeasurementBlocks:
        """Assemble differentiable padded ``y``, ``H``, and full ``R`` blocks.

        For ``B`` physical blocks, maximum block width ``M``, and ``S`` states,
        the returned shapes are ``y: (B, M)``, ``H: (B, M, S)``, and
        ``R: (B, M, M)``. Only state 0, the physical phase, is observed.

        Examples
        --------
        Suppose array positions 0 and 2 form one block and share ECORR
        coefficient variance ``j0``, while position 1 is a singleton with
        variance ``j1``. Let ``d_k`` denote position ``k``'s diagonal
        measurement variance. For ``n_states=3``:

        .. code-block:: text

            obs_dim_by_epoch = [2, 1]

            y_padded = [[r_0, r_2],
                        [r_1,   0]]

            H_padded[0] = [[-1 / omega_ref, 0, 0],
                           [-1 / omega_ref, 0, 0]]
            H_padded[1] = [[-1 / omega_ref, 0, 0],
                           [                 0, 0, 0]]

            R_padded[0] = [[d_0 + j0,        j0],
                           [       j0, d_2 + j0]]
            R_padded[1] = [[d_1 + j1,                  0],
                           [       0, PADDED_VARIANCE_S2]]

        The off-diagonal ``j0`` correlates TOAs sharing one ECORR support. The
        final channel of block 1 is inert padding because its realized
        dimension is one.
        """
        diagonal = measurement_evaluation.diagonal_variance_s2
        coefficient_variance = measurement_evaluation.ecorr_coefficient_variance_s2
        padded_index = jnp.asarray(self._padded_row_index)
        padded_mask = jnp.asarray(self._padded_row_mask)
        block_diagonal = diagonal[padded_index]
        coefficient_by_row = coefficient_variance[
            jnp.asarray(self._padded_ecorr_coefficient_index)
        ]
        R = coefficient_by_row[:, :, None] * jnp.asarray(
            self._padded_ecorr_support_mask
        )
        padded_diagonal = jnp.where(padded_mask, block_diagonal, PADDED_VARIANCE_S2)
        R = R + padded_diagonal[:, :, None] * jnp.eye(
            padded_diagonal.shape[-1], dtype=padded_diagonal.dtype
        )

        y = jnp.asarray(self._padded_residual_s)
        phase_column = jnp.arange(n_states) == 0
        H = jnp.asarray(self._padded_phase_response_s_rad)[..., None] * phase_column
        return TimingMeasurementBlocks(
            y_padded=y,
            H_padded=H,
            R_padded=R,
            obs_dim_by_epoch=self._obs_dim_by_epoch,
        )

    def validate_evaluation(
        self,
        measurement_blocks: TimingMeasurementBlocks,
        measurement_evaluation: DiscoveryMeasurementEvaluation,
    ) -> None:
        """Eagerly validate block/oracle equality and inert padding.

        This diagnostic reconstructs each realized covariance from Discovery's
        diagonal variances and compact ECORR supports. It checks the complete
        padded covariance against the realized leading block plus an identity
        padding block, and checks that padded residuals and response rows
        vanish. The NumPy conversion makes this an eager acceptance tool, not
        part of JIT-traced likelihood evaluation.

        Examples
        --------
        For a block with realized dimension one inside a width-three tensor,
        the consistent representation is

        .. code-block:: text

            realized covariance = [[R_00]]
            p = PADDED_VARIANCE_S2
            padded R             = [[R_00, 0, 0],
                                    [   0, p, 0],
                                    [   0, 0, p]]
            padded y             = [y_0, 0, 0]
            padded H             = [[h_0, ...],
                                    [  0, ...],
                                    [  0, ...]]

        A nonzero covariance between either realized and padded channels or
        two padded channels, a nonzero padded ``y`` or ``H`` entry, or
        disagreement with the diagonal-plus-ECORR oracle raises ``ValueError``.
        """
        expected_obs_dim = self._obs_dim_by_epoch
        actual_obs_dim = np.asarray(measurement_blocks.obs_dim_by_epoch)
        if not np.array_equal(actual_obs_dim, expected_obs_dim):
            raise ValueError("Measurement block dimensions differ from the layout")

        n_blocks, max_rows = self._padded_row_index.shape
        padded_R = np.asarray(measurement_blocks.R_padded, dtype=np.float64)
        padded_y = np.asarray(measurement_blocks.y_padded, dtype=np.float64)
        padded_H = np.asarray(measurement_blocks.H_padded, dtype=np.float64)
        if (
            padded_R.shape != (n_blocks, max_rows, max_rows)
            or padded_y.shape != (n_blocks, max_rows)
            or padded_H.ndim != 3
            or padded_H.shape[:2] != (n_blocks, max_rows)
        ):
            raise ValueError("Padded measurement tensor shapes differ from the layout")

        diagonal = np.asarray(
            measurement_evaluation.diagonal_variance_s2, dtype=np.float64
        )
        coefficient_variance = np.asarray(
            measurement_evaluation.ecorr_coefficient_variance_s2,
            dtype=np.float64,
        )
        for block, (rows, local_supports, coefficient_indices) in enumerate(
            zip(
                self.row_indices_by_block,
                self.ecorr_local_supports_by_block,
                self.ecorr_coefficient_indices_by_block,
            )
        ):
            size = int(expected_obs_dim[block])
            covariance = padded_R[block, :size, :size]
            expected = np.diag(diagonal[rows])
            for local_support, coefficient_index in zip(
                local_supports, coefficient_indices
            ):
                expected[np.ix_(local_support, local_support)] += coefficient_variance[
                    coefficient_index
                ]
            if not np.array_equal(covariance, expected):
                raise ValueError(
                    "A measurement block differs from its compact ECORR oracle"
                )
            expected_padded = PADDED_VARIANCE_S2 * np.eye(max_rows, dtype=np.float64)
            expected_padded[:size, :size] = expected
            if not np.array_equal(padded_R[block], expected_padded):
                raise ValueError(
                    "Padded R does not preserve its realized covariance and inert "
                    "padding"
                )
            if np.any(padded_y[block, size:] != 0) or np.any(
                padded_H[block, size:] != 0
            ):
                raise ValueError("Padded residual and response channels are not inert")


@dataclass(frozen=True, eq=False)
class TimingObservationModel:
    """Canonical timing-observation interface used by the hybrid likelihood.

    The facade owns Discovery's measurement-noise adapter together with the
    corresponding fixed block layout.  Keeping that composition private gives
    downstream scientific code one observation object without removing the
    lower-level stages used by dense-oracle and grouping diagnostics.
    """

    _measurement_adapter: DiscoveryMeasurementAdapter = field(repr=False, compare=False)
    _block_layout: TimingMeasurementBlockLayout = field(repr=False, compare=False)

    @property
    def parameter_names(self) -> tuple[str, ...]:
        """Return the exact Discovery-owned measurement parameter names."""
        return self._measurement_adapter.parameter_names

    @property
    def parameter_domains(self) -> dict[str, ParameterDomain]:
        """Return implementation-required domains for measurement parameters."""
        return self._measurement_adapter.parameter_domains

    @property
    def state_time_s(self) -> np.ndarray:
        """Return the representative physical-state time of each block."""
        return self._block_layout.state_time_s

    @property
    def row_indices_by_block(self) -> tuple[np.ndarray, ...]:
        """Return dataset row positions grouped into physical blocks."""
        return self._block_layout.row_indices_by_block

    @property
    def n_rows(self) -> int:
        """Return the number of realized timing rows."""
        return self._block_layout.n_rows

    @property
    def max_state_time_span_s(self) -> np.ndarray:
        """Return the maximum state-clock span within each block."""
        return self._block_layout.max_state_time_span_s

    @property
    def max_unaveraged_ssb_span_s(self) -> np.ndarray:
        """Return the maximum unaveraged SSB-clock span within each block."""
        return self._block_layout.max_unaveraged_ssb_span_s

    def evaluate(
        self, parameters: Mapping[str, Any], *, n_states: int
    ) -> TimingMeasurementBlocks:
        """Evaluate Discovery noise and assemble the corresponding KF blocks."""
        measurement_evaluation = self._measurement_adapter.evaluate(parameters)
        return self._block_layout.evaluate(
            measurement_evaluation,
            n_states=n_states,
        )

    def pad_row_responses(self, flat_responses: Any):
        """Pack row-aligned responses into this model's padded block geometry."""
        return self._block_layout.pad_row_responses(flat_responses)

    def map_state_responses_to_design(
        self, state_responses: MatrixSxDByEpoch
    ) -> MatrixMxDByEpoch:
        return self._block_layout.map_state_responses_to_design(state_responses)

    def simulate_physical_residuals_and_measurement_noises(
        self,
        measurement_params: Mapping[str, Any],
        *,
        physical_states: VectorSByEpoch,
        rng: np.random.Generator,
    ):
        measurement_blocks = self.evaluate(
            measurement_params, n_states=physical_states.shape[-1]
        )
        rows_by_block = self.row_indices_by_block
        H = np.asarray(measurement_blocks.H_padded, dtype=np.float64)

        measurement_noises = np.empty(self.n_rows, dtype=np.float64)
        physical_residuals = np.empty(self.n_rows, dtype=np.float64)
        for block, rows in enumerate(rows_by_block):
            size = rows.size
            physical_residuals[rows] = H[block, :size] @ physical_states[block]
            measurement_noises[rows] = rng.multivariate_normal(
                mean=np.zeros(size, dtype=np.float64),
                cov=np.asarray(
                    measurement_blocks.R_padded[block, :size, :size], dtype=np.float64
                ),
                check_valid="raise",
            )
        return physical_residuals, measurement_noises


def build_timing_measurement_block_layout(
    timing_observation_view: SimpleNamespace,
    measurement_adapter: DiscoveryMeasurementAdapter,
) -> TimingMeasurementBlockLayout:
    r"""Build physical blocks from Discovery global epochs and ECORR supports.

    Each block uses one physical state evaluated at its nominal-error-weighted
    state time. The fixed layout also records the maximum within-block span on
    both the physical-state and unaveraged SSB clocks.

    Examples
    --------
    Consider three timing rows with

    .. code-block:: text

        translated Discovery TOAs: [2.0, 2.2, 3.1] s
        state times:                [0.0, 0.2, 1.1] s
        nominal uncertainties:      [1.0, 2.0, 1.0] us
        backends:                   [B, A, A]

        global epochs:              {0, 1}, {2}
        ECORR supports:             {0}, {1, 2}

    The overlapping relations create physical block ``[0, 1, 2]``. Its
    inverse-variance weights are proportional to ``[1, 1/4, 1]``, so its
    representative state time is

    .. code-block:: text

        (1 * 0.0 + (1/4) * 0.2 + 1 * 1.1) / (1 + 1/4 + 1)
        = 0.511... s

    Its maximum state-time span is ``1.1 s``.
    """
    from discovery import signals

    residual = timing_observation_view.residual_s
    state_time = timing_observation_view.state_time_s
    ssb_time = timing_observation_view.ssb_toa_s
    uncertainty = timing_observation_view.nominal_uncertainty_s
    omega = timing_observation_view.omega_ref_rad_s

    n_rows = timing_observation_view.residual_s.size
    if n_rows != measurement_adapter.n_rows:
        raise ValueError(
            "Timing-observation view and Discovery adapter row counts differ"
        )
    discovery_toas = measurement_adapter.discovery_quantization_toa_s
    ecorr_supports = measurement_adapter.ecorr_support_rows

    parent = np.arange(n_rows, dtype=np.int64)
    global_bins = signals.quantize(discovery_toas)
    for rows in _stable_groups(global_bins):
        _union_rows(parent, rows)
    for support in ecorr_supports:
        _union_rows(parent, support)

    # Finish path compression after all global-epoch and ECORR unions.
    for row in range(n_rows):
        root = row
        while parent[root] != root:
            root = int(parent[root])
        cursor = row
        while parent[cursor] != cursor:
            next_cursor = int(parent[cursor])
            parent[cursor] = root
            cursor = next_cursor
        parent[row] = root
    components = list(_stable_groups(parent))

    weighted_times_unsorted = []
    for rows in components:
        relative_uncertainty = uncertainty[rows] / np.min(uncertainty[rows])
        weights = relative_uncertainty**-2
        weighted_times_unsorted.append(
            np.sum(weights * state_time[rows]) / np.sum(weights)
        )
    ordering = np.argsort(weighted_times_unsorted)
    components = [components[index] for index in ordering]
    weighted_times = np.asarray(weighted_times_unsorted, dtype=np.float64)[ordering]

    if weighted_times.size > 1 and np.any(np.diff(weighted_times) <= 0):
        raise ValueError(
            "Nominal-error-weighted block state times must be strictly increasing"
        )
    permutation = np.concatenate(components)
    if not np.array_equal(np.sort(permutation), np.arange(n_rows)):
        raise ValueError(
            "Timing block row permutation must cover every dataset row once"
        )

    state_spans = np.asarray(
        [np.max(state_time[rows]) - np.min(state_time[rows]) for rows in components]
    )
    ssb_spans = np.asarray(
        [np.max(ssb_time[rows]) - np.min(ssb_time[rows]) for rows in components]
    )

    row_to_block = np.empty(n_rows, dtype=np.int64)
    row_to_local = np.empty(n_rows, dtype=np.int64)
    for block, rows in enumerate(components):
        row_to_block[rows] = block
        row_to_local[rows] = np.arange(rows.size)
    local_supports: list[list[np.ndarray]] = [[] for _ in components]
    coefficient_indices: list[list[int]] = [[] for _ in components]
    for coefficient, support in enumerate(ecorr_supports):
        support_blocks = np.unique(row_to_block[support])
        if support_blocks.size != 1:
            raise ValueError("An ECORR support spans multiple physical blocks")
        block = int(support_blocks[0])
        local_supports[block].append(row_to_local[support])
        coefficient_indices[block].append(coefficient)

    return TimingMeasurementBlockLayout(
        row_indices_by_block=tuple(components),
        state_time_s=weighted_times,
        max_state_time_span_s=state_spans,
        max_unaveraged_ssb_span_s=ssb_spans,
        ecorr_local_supports_by_block=tuple(
            tuple(supports) for supports in local_supports
        ),
        ecorr_coefficient_indices_by_block=tuple(
            np.asarray(indices, dtype=np.int64) for indices in coefficient_indices
        ),
        n_rows=n_rows,
        residual_s=residual,
        omega_ref_rad_s=omega,
    )


def build_timing_observation_model(
    timing_observation_view: SimpleNamespace,
    measurement_psr_view: SimpleNamespace,
    *,
    config: MeasurementConfig,
) -> TimingObservationModel:
    """Build the canonical Discovery measurement and timing-block composition.

    Parameters
    ----------
    timing_observation_view : SimpleNamespace
        Row-aligned timing-observation view from
        :meth:`~psrspin.observations.SpinPulsar.to_timing_observation_view`.
    measurement_psr_view : SimpleNamespace
        Row-aligned Discovery measurement view from
        :meth:`~psrspin.observations.SpinPulsar.to_discovery_measurement_view`.
    config : MeasurementConfig
        Validated measurement configuration. The view already supplies the
        selected row groups; the adapter uses the declared EQUAD convention.

    Returns
    -------
    TimingObservationModel
        One observation collaborator owning measurement parameters, grouping,
        covariance assembly, and response padding.
    """
    measurement_adapter = build_discovery_measurement_adapter(
        measurement_psr_view, config=config
    )
    block_layout = build_timing_measurement_block_layout(
        timing_observation_view, measurement_adapter
    )
    return TimingObservationModel(
        _measurement_adapter=measurement_adapter,
        _block_layout=block_layout,
    )
