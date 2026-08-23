"""Fixed temporal grouping and padded measurement blocks for timing residuals."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field
from operator import index as integer_index
from typing import Any

import jax.numpy as jnp
import numpy as np

from psrspin.adapters.discovery_measurement import (
    DiscoveryMeasurementAdapter,
    DiscoveryMeasurementEvaluation,
)
from psrspin.timing_dataset import TimingDataset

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
    roots = []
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
class _PaddedCovarianceBlocks(Sequence[Any]):
    """Expose realized covariance blocks without slicing them during tracing."""

    padded: Any
    obs_dim_by_epoch: np.ndarray

    def __len__(self) -> int:
        """Return the number of physical measurement blocks.

        Examples
        --------
        >>> blocks = _PaddedCovarianceBlocks(
        ...     np.zeros((2, 2, 2)), np.array([2, 1])
        ... )
        >>> len(blocks)
        2
        """
        return self.obs_dim_by_epoch.size

    def __getitem__(self, block: int | slice) -> Any:
        """Return one realized covariance, or a tuple selected by a slice.

        Only the leading ``obs_dim_by_epoch[block]`` square is realized; the
        fixed-width padding is excluded.

        Examples
        --------
        >>> padded = np.array(
        ...     [
        ...         [[2.0, 0.5], [0.5, 3.0]],
        ...         [[4.0, 0.0], [0.0, PADDED_VARIANCE_S2]],
        ...     ]
        ... )
        >>> blocks = _PaddedCovarianceBlocks(padded, np.array([2, 1]))
        >>> np.asarray(blocks[-1]).tolist()
        [[4.0]]
        >>> tuple(np.asarray(covariance).shape for covariance in blocks[:])
        ((2, 2), (1, 1))
        """
        if isinstance(block, slice):
            return tuple(self[index] for index in range(*block.indices(len(self))))
        block = integer_index(block)
        if block < 0:
            block += len(self)
        if not 0 <= block < len(self):
            raise IndexError("measurement covariance block index out of range")
        size = int(self.obs_dim_by_epoch[block])
        return self.padded[block, :size, :size]


@dataclass(frozen=True)
class TimingMeasurementBlocks:
    """Evaluated full-``R_i`` observation blocks and their padded KF tensors.

    ``obs_dim_by_epoch`` retains the established Kalman-filter interface name.
    Here each "epoch" is a final physical measurement block: one connected
    component of the union of Discovery's global-epoch and backend-specific
    ECORR-support relations. It can therefore contain rows from more than one
    Discovery global epoch.
    """

    measurement_covariance_s2_by_block: Sequence[Any]
    y_padded: Any
    H_padded: Any
    R_padded: Any
    obs_dim_by_epoch: np.ndarray


@dataclass(frozen=True)
class TimingMeasurementBlockLayout:
    """Parameter-independent grouping of row-aligned timing data.

    ``row_indices_by_block`` and ``_padded_row_index`` contain zero-based
    positions in the row-aligned dataset arrays. They are distinct from
    ``row_id``, which retains the ordered scientific row identities used for
    alignment checks.
    """

    row_indices_by_block: tuple[np.ndarray, ...]
    state_time_s: np.ndarray
    max_state_time_span_s: np.ndarray
    max_unaveraged_ssb_span_s: np.ndarray
    residual_s_by_block: tuple[np.ndarray, ...]
    omega_ref_rad_s_by_block: tuple[np.ndarray, ...]
    ecorr_local_supports_by_block: tuple[tuple[np.ndarray, ...], ...]
    ecorr_coefficient_indices_by_block: tuple[np.ndarray, ...]
    row_id: np.ndarray
    n_rows: int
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

    def __post_init__(self) -> None:
        """Precompute fixed-width gathers, masks, and phase responses.

        Examples
        --------
        If the row-aligned arrays have ``row_id = [42, 7, 99]`` while the
        physical blocks contain array positions ``[0, 2]`` and ``[1]``, the
        first block contains scientific row identities ``[42, 99]``. The
        maximum block width is two and the static packing begins as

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
            padded_residual[block, : rows.size] = self.residual_s_by_block[block]
            padded_phase_response[block, : rows.size] = (
                -1.0 / self.omega_ref_rad_s_by_block[block]
            )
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
        if not np.array_equal(measurement_evaluation.row_id, self.row_id):
            raise ValueError(
                "Discovery measurement evaluation and block layout row orders differ"
            )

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
        block_covariances = _PaddedCovarianceBlocks(R, self._obs_dim_by_epoch)

        return TimingMeasurementBlocks(
            measurement_covariance_s2_by_block=block_covariances,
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
        if len(measurement_blocks.measurement_covariance_s2_by_block) != n_blocks:
            raise ValueError(
                "Measurement covariance block count differs from the layout"
            )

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
            covariance = measurement_blocks.measurement_covariance_s2_by_block[block]
            covariance = np.asarray(covariance, dtype=np.float64)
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
            expected_padded = PADDED_VARIANCE_S2 * np.eye(
                max_rows, dtype=np.float64
            )
            size = int(expected_obs_dim[block])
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


def build_timing_measurement_block_layout(
    dataset: TimingDataset,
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

    residual = dataset.residual_s
    state_time = dataset.state_time_s
    ssb_time = dataset.ssb_toa_s
    uncertainty = dataset.nominal_uncertainty_s
    omega = dataset.omega_ref_rad_s
    row_id = dataset.row_id
    n_rows = dataset.n_rows
    if not np.array_equal(row_id, measurement_adapter.row_id):
        raise ValueError("TimingDataset and Discovery adapter row orders differ")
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

    weighted_times = []
    for rows in components:
        relative_uncertainty = uncertainty[rows] / np.min(uncertainty[rows])
        weights = relative_uncertainty**-2
        weighted_times.append(np.sum(weights * state_time[rows]) / np.sum(weights))
    ordering = np.argsort(weighted_times)
    components = [components[index] for index in ordering]
    weighted_times = np.asarray(weighted_times, dtype=np.float64)[ordering]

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
        residual_s_by_block=tuple(residual[rows] for rows in components),
        omega_ref_rad_s_by_block=tuple(omega[rows] for rows in components),
        ecorr_local_supports_by_block=tuple(
            tuple(supports) for supports in local_supports
        ),
        ecorr_coefficient_indices_by_block=tuple(
            np.asarray(indices, dtype=np.int64) for indices in coefficient_indices
        ),
        row_id=row_id,
        n_rows=n_rows,
    )
