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
    """Group row indices by label while preserving their original order."""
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
        return self.obs_dim_by_epoch.size

    def __getitem__(self, block: int | slice) -> Any:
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
    """Evaluated full-``R_i`` observation blocks and their padded KF tensors."""

    measurement_covariance_s2_by_block: Sequence[Any]
    y_padded: Any
    H_padded: Any
    R_padded: Any
    obs_dim_by_epoch: np.ndarray


@dataclass
class TimingMeasurementBlockLayout:
    """Parameter-independent grouping of row-aligned timing data."""

    row_indices_by_block: tuple[np.ndarray, ...]
    state_time_s: np.ndarray
    max_state_time_span_s: np.ndarray
    max_unaveraged_ssb_span_s: np.ndarray
    residual_s_by_block: tuple[np.ndarray, ...]
    omega_ref_rad_s_by_block: tuple[np.ndarray, ...]
    backend_flags_by_block: tuple[np.ndarray, ...]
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
    _padded_identity: np.ndarray = field(init=False, repr=False, compare=False)
    _obs_dim_by_epoch: np.ndarray = field(init=False, repr=False, compare=False)

    def __post_init__(self) -> None:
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

        self._padded_row_index = padded_index
        self._padded_row_mask = padded_mask
        self._padded_residual_s = padded_residual
        self._padded_phase_response_s_rad = padded_phase_response
        self._padded_ecorr_coefficient_index = padded_coefficient_index
        self._padded_ecorr_support_mask = same_support
        self._padded_identity = np.eye(max_rows, dtype=np.float64)
        self._obs_dim_by_epoch = obs_dim

    def pad_row_responses(self, flat_responses: Any):
        """Gather an ``(n_rows, n_columns)`` response into padded blocks."""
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
        n_states: int = 3,
    ) -> TimingMeasurementBlocks:
        """Insert a differentiable Discovery covariance into the fixed layout."""
        if not np.array_equal(measurement_evaluation.row_id, self.row_id):
            raise ValueError(
                "Discovery measurement evaluation and block layout row orders differ"
            )
        if int(n_states) != n_states or int(n_states) <= 0:
            raise ValueError("n_states must be a positive integer")
        n_states = int(n_states)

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
        R = R + padded_diagonal[:, :, None] * jnp.asarray(self._padded_identity)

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
        """Eagerly validate block/oracle equality and inert padding."""
        diagonal = np.asarray(
            measurement_evaluation.diagonal_variance_s2, dtype=np.float64
        )
        coefficient_variance = np.asarray(
            measurement_evaluation.ecorr_coefficient_variance_s2,
            dtype=np.float64,
        )
        for rows, local_supports, coefficient_indices, covariance in zip(
            self.row_indices_by_block,
            self.ecorr_local_supports_by_block,
            self.ecorr_coefficient_indices_by_block,
            measurement_blocks.measurement_covariance_s2_by_block,
        ):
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
        padded_R = np.asarray(measurement_blocks.R_padded, dtype=np.float64)
        padded_y = np.asarray(measurement_blocks.y_padded, dtype=np.float64)
        padded_H = np.asarray(measurement_blocks.H_padded, dtype=np.float64)
        for block, size in enumerate(measurement_blocks.obs_dim_by_epoch):
            covariance = np.asarray(
                measurement_blocks.measurement_covariance_s2_by_block[block],
                dtype=np.float64,
            )
            if not np.array_equal(padded_R[block, :size, :size], covariance):
                raise ValueError(
                    "Padded R does not preserve its realized covariance block"
                )
            if (
                np.any(padded_R[block, :size, size:] != 0)
                or np.any(padded_R[block, size:, :size] != 0)
                or np.any(padded_y[block, size:] != 0)
                or np.any(padded_H[block, size:] != 0)
                or np.any(np.diag(padded_R[block])[size:] != PADDED_VARIANCE_S2)
            ):
                raise ValueError("Invalid padded channels are not inert")


def build_timing_measurement_block_layout(
    dataset: TimingDataset,
    measurement_adapter: DiscoveryMeasurementAdapter,
) -> TimingMeasurementBlockLayout:
    """Build physical blocks from Discovery global epochs and ECORR supports."""
    from discovery import signals

    residual = dataset.residual_s
    state_time = dataset.state_time_s
    ssb_time = dataset.ssb_toa_s
    uncertainty = dataset.nominal_uncertainty_s
    omega = dataset.omega_ref_rad_s
    backend = dataset.backend_flags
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
    if not np.all(np.isfinite(weighted_times)):
        raise ValueError("Nominal-error-weighted block state times must be finite")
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
        backend_flags_by_block=tuple(backend[rows] for rows in components),
        ecorr_local_supports_by_block=tuple(
            tuple(supports) for supports in local_supports
        ),
        ecorr_coefficient_indices_by_block=tuple(
            np.asarray(indices, dtype=np.int64) for indices in coefficient_indices
        ),
        row_id=row_id,
        n_rows=n_rows,
    )
