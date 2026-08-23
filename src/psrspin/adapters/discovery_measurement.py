"""Build Discovery-owned white-noise and ECORR covariance terms.

Discovery owns the EFAC/EQUAD/ECORR parameter names, backend selections, and
epoch supports.  This module deliberately calls its pinned factories instead
of reproducing those conventions inside ``psrspin``.  It retains the diagonal
variance and compact ECORR supports separately so the observation-block layer
can put the complete covariance directly into each Kalman measurement matrix
``R_i``.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
from types import SimpleNamespace
from typing import Any

import jax.numpy as jnp
import numpy as np

from psrspin.parameters import ParameterDomain
from psrspin.timing_dataset import TimingDataset


def _positive_discovery_clock(ssb_toa_s: np.ndarray) -> np.ndarray:
    """Translate the relative SSB clock without adding a large absolute epoch.

    Discovery masks other backends by multiplying their TOAs by zero, so the
    selected rows must remain more than one quantization interval above zero.
    Its quantizer is invariant to a common translation, while adding an
    MJD-sized epoch would erase useful sub-microsecond spacing in float64.

    The minimum input time is mapped to exactly two seconds; relative spacings
    are otherwise unchanged.

    Examples
    --------
    >>> _positive_discovery_clock(np.array([-3.0, 0.0, 2.0])).tolist()
    [2.0, 5.0, 7.0]
    """
    minimum = float(np.min(ssb_toa_s))
    # The smallest selected TOA must also sit more than Discovery's one-second
    # quantization width above the masked zero rows of other backends.
    translation = 2.0 - minimum
    translated = ssb_toa_s + translation
    if not np.all(np.isfinite(translated)) or np.any(translated <= 1.0):
        raise ValueError(
            "Discovery quantization TOAs must be finite and more than one second "
            "above masked zero rows"
        )
    return translated


def _compact_ecorr_factory_output(
    ecorr_gp: Any, n_rows: int
) -> tuple[tuple[np.ndarray, ...], tuple[str, ...]]:
    """Extract compact ECORR supports from Discovery's transient dense basis.

    With ``enterprise=False``, the pinned Discovery factory returns a binary
    support matrix whose columns are backend-specific quantization epochs.  The
    matrix must partition all rows exactly once, including singleton epochs.
    This helper converts each column to its row-index vector and then discards
    the dense representation.

    Examples
    --------
    >>> gp = SimpleNamespace(
    ...     F=np.array([[1, 0], [1, 0], [0, 1]]),
    ...     Phi=SimpleNamespace(params=("J_A", "J_B")),
    ... )
    >>> supports, names = _compact_ecorr_factory_output(gp, n_rows=3)
    >>> tuple(rows.tolist() for rows in supports)
    ([0, 1], [2])
    >>> names
    ('J_A', 'J_B')
    """
    support_matrix = np.asarray(ecorr_gp.F)
    if support_matrix.ndim != 2 or support_matrix.shape[0] != n_rows:
        raise ValueError("Discovery returned a row-misaligned ECORR support matrix")
    if not np.all((support_matrix == 0) | (support_matrix == 1)):
        raise ValueError("Discovery ECORR supports must be binary")
    if np.any(np.count_nonzero(support_matrix, axis=1) != 1):
        raise ValueError(
            "Discovery's enterprise=False ECORR convention must cover each row "
            "exactly once"
        )
    supports = tuple(
        np.flatnonzero(support_matrix[:, column])
        for column in range(support_matrix.shape[1])
    )
    if any(support.size == 0 for support in supports):
        raise ValueError("Discovery returned an empty ECORR support column")

    parameter_names = tuple(ecorr_gp.Phi.params)
    if not parameter_names:
        raise ValueError("Discovery returned no variable ECORR parameters")
    return supports, parameter_names


@dataclass(frozen=True)
class DiscoveryMeasurementEvaluation:
    """Terms needed to assemble measurement covariance in seconds squared.

    ``diagonal_variance_s2`` contains the rowwise EFAC/EQUAD contribution.
    ``ecorr_coefficient_variance_s2`` contains one jitter variance per compact
    support stored by :class:`DiscoveryMeasurementAdapter`.  This object does
    not itself store a full row covariance; the flat oracle or timing-block
    layer combines the terms.

    Examples
    --------
    >>> result = DiscoveryMeasurementEvaluation(
    ...     diagonal_variance_s2=np.array([1.0, 4.0]),
    ...     ecorr_coefficient_variance_s2=np.array([0.25]),
    ...     row_id=np.array([7, 8]),
    ... )
    >>> result.row_id.tolist()
    [7, 8]
    """

    diagonal_variance_s2: Any
    ecorr_coefficient_variance_s2: Any
    row_id: np.ndarray


@dataclass(frozen=True)
class DiscoveryMeasurementAdapter:
    """Fixed-data adapter around Discovery's measurement-noise factories.

    The parameter names and ECORR row supports are established once from a
    canonical :class:`~psrspin.timing_dataset.TimingDataset`.  Repeated
    evaluations vary only the diagonal and ECORR coefficient variances.  The
    compact supports retain Discovery's row order without storing its dense
    ``N x n_epoch`` ECORR basis in the production object.

    Instances are normally created by
    :func:`build_discovery_measurement_adapter`; direct construction does not
    validate the fields.
    """

    parameter_names: tuple[str, ...]
    discovery_quantization_toa_s: np.ndarray
    ecorr_support_rows: tuple[np.ndarray, ...]
    row_id: np.ndarray
    _measurement_noise: Any = field(repr=False, compare=False)
    _ecorr_prior: Any = field(repr=False, compare=False)

    @property
    def parameter_domains(self) -> dict[str, ParameterDomain]:
        """Return implementation-required domains for linear EFAC parameters.

        Discovery expresses EQUAD and ECORR amplitudes in base-10 logarithmic
        coordinates, so those values need no positivity constraint here.  EFAC
        is represented directly and must be strictly positive.

        Schematic example
        -----------------
        .. code-block:: python

            domains = adapter.parameter_domains
            domains["J1234+5678_A_efac"]
            # ParameterDomain(low=0.0, low_inclusive=False)
        """
        return {
            name: ParameterDomain(low=0.0, low_inclusive=False)
            for name in self.parameter_names
            if name.endswith("_efac")
        }

    def evaluate(self, parameters: Mapping[str, Any]) -> DiscoveryMeasurementEvaluation:
        """Evaluate diagonal and ECORR coefficient variances.

        The supplied mapping is copied and passed unchanged to the pinned
        Discovery noise objects.  The returned arrays remain JAX-compatible;
        this method checks only their fixed dimensions.  Positivity, finiteness,
        and positive definiteness are checked separately by
        :meth:`validate_evaluation` when eager validation is required.

        Schematic example
        -----------------
        .. code-block:: python

            result = adapter.evaluate(measurement_parameters)
            assert result.diagonal_variance_s2.shape == (dataset.n_rows,)
            assert result.ecorr_coefficient_variance_s2.shape == (
                len(adapter.ecorr_support_rows),
            )
        """
        parameter_dict = dict(parameters)
        diagonal = self._measurement_noise.getN(parameter_dict)
        coefficient_variance = self._ecorr_prior.getN(parameter_dict)
        if diagonal.shape != self.row_id.shape:
            raise ValueError("Discovery returned a row-misaligned diagonal covariance")
        if coefficient_variance.shape != (len(self.ecorr_support_rows),):
            raise ValueError(
                "Discovery returned an ECORR prior with the wrong dimension"
            )

        return DiscoveryMeasurementEvaluation(
            diagonal_variance_s2=diagonal,
            ecorr_coefficient_variance_s2=coefficient_variance,
            row_id=self.row_id,
        )

    def materialize_flat_covariance_oracle(
        self, evaluation: DiscoveryMeasurementEvaluation
    ) -> Any:
        """Materialize the dense row covariance as a validation oracle.

        The result is ``diag(d) + U diag(j) U.T``, where ``d`` contains the
        diagonal EFAC/EQUAD variances, each column of ``U`` selects one retained
        ECORR support, and ``j`` contains the support variances.  Production
        Kalman evaluation instead assembles compact per-block ``R_i`` matrices.

        Examples
        --------
        >>> adapter = DiscoveryMeasurementAdapter(
        ...     parameter_names=(),
        ...     discovery_quantization_toa_s=np.array([2.0, 2.2]),
        ...     ecorr_support_rows=(np.array([0, 1]),),
        ...     row_id=np.array([0, 1]),
        ...     _measurement_noise=None,
        ...     _ecorr_prior=None,
        ... )
        >>> evaluation = DiscoveryMeasurementEvaluation(
        ...     np.array([1.0, 4.0]), np.array([0.25]), np.array([0, 1])
        ... )
        >>> np.asarray(adapter.materialize_flat_covariance_oracle(evaluation)).tolist()
        [[1.25, 0.25], [0.25, 4.25]]
        """
        covariance = jnp.diag(evaluation.diagonal_variance_s2)
        for coefficient, rows in enumerate(self.ecorr_support_rows):
            indices = jnp.asarray(rows)
            covariance = covariance.at[indices[:, None], indices[None, :]].add(
                evaluation.ecorr_coefficient_variance_s2[coefficient]
            )
        return covariance

    def materialize_ecorr_support_matrix_oracle(self) -> np.ndarray:
        """Materialize the dense binary ECORR support matrix for validation.

        Column ``k`` is one on ``ecorr_support_rows[k]`` and zero elsewhere.
        This reverses the compaction performed at adapter construction and is
        intended for tests or dense covariance comparisons, not production
        storage.

        Schematic example
        -----------------
        .. code-block:: python

            U = adapter.materialize_ecorr_support_matrix_oracle()
            assert U.shape == (dataset.n_rows, len(adapter.ecorr_support_rows))
            assert np.all(np.count_nonzero(U, axis=1) == 1)
        """
        support_matrix = np.zeros(
            (self.discovery_quantization_toa_s.size, len(self.ecorr_support_rows)),
            dtype=np.float64,
        )
        for column, rows in enumerate(self.ecorr_support_rows):
            support_matrix[rows, column] = 1.0
        return support_matrix

    def validate_evaluation(self, evaluation: DiscoveryMeasurementEvaluation) -> None:
        """Eagerly validate the evaluated covariance terms and dense oracle.

        Diagonal variances must be finite and strictly positive; ECORR
        coefficient variances must be finite and nonnegative.  The assembled
        flat covariance must then be exactly symmetric and admit a NumPy
        Cholesky factorization.  Because this method converts arrays to NumPy,
        it is a host-side validation step rather than part of a JIT-traced
        likelihood.

        Schematic example
        -----------------
        .. code-block:: python

            evaluation = adapter.evaluate(measurement_parameters)
            adapter.validate_evaluation(evaluation)  # returns None or raises
        """
        diagonal = np.asarray(evaluation.diagonal_variance_s2, dtype=np.float64)
        coefficient_variance = np.asarray(
            evaluation.ecorr_coefficient_variance_s2, dtype=np.float64
        )
        flat_covariance = np.asarray(
            self.materialize_flat_covariance_oracle(evaluation), dtype=np.float64
        )
        if (
            not np.all(np.isfinite(diagonal))
            or np.any(diagonal <= 0)
            or not np.all(np.isfinite(coefficient_variance))
            or np.any(coefficient_variance < 0)
            or not np.all(np.isfinite(flat_covariance))
        ):
            raise ValueError("Discovery measurement covariance terms are invalid")
        if not np.array_equal(flat_covariance, flat_covariance.T):
            raise ValueError(
                "Discovery measurement covariance is not exactly symmetric"
            )
        try:
            np.linalg.cholesky(flat_covariance)
        except np.linalg.LinAlgError as exc:
            raise ValueError("Discovery measurement covariance is not SPD") from exc


def build_discovery_measurement_adapter(
    dataset: TimingDataset,
) -> DiscoveryMeasurementAdapter:
    """Construct fixed Discovery measurement objects for a timing dataset.

    The dataset's relative SSB clock is translated to a small positive clock
    before calling Discovery, preserving float64 sub-second differences and
    keeping selected rows distinct from backend rows that Discovery masks to
    zero.  Both global and per-backend epoch memberships are checked before the
    adapter is accepted.

    Discovery is configured to return vectorized EFAC/EQUAD diagonal noise and
    a separate ``enterprise=False`` ECORR process.  ECORR is deliberately not
    folded into Discovery's measurement-noise object: its supports and
    coefficient variances are retained so the timing-block layer can insert
    the complete correlated term into each Kalman ``R_i``.

    Schematic example
    -----------------
    .. code-block:: python

        adapter = build_discovery_measurement_adapter(dataset)
        evaluation = adapter.evaluate(measurement_parameters)
        # No Kalman measurement blocks are built until the observation layout
        # combines ``evaluation`` with the compact ECORR supports.
    """
    from discovery import signals

    n_rows = dataset.n_rows
    discovery_toa_s = _positive_discovery_clock(dataset.ssb_toa_s)
    if not np.array_equal(
        signals.quantize(dataset.ssb_toa_s), signals.quantize(discovery_toa_s)
    ):
        raise ValueError(
            "Positive Discovery clock translation changed global epoch membership"
        )
    for backend in np.unique(dataset.backend_flags):
        selected = dataset.backend_flags == backend
        if not np.array_equal(
            signals.quantize(dataset.ssb_toa_s[selected]),
            signals.quantize(discovery_toa_s[selected]),
        ):
            raise ValueError(
                "Positive Discovery clock translation changed a backend's ECORR "
                "epoch membership"
            )
    proxy = SimpleNamespace(
        name=dataset.pulsar_name,
        residuals=dataset.residual_s,
        toas=discovery_toa_s,
        toaerrs=dataset.nominal_uncertainty_s,
        freqs=dataset.frequency_mhz,
        backend_flags=dataset.backend_flags,
        pos=dataset.sky_position_icrs,
    )

    # ECORR stays separate so psrspin can insert it explicitly into R_i.
    measurement_noise = signals.makenoise_measurement(
        proxy, noisedict={}, scale=1, tnequad=False, ecorr=False, vectorize=True
    )
    ecorr_gp = signals.makegp_ecorr(proxy, noisedict={}, scale=1, enterprise=False)
    supports, ecorr_parameter_names = _compact_ecorr_factory_output(ecorr_gp, n_rows)
    ecorr_prior = ecorr_gp.Phi
    parameter_names = tuple(measurement_noise.params) + ecorr_parameter_names

    return DiscoveryMeasurementAdapter(
        parameter_names=parameter_names,
        discovery_quantization_toa_s=discovery_toa_s,
        ecorr_support_rows=supports,
        row_id=dataset.row_id,
        _measurement_noise=measurement_noise,
        _ecorr_prior=ecorr_prior,
    )
