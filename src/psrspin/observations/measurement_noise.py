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

import numpy as np

from psrspin.config import MeasurementConfig
from psrspin.parameters import ParameterDomain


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
    ... )
    >>> result.diagonal_variance_s2.tolist()
    [1.0, 4.0]
    """

    diagonal_variance_s2: Any
    ecorr_coefficient_variance_s2: Any


@dataclass(frozen=True)
class DiscoveryMeasurementAdapter:
    """Fixed-data adapter around Discovery's measurement-noise factories.

    The parameter names and ECORR row supports are established once from the
    canonical Discovery measurement view returned by
    :meth:`~psrspin.observations.SpinPulsar.to_discovery_measurement_view`.
    Repeated evaluations vary only the diagonal and ECORR coefficient
    variances. The compact supports retain Discovery's positional row order
    without storing its dense ``N x n_epoch`` ECORR basis in the production
    object.

    Instances are normally created by
    :func:`build_discovery_measurement_adapter`; direct construction does not
    validate the fields.
    """

    parameter_names: tuple[str, ...]
    discovery_quantization_toa_s: np.ndarray
    ecorr_support_rows: tuple[np.ndarray, ...]
    _measurement_noise: Any = field(repr=False, compare=False)
    _ecorr_prior: Any = field(repr=False, compare=False)

    @property
    def n_rows(self) -> int:
        """Return the number of rows represented by this adapter."""
        return self.discovery_quantization_toa_s.size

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
        and positive definiteness belong to the optional dense diagnostics in
        :mod:`psrspin.reference`.

        Schematic example
        -----------------
        .. code-block:: python

            result = adapter.evaluate(measurement_parameters)
            assert result.diagonal_variance_s2.shape == (spin_pulsar.n_rows,)
            assert result.ecorr_coefficient_variance_s2.shape == (
                len(adapter.ecorr_support_rows),
            )
        """
        parameter_dict = dict(parameters)
        diagonal = self._measurement_noise.getN(parameter_dict)
        coefficient_variance = self._ecorr_prior.getN(parameter_dict)
        if diagonal.shape != (self.n_rows,):
            raise ValueError("Discovery returned a row-misaligned diagonal covariance")
        if coefficient_variance.shape != (len(self.ecorr_support_rows),):
            raise ValueError(
                "Discovery returned an ECORR prior with the wrong dimension"
            )

        return DiscoveryMeasurementEvaluation(
            diagonal_variance_s2=diagonal,
            ecorr_coefficient_variance_s2=coefficient_variance,
        )


def build_discovery_measurement_adapter(
    psr_view: SimpleNamespace, *, config: MeasurementConfig
) -> DiscoveryMeasurementAdapter:
    """Construct fixed Discovery measurement objects for a pulsar view.

    Discovery is configured to return vectorized EFAC/EQUAD diagonal noise and
    a separate ``enterprise=False`` ECORR process.  ECORR is deliberately not
    folded into Discovery's measurement-noise object: its supports and
    coefficient variances are retained so the timing-block layer can insert
    the complete correlated term into each Kalman ``R_i``.

    ``config`` is a validated :class:`~psrspin.config.MeasurementConfig`.
    Its EQUAD convention selects Discovery's diagonal variance formula and
    parameter suffixes; the measurement view already supplies its row groups.

    Schematic example
    -----------------
    .. code-block:: python

        measurement_psr_view = spin_pulsar.to_discovery_measurement_view(
            selection_flag=config.selection_flag
        )
        adapter = build_discovery_measurement_adapter(
            measurement_psr_view, config=config
        )
        evaluation = adapter.evaluate(measurement_parameters)
        # No Kalman measurement blocks are built until the observation layout
        # combines ``evaluation`` with the compact ECORR supports.
    """
    from discovery import signals

    # ECORR stays separate so psrspin can insert it explicitly into R_i.
    measurement_noise = signals.makenoise_measurement(
        psr_view,
        tnequad=config.equad_convention == "tnequad",
        ecorr=False,
        enterprise=False,
    )
    ecorr_gp = signals.makegp_ecorr(psr_view, noisedict={}, scale=1, enterprise=False)
    supports, ecorr_parameter_names = _compact_ecorr_factory_output(
        ecorr_gp, psr_view.toas.size
    )
    ecorr_prior = ecorr_gp.Phi
    parameter_names = tuple(measurement_noise.params) + ecorr_parameter_names

    return DiscoveryMeasurementAdapter(
        parameter_names=parameter_names,
        discovery_quantization_toa_s=psr_view.toas,
        ecorr_support_rows=supports,
        _measurement_noise=measurement_noise,
        _ecorr_prior=ecorr_prior,
    )
