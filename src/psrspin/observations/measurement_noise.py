"""Build Discovery EFAC/EQUAD noise and selection-specific ECORR terms.

Discovery supplies the diagonal EFAC/EQUAD variances and parameter names using
the mutually exclusive groups defined by ``selection_flag``. ``psrspin``
resolves the independent ``ecorr_selection`` declarations and names their
amplitudes and constructs compact epochs with Enterprise's quantization rule
on relative barycentric TOAs. ECORR selections may overlap or leave rows uncovered.

The adapter retains diagonal variances and compact ECORR supports separately.
The observation-block layer combines them into each Kalman measurement
covariance ``R_i``, adding the contributions from overlapping supports.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
from itertools import pairwise
from typing import Any, assert_never

import jax.numpy as jnp
import numpy as np

from psrspin.config import (
    EcorrSelectionConfig,
    EcorrValueSelectionConfig,
    MeasurementConfig,
)
from psrspin.observations.data import SpinPulsar
from psrspin.parameters import ParameterDomain


def resolve_ecorr_selections(
    spin_pulsar: SpinPulsar, selections: tuple[EcorrSelectionConfig, ...]
) -> tuple[EcorrValueSelectionConfig, ...]:
    output: list[EcorrValueSelectionConfig] = []
    seen: set[tuple[str, str]] = set()
    for sel in selections:
        flag_vals = spin_pulsar.pulsar.flags[sel.flag]
        candidates: tuple[EcorrValueSelectionConfig, ...]
        match sel.kind:
            case "value":
                if not np.any(flag_vals == sel.value):
                    raise ValueError(
                        f"ECORR selection {sel.flag!r}={sel.value!r} matches no TOAs"
                    )
                candidates = (sel,)
            case "all_values":
                if any(value is None or not value.strip() for value in flag_vals):
                    raise ValueError(
                        f"ECORR all_values flag {sel.flag!r} contains missing or blank values"
                    )
                candidates = tuple(
                    EcorrValueSelectionConfig(kind="value", flag=sel.flag, value=val)
                    for val in sorted(set(flag_vals))
                )
            case _:
                assert_never(sel)

        for candidate in candidates:
            pair = (candidate.flag, candidate.value)
            if pair in seen:
                raise ValueError(f"Duplicate ECORR selection: {pair!r}")
            seen.add(pair)
            output.append(candidate)

    return tuple(output)


def build_ecorr_epoch_supports(
    spin_pulsar: SpinPulsar,
    selections: tuple[EcorrValueSelectionConfig, ...],
    *,
    dt: float = 1.0,
) -> tuple[tuple[np.ndarray, ...], np.ndarray]:
    """Build compact ECORR supports independently for each flag-value selection.

    Match Enterprise's quantization of relative barycentric TOAs with
    ``dt=1.0`` second. Sort those TOAs and measure separation from the first
    TOA in each epoch; a TOA joins that epoch only when the separation is
    strictly less than one second. ``nmin=1`` retains singleton epochs, whose
    ECORR variance contributes to one covariance diagonal entry.

    Construct row supports directly instead of allocating and then scanning an
    ``n_selected x n_epochs`` dense basis. Supports are ordered by selection,
    then by epoch; rows within each support retain canonical input order.
    ``selections`` comes from :func:`resolve_ecorr_selections`, which establishes
    that every selection matches at least one row.

    Returns
    -------
    support_rows : tuple[np.ndarray, ...]
        One integer row-index array per epoch. Rows may occur in supports from
        several selections, or in none.
    selection_index_by_support : np.ndarray
        Integer array with one entry per support, indexing ``selections``.
        Epochs belonging to one selection share its ECORR amplitude.

    Schematic example
    -----------------
    For relative TOAs ``[0.0, 0.2, 0.3, 1.4, 3.0]`` seconds and flag values
    ``[A, A, B, A, B]``, selecting only ``A`` returns row supports ``[0, 1]``
    and ``[3]``, with selection indices ``[0, 0]``. Rows 2 and 4 receive no
    ECORR contribution from this selection.
    """
    support_rows: list[np.ndarray] = []
    selection_index_by_support: list[int] = []

    for i, sel in enumerate(selections):
        selected_rows = np.flatnonzero(spin_pulsar.pulsar.flags[sel.flag] == sel.value)
        toas = spin_pulsar.pulsar.toas[selected_rows]
        order = np.argsort(toas)
        epoch_starts = [0]
        for position in range(1, order.size):
            # Anchor at the first TOA, not the preceding TOA. Equality starts a
            # new epoch, matching Enterprise (Discovery's quantize uses >).
            if toas[order[position]] - toas[order[epoch_starts[-1]]] >= dt:
                epoch_starts.append(position)
        epoch_starts.append(order.size)
        for start, stop in pairwise(epoch_starts):
            # flatnonzero on the former dense column returned input-row order,
            # even when barycentric TOAs differ from the physical time order.
            support_rows.append(np.sort(selected_rows[order[start:stop]]))
            selection_index_by_support.append(i)

    return (tuple(support_rows), np.asarray(selection_index_by_support, dtype=np.int64))


@dataclass(frozen=True)
class DiscoveryMeasurementEvaluation:
    """Terms needed to assemble measurement covariance in seconds squared.

    ``diagonal_variance_s2`` has shape ``(n_rows,)`` and contains the rowwise
    EFAC/EQUAD contribution.
    ``ecorr_coefficient_variance_s2`` contains one jitter variance per compact
    support stored by :class:`DiscoveryMeasurementAdapter`, with shape
    ``(n_supports,)`` in ``ecorr_support_rows`` order. The flat oracle or
    timing-block layer combines these arrays into a full covariance.
    """

    diagonal_variance_s2: Any
    ecorr_coefficient_variance_s2: Any


@dataclass(frozen=True)
class DiscoveryMeasurementAdapter:
    """Fixed-data adapter for diagonal noise and compact ECORR supports.

    Construction uses one canonical :class:`~psrspin.observations.SpinPulsar`:
    its Discovery measurement view supplies the EFAC/EQUAD groups, while its
    flags and relative barycentric TOAs define independent ECORR selections
    and epochs. ECORR names include both the flag and value. Compact supports
    refer to the canonical pulsar's row positions; dense ECORR bases are never
    constructed on this production path.

    Repeated evaluations vary the diagonal and ECORR coefficient variances.
    ``ecorr_selection_index_by_support`` maps each epoch to the amplitude in
    ``ecorr_parameter_names`` that supplies its variance. Distinct epochs have
    independent jitter draws even when they share that amplitude.

    Instances are normally created by
    :func:`build_discovery_measurement_adapter`; direct construction does not
    validate the fields.
    """

    parameter_names: tuple[str, ...]
    discovery_quantization_toa_s: np.ndarray
    ecorr_support_rows: tuple[np.ndarray, ...]
    _measurement_noise: Any = field(repr=False, compare=False)
    ecorr_parameter_names: tuple[str, ...]
    ecorr_selection_index_by_support: np.ndarray

    @property
    def n_rows(self) -> int:
        """Return the number of rows represented by this adapter."""
        return self.discovery_quantization_toa_s.size

    @property
    def parameter_domains(self) -> dict[str, ParameterDomain]:
        """Return implementation-required domains for linear EFAC parameters.

        EQUAD and ECORR amplitudes use base-10 logarithmic coordinates, so
        those coordinates need no positivity constraint here. EFAC is
        represented directly and must be strictly positive.
        """
        return {
            name: ParameterDomain(low=0.0, low_inclusive=False)
            for name in self.parameter_names
            if name.endswith("_efac")
        }

    def evaluate(self, parameters: Mapping[str, Any]) -> DiscoveryMeasurementEvaluation:
        """Evaluate diagonal and ECORR coefficient variances.

        Discovery's measurement-noise object evaluates the EFAC/EQUAD
        diagonal from a copy of the supplied parameter mapping. For ECORR,
        each selection's log10 amplitude in seconds gives variance
        ``10**(2 * log10_amplitude)`` in seconds squared. Indexing those
        variances with ``ecorr_selection_index_by_support`` assigns the same
        amplitude variance to every epoch of a selection.

        The returned arrays remain JAX-compatible. This method trusts the
        fixed geometry established during construction; optional dense
        covariance diagnostics live in :mod:`psrspin.reference`. Correlations
        between rows are assembled later from the supports and variances.
        """
        parameter_dict = dict(parameters)
        diagonal = self._measurement_noise.getN(parameter_dict)
        log10_amplitudes = jnp.asarray(
            [parameters[name] for name in self.ecorr_parameter_names], dtype=jnp.float64
        )
        variance_by_selection = 10.0 ** (2.0 * log10_amplitudes)
        coefficient_variance = variance_by_selection[
            jnp.asarray(self.ecorr_selection_index_by_support)
        ]

        return DiscoveryMeasurementEvaluation(
            diagonal_variance_s2=diagonal,
            ecorr_coefficient_variance_s2=coefficient_variance,
        )


def build_discovery_measurement_adapter(
    spin_pulsar: SpinPulsar, *, config: MeasurementConfig
) -> DiscoveryMeasurementAdapter:
    """Construct diagonal noise and compact ECORR geometry from one pulsar.

    ``config`` is a validated :class:`~psrspin.config.MeasurementConfig`.
    Its ``selection_flag`` defines the complete, mutually exclusive EFAC/EQUAD
    groups, and ``equad_convention`` selects Discovery's diagonal variance
    formula and parameter suffixes. Discovery's ECORR option is disabled.

    Independently, ``ecorr_selection`` resolves to concrete flag-value pairs.
    Enterprise's epoch rule is applied within each pair, retaining singletons.
    ``psrspin`` names each selection's amplitude
    ``{pulsar}_{flag}_{value}_log10_ecorr`` and stores compact epoch supports
    with their selection indices. An empty selection tuple gives no ECORR
    terms. The timing-block layer later adds these terms to each Kalman
    ``R_i``, including contributions from overlapping selections.
    """
    from discovery import signals

    psr_view = spin_pulsar.to_discovery_measurement_view(
        selection_flag=config.selection_flag
    )
    # ECORR stays separate so psrspin can insert it explicitly into R_i.
    measurement_noise = signals.makenoise_measurement(
        psr_view,
        tnequad=config.equad_convention == "tnequad",
        ecorr=False,
        enterprise=False,
    )
    selections = resolve_ecorr_selections(spin_pulsar, config.ecorr_selection)
    supports, ecorr_selection_index_by_support = build_ecorr_epoch_supports(
        spin_pulsar, selections
    )
    ecorr_param_names = tuple(
        f"{spin_pulsar.pulsar.name}_{sel.flag}_{sel.value}_log10_ecorr"
        for sel in selections
    )
    parameter_names = tuple(measurement_noise.params) + ecorr_param_names

    return DiscoveryMeasurementAdapter(
        parameter_names=parameter_names,
        discovery_quantization_toa_s=psr_view.toas,
        ecorr_support_rows=supports,
        _measurement_noise=measurement_noise,
        ecorr_parameter_names=ecorr_param_names,
        ecorr_selection_index_by_support=ecorr_selection_index_by_support,
    )
