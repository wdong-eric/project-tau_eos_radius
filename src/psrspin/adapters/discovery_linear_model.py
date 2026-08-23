"""Build marginalized retained-timing and Fourier-GP terms through Discovery.

The PINT boundary supplies retained timing-design columns through
:class:`~psrspin.timing_dataset.TimingDataset`, while psrspin configuration
supplies their proper coefficient covariance.  Pinned Discovery supplies the
DM, chromatic, and optional achromatic-robustness Fourier terms and performs the
compound Woodbury marginalization after Kalman innovation whitening.  The
physical state-space model remains outside this boundary.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
from types import SimpleNamespace
from typing import Any

import jax.numpy as jnp
import numpy as np

from psrspin.timing_dataset import TimingDataset


@dataclass(frozen=True, eq=False)
class TimingPrior:
    """Covariance specification for retained PINT timing coefficients.

    ``labels`` and ``units`` identify the exact, untransformed columns of the PINT
    design matrix.  In the canonical runtime, ``covariance`` is the zero-mean
    proper Gaussian prior already validated by
    :class:`~psrspin.config.TimingPriorConfig` and converted to a NumPy array by
    the runtime assembler.  :func:`build_discovery_linear_model` checks only that
    these coordinates match the retained dataset columns.  Constructing this
    data container alone performs no validation.

    Examples
    --------
    >>> prior = TimingPrior(
    ...     labels=("A1",),
    ...     units=("1 / (Hz lsec)",),
    ...     covariance=np.array([[4.0]]),
    ... )
    >>> prior.labels
    ('A1',)
    >>> np.asarray(prior.covariance).tolist()
    [[4.0]]
    """

    labels: tuple[str, ...]
    units: tuple[str, ...]
    covariance: np.ndarray = field(repr=False, compare=False)


@dataclass(frozen=True, eq=False)
class DiscoveryLinearModel:
    """Fixed-row design and coefficient prior for marginalized linear terms.

    At a parameter mapping ``theta``, the adapter supplies the combined ``N x K``
    design matrix ``T(theta)`` and a ``K x K`` coefficient covariance
    ``Phi(theta)``.  The Fourier coefficients use Discovery's sine/cosine
    coordinates; only the retained timing coefficients remain in the original
    labeled PINT coordinates.  For a latent coefficient vector ``a``, ``T a`` is
    a row-aligned residual in seconds and ``T Phi T.T`` is a covariance in
    seconds squared.  ``n_latent_coefficients`` therefore counts two coefficients
    per requested Fourier frequency plus one per retained timing column.

    Instances are normally produced by :func:`build_discovery_linear_model`.
    The object does not itself evaluate a likelihood: downstream code first
    applies the physical Kalman whitening operator to the residual and design
    matrix, then passes those whitened arrays to Discovery's Woodbury algebra.

    Schematic example
    -----------------
    .. code-block:: python

        linear_model = build_discovery_linear_model(dataset, ...)
        design_matrix = linear_model.evaluate_design_matrix(parameters)  # (N, K)
        Phi = linear_model.evaluate_coefficient_covariance(parameters)  # (K, K)
    """

    parameter_names: tuple[str, ...]
    row_id: np.ndarray
    n_dm_fourier_modes: int
    n_chromatic_fourier_modes: int
    n_achromatic_robustness_fourier_modes: int
    timing_design_labels: tuple[str, ...]
    timing_design_units: tuple[str, ...]
    coefficient_prior: Any = field(repr=False, compare=False)
    _design_matrix: Any = field(repr=False, compare=False)

    @property
    def n_latent_coefficients(self) -> int:
        """Return the complete Fourier-plus-timing coefficient dimension."""
        return 2 * (
            self.n_dm_fourier_modes
            + self.n_chromatic_fourier_modes
            + self.n_achromatic_robustness_fourier_modes
        ) + len(self.timing_design_labels)

    @property
    def component_counts(self) -> dict[str, int]:
        """Return configured Fourier-frequency and timing-column counts.

        The three Fourier counts are the numbers passed to Discovery's basis
        factories, not their sine/cosine column counts.  Consequently the total
        latent dimension is twice their sum plus ``n_timing_coefficients``.

        Schematic example
        -----------------
        .. code-block:: python

            model.component_counts
            # {'n_dm_fourier_modes': 2,
            #  'n_chromatic_fourier_modes': 1,
            #  'n_achromatic_robustness_fourier_modes': 0,
            #  'n_timing_coefficients': 3}
        """
        return {
            "n_dm_fourier_modes": self.n_dm_fourier_modes,
            "n_chromatic_fourier_modes": self.n_chromatic_fourier_modes,
            "n_achromatic_robustness_fourier_modes": (
                self.n_achromatic_robustness_fourier_modes
            ),
            "n_timing_coefficients": len(self.timing_design_labels),
        }

    def evaluate_design_matrix(self, parameters: Mapping[str, Any]):
        """Evaluate the combined ``N x K`` design matrix in dataset row order.

        ``parameters`` is forwarded when Discovery constructs a
        parameter-dependent design callable, currently for a free chromatic
        exponent.  Fixed retained-timing, DM, and achromatic matrices are
        returned directly.  The adapter converts the result to JAX ``float64``
        and checks its row and latent-column dimensions; it does not apply
        Kalman whitening.

        Schematic example
        -----------------
        .. code-block:: python

            design_matrix = model.evaluate_design_matrix(
                {"J1234+5678_chromaticGP_alpha": 4.0, ...}
            )
            assert design_matrix.shape == (
                dataset.n_rows,
                model.n_latent_coefficients,
            )
        """
        design_matrix = (
            self._design_matrix(parameters)
            if callable(self._design_matrix)
            else self._design_matrix
        )
        design_matrix = jnp.asarray(design_matrix, dtype=jnp.float64)
        expected_shape = (self.row_id.size, self.n_latent_coefficients)
        if design_matrix.shape != expected_shape:
            raise ValueError(f"combined design matrix must have shape {expected_shape}")
        return design_matrix

    def evaluate_coefficient_covariance(self, parameters: Mapping[str, Any]):
        """Evaluate the combined full ``K x K`` coefficient covariance.

        A one-dimensional Fourier-variance vector returned through Discovery is
        promoted to a diagonal matrix, while the configured correlated timing
        prior remains dense.  With no latent coefficients, the immediate result
        is an empty ``(0, 0)`` JAX array and ``parameters`` is unused.

        Schematic example
        -----------------
        .. code-block:: python

            Phi = model.evaluate_coefficient_covariance(parameters)
            assert Phi.shape == (
                model.n_latent_coefficients,
                model.n_latent_coefficients,
            )
        """
        if self.n_latent_coefficients == 0:
            return jnp.empty((0, 0), dtype=jnp.float64)
        covariance = jnp.asarray(
            self.coefficient_prior.getN(parameters), dtype=jnp.float64
        )
        covariance = jnp.diag(covariance) if covariance.ndim == 1 else covariance
        expected_shape = (self.n_latent_coefficients, self.n_latent_coefficients)
        if covariance.shape != expected_shape:
            raise ValueError(
                f"combined coefficient covariance must have shape {expected_shape}"
            )
        return covariance

    def make_whitened_kernel_product(
        self, *, residual_key: str, design_matrix_key: str, n_padded: int
    ):
        """Build a Discovery Woodbury log-kernel for KF-whitened arrays.

        The returned callable reads the flattened innovation vector and
        whitened design matrix from ``residual_key`` and ``design_matrix_key``
        in its parameter mapping.  ``n_padded`` fixes the flattened row count;
        the identity noise passed to Discovery is appropriate because the
        physical covariance has already been whitened.  Zero-valued padded rows
        are therefore inert.

        This method returns ``None`` when ``K == 0``.  Otherwise it returns only
        Discovery's coefficient-marginalized Woodbury contribution.  The
        physical state-space log determinant and Gaussian normalization are
        added downstream by :class:`~psrspin.likelihood.HybridLikelihood`.

        Schematic example
        -----------------
        .. code-block:: python

            kernel = model.make_whitened_kernel_product(
                residual_key="z",
                design_matrix_key="whitened_design_matrix",
                n_padded=z.size,
            )
            contribution = kernel(
                {
                    **linear_parameters,
                    "z": z,
                    "whitened_design_matrix": whitened_design_matrix,
                }
            )
        """
        if self.n_latent_coefficients == 0:
            return None

        from discovery.matrix import NoiseMatrix1D_novar, WoodburyKernel_varFP

        def whitened_residual(parameters):
            """Read the flattened KF innovation vector from the parameter mapping."""
            return parameters[residual_key]

        whitened_residual.params = [residual_key]

        def whitened_design_matrix(parameters):
            """Read the flattened KF-whitened design matrix from the mapping."""
            return parameters[design_matrix_key]

        whitened_design_matrix.params = [design_matrix_key]
        kernel = WoodburyKernel_varFP(
            NoiseMatrix1D_novar(np.ones(n_padded, dtype=np.float64)),
            whitened_design_matrix,
            self.coefficient_prior,
        )
        return kernel.make_kernelproduct_vary(whitened_residual)


def build_discovery_linear_model(
    dataset: TimingDataset,
    *,
    n_dm_fourier_modes: int,
    n_chromatic_fourier_modes: int,
    n_achromatic_robustness_fourier_modes: int,
    timing_prior: TimingPrior | None,
) -> DiscoveryLinearModel:
    """Build Discovery Fourier GPs and labeled retained-timing prior blocks.

    Each nonzero Fourier count creates one named Discovery power-law process.
    Discovery contributes two latent columns per requested frequency.  Retained
    PINT timing columns are appended without normalization or SVD mixing, using
    the exact label/unit order and the proper covariance supplied by
    ``timing_prior``.  The physical phase, spin, and spin-down columns removed
    by the PINT adapter are consequently not marginalized here.

    ``timing_prior`` is required exactly when the dataset retains timing design
    columns, and its labels and units must match them exactly.  Its covariance
    has already been validated by :class:`~psrspin.config.TimingPriorConfig`.
    The Fourier counts are likewise trusted nonnegative integers from validated
    :class:`~psrspin.config.LinearComponentsConfig`; zero counts simply omit the
    corresponding process.

    Schematic example
    -----------------
    .. code-block:: python

        prior = TimingPrior(
            labels=dataset.timing_design_labels,
            units=dataset.timing_design_units,
            covariance=timing_covariance,
        )
        model = build_discovery_linear_model(
            dataset,
            n_dm_fourier_modes=30,
            n_chromatic_fourier_modes=0,
            n_achromatic_robustness_fourier_modes=0,
            timing_prior=prior,
        )
        # ``model`` supplies T and Phi; it has not evaluated a likelihood.
    """
    from discovery import matrix, signals

    timing_design_matrix = dataset.timing_design_matrix
    timing_labels = dataset.timing_design_labels
    timing_units = dataset.timing_design_units
    n_timing_coefficients = timing_design_matrix.shape[1]
    if n_timing_coefficients:
        if timing_prior is None:
            raise ValueError("timing_prior is required for retained timing columns")
        if timing_prior.labels != timing_labels:
            raise ValueError("timing-prior labels must match retained PINT labels")
        if timing_prior.units != timing_units:
            raise ValueError("timing-prior units must match retained PINT units")
        timing_covariance = timing_prior.covariance
    else:
        if timing_prior is not None:
            raise ValueError(
                "timing_prior must be None without retained timing columns"
            )
        timing_covariance = np.empty((0, 0), dtype=np.float64)

    if all(
        count == 0
        for count in (
            n_dm_fourier_modes,
            n_chromatic_fourier_modes,
            n_achromatic_robustness_fourier_modes,
            n_timing_coefficients,
        )
    ):
        return DiscoveryLinearModel(
            parameter_names=(),
            row_id=dataset.row_id,
            n_dm_fourier_modes=0,
            n_chromatic_fourier_modes=0,
            n_achromatic_robustness_fourier_modes=0,
            timing_design_labels=(),
            timing_design_units=(),
            coefficient_prior=None,
            _design_matrix=np.empty(
                (timing_design_matrix.shape[0], 0), dtype=np.float64
            ),
        )

    psr_proxy = SimpleNamespace(
        name=dataset.pulsar_name,
        toas=dataset.ssb_toa_s,
        freqs=dataset.frequency_mhz,
        pos=dataset.sky_position_icrs,
    )
    gaussian_terms = []
    for _n_modes, fourier_design_factory, name in (
        (n_dm_fourier_modes, signals.fourierbasis_dm, "dmGP"),
        (n_chromatic_fourier_modes, signals.fourierbasis_chrom, "chromaticGP"),
        (
            n_achromatic_robustness_fourier_modes,
            signals.fourierbasis,
            "achromaticRobustnessGP",
        ),
    ):
        if _n_modes:
            gaussian_terms.append(
                signals.makegp_fourier(
                    psr_proxy,
                    signals.powerlaw,
                    _n_modes,
                    fourierbasis=fourier_design_factory,
                    name=name,
                )
            )

    if n_timing_coefficients:
        fixed_timing_covariance = jnp.asarray(timing_covariance)

        def timing_covariance_function(parameters):
            """Return the fixed proper prior in retained PINT coordinates."""
            return fixed_timing_covariance

        timing_covariance_function.params = []
        gaussian_terms.append(
            matrix.VariableGP(
                matrix.NoiseMatrix2D_var(timing_covariance_function),
                timing_design_matrix,
            )
        )

    compound_gp = matrix.CompoundGP(gaussian_terms)
    design_parameters = getattr(compound_gp.F, "params", ())
    parameter_names = tuple(
        sorted(set(design_parameters).union(compound_gp.Phi.params))
    )
    return DiscoveryLinearModel(
        parameter_names=parameter_names,
        row_id=dataset.row_id,
        n_dm_fourier_modes=n_dm_fourier_modes,
        n_chromatic_fourier_modes=n_chromatic_fourier_modes,
        n_achromatic_robustness_fourier_modes=n_achromatic_robustness_fourier_modes,
        timing_design_labels=timing_labels,
        timing_design_units=timing_units,
        coefficient_prior=compound_gp.Phi,
        _design_matrix=compound_gp.F,
    )
