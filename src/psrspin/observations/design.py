"""Build marginalized retained-timing and Fourier-GP terms through Discovery.

The prepared timing boundary supplies separate Fourier-pulsar and labeled
timing-design views. Configuration selects a proper Gaussian prior or an
improper-flat prior for retained timing columns. Pinned Discovery supplies the
Fourier terms and proper coefficient covariance for Woodbury marginalization
after Kalman innovation whitening. Flat timing columns are returned separately
for the hybrid model's combined flat projection. The physical state-space
model remains outside this boundary.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
from types import SimpleNamespace
from typing import Any, assert_never

import jax.numpy as jnp
import numpy as np

from psrspin.config import SelectedFourierGPConfig, TimingPriorConfig
from psrspin.statespace._shapes import VectorD


@dataclass(frozen=True, eq=False)
class DiscoveryLinearModel:
    """Fixed-row design and coefficient prior for marginalized linear terms.

    At a parameter mapping ``theta``, the adapter supplies the combined ``N x K``
    design matrix ``T(theta)`` and a ``K x K`` coefficient covariance
    ``Phi(theta)``.  The Fourier coefficients use Discovery's sine/cosine
    coordinates; Gaussian timing coefficients remain in the original labeled
    PINT coordinates. For a latent coefficient vector ``a``, ``T a`` is
    a row-aligned residual in seconds and ``T Phi T.T`` is a covariance in
    seconds squared.  ``n_design_coeffs`` therefore counts two coefficients
    per requested Fourier frequency plus one per Gaussian timing column.

    ``gaussian_design_labels`` and ``gaussian_design_units`` identify the
    Gaussian timing columns. Improper-flat timing columns are carried in
    ``improper_flat_design_matrix`` with shape ``(n_rows, n_flat)`` and column
    names in ``improper_flat_component_names``. They share the observation row
    order and contribute only to ``n_improper_flat_coefficients``; they have
    no proper coefficient covariance in ``Phi``.

    Instances are normally produced by :func:`build_discovery_linear_model`.
    The object does not itself evaluate a likelihood: downstream code first
    applies the physical Kalman whitening operator to the residual and design
    matrix, then passes those whitened arrays to Discovery's Woodbury algebra.
    """

    parameter_names: tuple[str, ...]
    n_rows: int
    n_dm_fourier_modes: int
    n_chromatic_fourier_modes: int
    n_achromatic_robustness_fourier_modes: int
    gaussian_design_labels: tuple[str, ...]
    gaussian_design_units: tuple[str, ...]
    coefficient_prior: Any = field(repr=False, compare=False)
    _design_matrix: Any = field(repr=False, compare=False)
    improper_flat_design_matrix: np.ndarray = field(repr=False, compare=False)
    improper_flat_component_names: tuple[str, ...]
    selected_fourier_gps: tuple[SelectedFourierGPConfig, ...] = ()

    @property
    def n_design_coeffs(self) -> int:
        """Return the Fourier-plus-Gaussian-timing coefficient dimension."""
        return 2 * (
            self.n_dm_fourier_modes
            + self.n_chromatic_fourier_modes
            + self.n_achromatic_robustness_fourier_modes
            + sum(component.n_fourier_modes for component in self.selected_fourier_gps)
        ) + len(self.gaussian_design_labels)

    @property
    def n_improper_flat_coefficients(self) -> int:
        """Return the number of improper-flat timing columns."""
        return self.improper_flat_design_matrix.shape[1]

    @property
    def component_counts(self) -> dict[str, int]:
        """Return configured Fourier-frequency and Gaussian timing-column counts.

        Built-in and selected Fourier counts are the numbers passed to
        Discovery's basis factories, not their sine/cosine column counts.
        Consequently the total proper latent dimension is twice their sum plus
        ``n_timing_coefficients``, which counts Gaussian timing columns.
        """
        return {
            "n_dm_fourier_modes": self.n_dm_fourier_modes,
            "n_chromatic_fourier_modes": self.n_chromatic_fourier_modes,
            "n_achromatic_robustness_fourier_modes": (
                self.n_achromatic_robustness_fourier_modes
            ),
            "n_timing_coefficients": len(self.gaussian_design_labels),
            **{
                f"n_selected_{component.name}_fourier_modes": component.n_fourier_modes
                for component in self.selected_fourier_gps
            },
        }

    def evaluate_design_matrix(self, parameters: Mapping[str, Any]):
        """Evaluate the combined ``N x K`` design matrix in prepared row order.

        ``parameters`` is forwarded when Discovery constructs a
        parameter-dependent design callable, currently for a free chromatic
        exponent.  Fixed retained-timing, DM, and achromatic matrices are
        returned directly.  The adapter converts the result to JAX ``float64``
        and checks its row and latent-column dimensions; it does not apply
        Kalman whitening.
        """
        design_matrix = (
            self._design_matrix(parameters)
            if callable(self._design_matrix)
            else self._design_matrix
        )
        design_matrix = jnp.asarray(design_matrix, dtype=jnp.float64)
        expected_shape = (self.n_rows, self.n_design_coeffs)
        if design_matrix.shape != expected_shape:
            raise ValueError(f"combined design matrix must have shape {expected_shape}")
        return design_matrix

    def evaluate_coefficient_covariance(self, parameters: Mapping[str, Any]):
        """Evaluate the combined full ``K x K`` coefficient covariance.

        A one-dimensional Fourier-variance vector returned through Discovery is
        promoted to a diagonal matrix, while the configured correlated timing
        prior remains dense.  With no latent coefficients, the immediate result
        is an empty ``(0, 0)`` JAX array and ``parameters`` is unused.
        """
        if self.n_design_coeffs == 0:
            return jnp.empty((0, 0), dtype=jnp.float64)
        covariance = jnp.asarray(
            self.coefficient_prior.getN(parameters), dtype=jnp.float64
        )
        covariance = jnp.diag(covariance) if covariance.ndim == 1 else covariance
        expected_shape = (self.n_design_coeffs, self.n_design_coeffs)
        if covariance.shape != expected_shape:
            raise ValueError(
                f"combined coefficient covariance must have shape {expected_shape}"
            )
        return covariance

    def make_whitened_kernel_product(
        self, *, residual_key: str, design_matrix_key: str
    ):
        """Build a Discovery Woodbury log-kernel for KF-whitened arrays.

        The returned callable reads the whitened residual vector and proper
        design matrix from ``residual_key`` and ``design_matrix_key`` in its
        parameter mapping. Their shapes must be ``(self.n_rows,)`` and
        ``(self.n_rows, self.n_design_coeffs)``. Both arrays contain only realized
        rows, ordered by measurement block and then within each block, with
        padding removed after whitening. The identity noise passed to Discovery
        is appropriate because the physical covariance has already been whitened.

        This method returns ``None`` when ``K == 0``.  Otherwise it returns only
        Discovery's coefficient-marginalized Woodbury contribution.  The
        physical state-space log determinant and Gaussian normalization are
        added downstream by :class:`~psrspin.hybrid.HybridModel`.

        Schematic example
        -----------------
        Here ``z`` and ``whitened_design_matrix`` have already been whitened,
        compacted to realized rows, and projected against any improper-flat
        columns by :class:`~psrspin.hybrid.HybridModel`.

        .. code-block:: python

            kernel = model.make_whitened_kernel_product(
                residual_key="z",
                design_matrix_key="whitened_design_matrix",
            )
            contribution = kernel(
                {
                    **linear_parameters,
                    "z": z,
                    "whitened_design_matrix": whitened_design_matrix,
                }
            )
        """
        if self.n_design_coeffs == 0:
            return None

        from discovery.matrix import NoiseMatrix1D_novar, WoodburyKernel_varFP

        def whitened_residual(parameters):
            """Read the flattened KF innovation vector from the parameter mapping."""
            return parameters[residual_key]

        # Discovery reads parameter dependencies attached to these callables.
        whitened_residual.params = [residual_key]  # type: ignore[attr-defined]

        def whitened_design_matrix(parameters):
            """Read the flattened KF-whitened design matrix from the mapping."""
            return parameters[design_matrix_key]

        whitened_design_matrix.params = [design_matrix_key]  # type: ignore[attr-defined]
        kernel = WoodburyKernel_varFP(
            NoiseMatrix1D_novar(np.ones(self.n_rows, dtype=np.float64)),
            whitened_design_matrix,
            self.coefficient_prior,
        )
        return kernel.make_kernelproduct_vary(whitened_residual)

    def simulate_design_coeffs(
        self, parameters: Mapping[str, Any], *, rng: np.random.Generator
    ) -> VectorD:
        if self.n_design_coeffs == 0:
            return jnp.empty(0, dtype=jnp.float64)
        coefficient_covariance = self.evaluate_coefficient_covariance(parameters)
        design_coeffs = rng.multivariate_normal(
            mean=np.zeros(self.n_design_coeffs, dtype=np.float64),
            cov=coefficient_covariance,
            check_valid="raise",
        )
        return design_coeffs


def build_discovery_linear_model(
    timing_design_view: SimpleNamespace,
    fourier_psr_view: SimpleNamespace,
    *,
    n_dm_fourier_modes: int,
    n_chromatic_fourier_modes: int,
    n_achromatic_robustness_fourier_modes: int,
    timing: TimingPriorConfig,
    selected_fourier_gps: tuple[SelectedFourierGPConfig, ...] = (),
) -> DiscoveryLinearModel:
    """Build proper Discovery terms and separate improper-flat timing columns.

    Each nonzero Fourier count creates one named Discovery power-law process.
    Discovery contributes two latent columns per requested frequency. In
    Gaussian timing mode, retained PINT columns are appended without
    normalization or SVD mixing, using the exact label/unit order and the
    validated proper covariance in ``timing``. In flat timing mode, those
    columns and labels are carried separately from the proper design and
    covariance, including when no Fourier terms are present.

    ``timing`` is a validated configuration. Gaussian labels and units must
    match the retained timing-design view exactly; covariance validity belongs
    to :class:`~psrspin.config.GaussianTimingConfig`. Flat mode requires no
    covariance or timing units, and zero retained columns is a no-op. The
    Fourier counts are trusted nonnegative integers from validated
    :class:`~psrspin.config.LinearComponentsConfig`.

    Physical phase, spin, and spin-down columns are excluded by preprocessing;
    their responses are owned by the physical model.

    Selected GPs use the full-data Fourier grid with zero responses outside
    their exact flag masks. Overlapping selections represent independent GPs
    whose covariances add; values within one selection share one GP.
    """
    from discovery import matrix, signals

    timing_design_matrix = timing_design_view.matrix
    timing_labels = timing_design_view.labels
    timing_units = timing_design_view.units
    n_rows = timing_design_matrix.shape[0]
    if fourier_psr_view.toas.size != n_rows:
        raise ValueError(
            "Discovery Fourier view must have the same number of rows as the timing-design view"
        )
    if timing.mode == "gaussian_marginalized":
        if timing.labels != timing_labels:
            raise ValueError("timing-prior labels must match retained PINT labels")
        if timing.units != timing_units:
            raise ValueError("timing-prior units must match retained PINT units")
        gaussian_design_labels = timing_labels
        gaussian_design_units = timing.units
        timing_covariance = np.asarray(timing.covariance, dtype=np.float64)
        improper_flat_design_matrix = np.empty((n_rows, 0), dtype=np.float64)
        improper_flat_component_names = ()
    elif timing.mode == "improper_flat_marginalized":
        gaussian_design_labels = ()
        gaussian_design_units = ()
        timing_covariance = np.empty((0, 0), dtype=np.float64)
        improper_flat_design_matrix = timing_design_matrix
        improper_flat_component_names = timing_labels
    else:
        assert_never(timing)
    n_gaussian_timing_coefficients = len(gaussian_design_labels)

    if not selected_fourier_gps and all(
        count == 0
        for count in (
            n_dm_fourier_modes,
            n_chromatic_fourier_modes,
            n_achromatic_robustness_fourier_modes,
            n_gaussian_timing_coefficients,
        )
    ):
        return DiscoveryLinearModel(
            parameter_names=(),
            n_rows=n_rows,
            n_dm_fourier_modes=0,
            n_chromatic_fourier_modes=0,
            n_achromatic_robustness_fourier_modes=0,
            gaussian_design_labels=gaussian_design_labels,
            gaussian_design_units=gaussian_design_units,
            coefficient_prior=None,
            _design_matrix=np.empty(
                (timing_design_matrix.shape[0], 0), dtype=np.float64
            ),
            improper_flat_design_matrix=improper_flat_design_matrix,
            improper_flat_component_names=improper_flat_component_names,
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
                    fourier_psr_view,
                    signals.powerlaw,
                    _n_modes,
                    fourierbasis=fourier_design_factory,
                    name=name,
                )
            )

    for component in selected_fourier_gps:
        if component.flag not in fourier_psr_view.flags:
            raise ValueError(f"selected Fourier GP flag is absent: {component.flag}")
        flags = fourier_psr_view.flags[component.flag]
        missing = [value for value in component.values if not np.any(flags == value)]
        if missing:
            raise ValueError(
                f"selected Fourier GP {component.name} has absent flag values: {missing}"
            )
        mask = np.isin(flags, component.values)

        def selected_basis(psr, components, T=None, *, row_mask=mask):
            # Mask after constructing the full-span grid, not before.
            frequencies, widths, basis = signals.fourierbasis(psr, components, T)
            return frequencies, widths, basis * row_mask[:, None]

        gaussian_terms.append(
            signals.makegp_fourier(
                fourier_psr_view,
                signals.powerlaw,
                component.n_fourier_modes,
                fourierbasis=selected_basis,
                name=component.name,
            )
        )

    if n_gaussian_timing_coefficients:
        fixed_timing_covariance = jnp.asarray(timing_covariance)

        def timing_covariance_function(parameters):
            """Return the fixed proper prior in retained PINT coordinates."""
            return fixed_timing_covariance

        # Discovery requires an empty dependency list for this fixed covariance.
        timing_covariance_function.params = []  # type: ignore[attr-defined]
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
        n_rows=n_rows,
        n_dm_fourier_modes=n_dm_fourier_modes,
        n_chromatic_fourier_modes=n_chromatic_fourier_modes,
        n_achromatic_robustness_fourier_modes=n_achromatic_robustness_fourier_modes,
        gaussian_design_labels=gaussian_design_labels,
        gaussian_design_units=gaussian_design_units,
        coefficient_prior=compound_gp.Phi,
        _design_matrix=compound_gp.F,
        improper_flat_design_matrix=improper_flat_design_matrix,
        improper_flat_component_names=improper_flat_component_names,
        selected_fourier_gps=selected_fourier_gps,
    )
