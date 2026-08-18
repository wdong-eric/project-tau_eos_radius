"""Marginalized timing uncertainty and Fourier GP terms owned by pinned Discovery."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
from types import SimpleNamespace
from typing import Any

import jax.numpy as jnp
import numpy as np

from psrspin.timing_dataset import TimingDataset


@dataclass
class TimingPrior:
    """Zero-mean Gaussian prior in exact PINT timing coordinates."""

    labels: tuple[str, ...]
    units: tuple[str, ...]
    covariance: Any = field(repr=False, compare=False)


@dataclass
class DiscoveryLinearModel:
    """One marginalized linear model in original timing coordinates."""

    parameter_names: tuple[str, ...]
    n_latent_coefficients: int
    row_id: np.ndarray
    n_dm_fourier_modes: int
    n_chromatic_fourier_modes: int
    n_achromatic_robustness_fourier_modes: int
    timing_design_labels: tuple[str, ...]
    timing_design_units: tuple[str, ...]
    coefficient_prior: Any = field(repr=False, compare=False)
    _design_matrix: Any = field(repr=False, compare=False)

    @property
    def component_counts(self) -> dict[str, int]:
        return {
            "n_dm_fourier_modes": self.n_dm_fourier_modes,
            "n_chromatic_fourier_modes": self.n_chromatic_fourier_modes,
            "n_achromatic_robustness_fourier_modes": (
                self.n_achromatic_robustness_fourier_modes
            ),
            "n_timing_coefficients": len(self.timing_design_labels),
        }

    def evaluate_design_matrix(self, parameters: Mapping[str, Any]):
        """Return the combined N-by-K design matrix in dataset row order."""
        design_matrix = (
            self._design_matrix(parameters)
            if callable(self._design_matrix)
            else self._design_matrix
        )
        design_matrix = jnp.asarray(design_matrix, dtype=jnp.float64)
        expected_shape = (self.row_id.size, self.n_latent_coefficients)
        if design_matrix.shape != expected_shape:
            raise ValueError(
                f"Discovery design matrix must have shape {expected_shape}"
            )
        return design_matrix

    def evaluate_coefficient_covariance(self, parameters: Mapping[str, Any]):
        """Return Discovery's full K-by-K coefficient covariance."""
        if self.n_latent_coefficients == 0:
            return jnp.empty((0, 0), dtype=jnp.float64)
        covariance = jnp.asarray(
            self.coefficient_prior.getN(dict(parameters)), dtype=jnp.float64
        )
        covariance = jnp.diag(covariance) if covariance.ndim == 1 else covariance
        expected_shape = (
            self.n_latent_coefficients,
            self.n_latent_coefficients,
        )
        if covariance.shape != expected_shape:
            raise ValueError(
                f"Discovery coefficient covariance must have shape {expected_shape}"
            )
        return covariance

    def make_whitened_kernel_product(
        self, *, residual_key: str, design_matrix_key: str, n_padded: int
    ):
        """Build Discovery's Woodbury product for KF-whitened arrays."""
        if self.n_latent_coefficients == 0:
            return None

        from discovery.matrix import NoiseMatrix1D_novar, WoodburyKernel_varFP

        def whitened_residual(parameters):
            return parameters[residual_key]

        whitened_residual.params = [residual_key]

        def whitened_design_matrix(parameters):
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
    """Build the fixed Discovery GP and proper labeled timing-prior blocks."""
    from discovery import matrix, signals

    for name, count in (
        ("n_dm_fourier_modes", n_dm_fourier_modes),
        ("n_chromatic_fourier_modes", n_chromatic_fourier_modes),
        (
            "n_achromatic_robustness_fourier_modes",
            n_achromatic_robustness_fourier_modes,
        ),
    ):
        if isinstance(count, bool) or not isinstance(count, (int, np.integer)):
            raise TypeError(f"{name} must be an integer")
        if count < 0:
            raise ValueError(f"{name} cannot be negative")

    timing_design_matrix = dataset.timing_design_matrix
    timing_labels = dataset.timing_design_labels
    timing_units = dataset.timing_design_units
    n_timing_coefficients = timing_design_matrix.shape[1]
    if n_timing_coefficients:
        if timing_prior is None:
            raise ValueError("timing_prior is required for retained timing columns")
        if tuple(timing_prior.labels) != timing_labels:
            raise ValueError("timing-prior labels must match retained PINT labels")
        if tuple(timing_prior.units) != timing_units:
            raise ValueError("timing-prior units must match retained PINT units")
        timing_covariance = np.asarray(timing_prior.covariance, dtype=np.float64)
        if timing_covariance.shape != (
            n_timing_coefficients,
            n_timing_coefficients,
        ):
            raise ValueError(
                "timing-prior covariance must match the retained timing columns"
            )
        if not np.all(np.isfinite(timing_covariance)) or not np.array_equal(
            timing_covariance, timing_covariance.T
        ):
            raise ValueError("timing-prior covariance must be finite and symmetric")
        try:
            np.linalg.cholesky(timing_covariance)
        except np.linalg.LinAlgError as exc:
            raise ValueError("timing-prior covariance must be SPD") from exc
    else:
        if timing_prior is not None:
            raise ValueError(
                "timing_prior must be None without retained timing columns"
            )
        timing_covariance = np.empty((0, 0), dtype=np.float64)

    n_latent_coefficients = (
        2
        * (
            n_dm_fourier_modes
            + n_chromatic_fourier_modes
            + n_achromatic_robustness_fourier_modes
        )
        + n_timing_coefficients
    )
    if n_latent_coefficients == 0:
        return DiscoveryLinearModel(
            parameter_names=(),
            n_latent_coefficients=0,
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

    proxy = SimpleNamespace(
        name=dataset.pulsar_name,
        toas=dataset.ssb_toa_s,
        freqs=dataset.frequency_mhz,
        pos=dataset.sky_position_icrs,
    )
    gaussian_terms = []
    for n_fourier_modes, fourier_design_factory, name in (
        (n_dm_fourier_modes, signals.fourierbasis_dm, "dmGP"),
        (n_chromatic_fourier_modes, signals.fourierbasis_chrom, "chromaticGP"),
        (
            n_achromatic_robustness_fourier_modes,
            signals.fourierbasis,
            "achromaticRobustnessGP",
        ),
    ):
        if n_fourier_modes:
            gaussian_terms.append(
                signals.makegp_fourier(
                    proxy,
                    signals.powerlaw,
                    int(n_fourier_modes),
                    fourierbasis=fourier_design_factory,
                    name=name,
                )
            )

    if n_timing_coefficients:
        fixed_timing_covariance = jnp.asarray(timing_covariance)

        def timing_covariance_function(parameters):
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
        n_latent_coefficients=n_latent_coefficients,
        row_id=dataset.row_id,
        n_dm_fourier_modes=int(n_dm_fourier_modes),
        n_chromatic_fourier_modes=int(n_chromatic_fourier_modes),
        n_achromatic_robustness_fourier_modes=int(
            n_achromatic_robustness_fourier_modes
        ),
        timing_design_labels=timing_labels,
        timing_design_units=timing_units,
        coefficient_prior=compound_gp.Phi,
        _design_matrix=compound_gp.F,
    )
