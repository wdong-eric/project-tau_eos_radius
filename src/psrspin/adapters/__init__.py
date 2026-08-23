"""Isolated boundaries to external timing and inference packages.

The PINT boundary performs one-shot timing preprocessing and returns a
canonical, package-independent timing dataset.  The Discovery boundaries own
standard white-noise conventions, ECORR supports, Fourier bases, power-law
coefficient priors, and marginalized linear algebra.  Physical two-component
dynamics and Kalman propagation remain in :mod:`psrspin`.
"""
