import marimo

__generated_with = "0.20.2"
app = marimo.App(width="medium")


@app.cell
def _():
    import marimo as mo

    import arviz as az
    import jax
    import jax.numpy as jnp
    import matplotlib.pyplot as plt
    import numpy as np
    import numpyro
    import numpyro.distributions as dist

    from timkf.kalman import KalmanFilterStandard, PreparedKFInputs
    from timkf.models.utils.caputo import caputo_l1_matrix
    from timkf.sampling import (
        format_nuts_diagnostics_summary,
        run_numpyro_model_nuts,
    )
    from timkf.simulation import sample_gaussian_psd

    jax.config.update("jax_enable_x64", True)
    numpyro.enable_x64()
    return (
        KalmanFilterStandard,
        PreparedKFInputs,
        caputo_l1_matrix,
        dist,
        format_nuts_diagnostics_summary,
        jnp,
        mo,
        np,
        numpyro,
        plt,
        run_numpyro_model_nuts,
        sample_gaussian_psd,
    )


@app.cell
def _(mo):
    _intro_md = r"""
    # DM red-noise injection test with model misspecification

    This notebook creates a small dispersion-measure injection problem for pulsar
    timing after the timing analysis has already produced sensible DM estimates,
    for example from wideband timing or a DMX-like preprocessing step. The
    observation equation is therefore

    \[
    y_i = {\rm DM}(t_i) + \epsilon_i.
    \]

    The injected measurement noise is fixed by a slider and interpreted as the
    already-calibrated DM uncertainty, equivalent to using `EFAC = 1` and
    `EQUAD = 0` after that preprocessing. The target DM spectrum has
    known slope \(S_{\rm DM}(f)\propto f^{-8/3}\). We use two injection
    branches:

    1. a finite spectral Gaussian-process injection;
    2. a hybrid Caputo-plus-integer state-space injection.

    Each injected dataset is then fit with three one-parameter models using
    NUTS:

    1. first-order linear Kalman filter with DM as a random walk;
    2. spectral GP with the known slope;
    3. hybrid Caputo fractional filter with the known slope.

    All three fitted models sample the same reference spectral-amplitude
    parameter. The hybrid and random-walk amplitudes are mapped to their
    innovation scales through their transfer functions at the reference
    frequency. The random-walk model is still misspecified because its spectrum
    falls as \(f^{-2}\), not \(f^{-8/3}\).
    """
    mo.md(_intro_md)
    return


@app.cell
def _(mo):
    seed_control = mo.ui.number(value=20260402, label="random seed")
    n_epoch_control = mo.ui.slider(
        start=24,
        stop=56,
        step=4,
        value=32,
        label="number of observing epochs",
    )
    spectrum_amp_control = mo.ui.slider(
        start=0.2,
        stop=6.0,
        step=0.2,
        value=2.0,
        label="DM spectrum amplitude at 1/yr [1e-4 pc cm^-3]",
    )
    measurement_noise_control = mo.ui.slider(
        start=0.05,
        stop=2.0,
        step=0.05,
        value=0.30,
        label="fixed DM measurement std [1e-4 pc cm^-3]",
    )
    caputo_drift_control = mo.ui.slider(
        start=-1.0,
        stop=-0.0,
        step=0.05,
        value=-0.7,
        label="Caputo drift a (hybrid model)",
    )
    integer_drift_control = mo.ui.slider(
        start=-1.0,
        stop=-0.0,
        step=0.05,
        value=-0.25,
        label="Integer drift b (hybrid model)",
    )
    num_warmup_control = mo.ui.slider(
        start=40,
        stop=400,
        step=20,
        value=100,
        label="NUTS warmup",
    )
    num_samples_control = mo.ui.slider(
        start=40,
        stop=600,
        step=20,
        value=120,
        label="NUTS samples",
    )
    run_nuts_button = mo.ui.run_button(label="Run 6 NUTS fits")

    mo.vstack(
        [
            mo.md("### Controls"),
            seed_control,
            n_epoch_control,
            spectrum_amp_control,
            measurement_noise_control,
            caputo_drift_control,
            integer_drift_control,
            num_warmup_control,
            num_samples_control,
            run_nuts_button,
        ]
    )
    return (
        caputo_drift_control,
        integer_drift_control,
        measurement_noise_control,
        n_epoch_control,
        num_samples_control,
        num_warmup_control,
        run_nuts_button,
        seed_control,
        spectrum_amp_control,
    )


@app.cell
def _(
    caputo_drift_control,
    integer_drift_control,
    measurement_noise_control,
    n_epoch_control,
    num_samples_control,
    num_warmup_control,
    seed_control,
    spectrum_amp_control,
):
    seed_value = int(seed_control.value)
    n_epochs = int(n_epoch_control.value)
    num_warmup = int(num_warmup_control.value)
    num_samples = int(num_samples_control.value)

    beta_psd = 8.0 / 3.0
    caputo_order = 0.5 * beta_psd - 1.0
    if not 0.0 < caputo_order < 1.0:
        raise ValueError("The hybrid Caputo model requires 2 < beta_psd < 4.")

    span_yr = 8.0
    reference_frequency_yr = 1.0
    spectrum_amp_true = float(spectrum_amp_control.value) * 1.0e-4
    measurement_std = float(measurement_noise_control.value) * 1.0e-4
    caputo_drift_true = float(caputo_drift_control.value)
    integer_drift_true = float(integer_drift_control.value)

    log10_spectrum_amp_prior = (-6.5, -2.5)
    return (
        beta_psd,
        caputo_drift_true,
        caputo_order,
        integer_drift_true,
        log10_spectrum_amp_prior,
        measurement_std,
        n_epochs,
        num_samples,
        num_warmup,
        reference_frequency_yr,
        seed_value,
        span_yr,
        spectrum_amp_true,
    )


@app.cell
def _(measurement_std, n_epochs, np, seed_value, span_yr):
    schedule_rng = np.random.default_rng(seed_value)
    nominal_time_yr = np.linspace(0.0, span_yr, n_epochs, dtype=np.float64)
    cadence_yr = nominal_time_yr[1] - nominal_time_yr[0]
    jitter_yr = schedule_rng.uniform(
        -0.18 * cadence_yr, 0.18 * cadence_yr, size=n_epochs
    )
    time_yr = np.sort(nominal_time_yr + jitter_yr)
    time_yr -= time_yr[0]

    meas_var = np.full(n_epochs, measurement_std**2, dtype=np.float64)
    return meas_var, time_yr


@app.cell
def _(
    KalmanFilterStandard,
    PreparedKFInputs,
    caputo_l1_matrix,
    dist,
    jnp,
    np,
    numpyro,
    sample_gaussian_psd,
):
    def spectral_unit_covariance(times, beta, reference_frequency, n_modes):
        times = np.asarray(times, dtype=np.float64).reshape(-1)
        if times.ndim != 1 or times.size < 2:
            raise ValueError("times must be a 1D array with at least two entries")
        if beta <= 0.0:
            raise ValueError("beta must be positive")

        span = times[-1] - times[0]
        if span <= 0.0:
            raise ValueError("times must have positive span")
        frequencies = np.arange(1, int(n_modes) + 1, dtype=np.float64) / span
        phase = 2.0 * np.pi * (times[:, None] - times[0]) * frequencies[None, :]
        weights = (frequencies / reference_frequency) ** (-beta)
        basis = np.concatenate([np.cos(phase), np.sin(phase)], axis=1)
        basis *= np.sqrt(np.concatenate([weights, weights]))[None, :]
        cov = basis @ basis.T
        return 0.5 * (cov + cov.T)

    def hybrid_transfer_power(frequency, alpha, caputo_drift, integer_drift):
        omega = 2.0 * jnp.pi * jnp.asarray(frequency, dtype=jnp.float64)
        caputo_term = (
            omega ** (2.0 * alpha)
            - 2.0
            * caputo_drift
            * jnp.cos(0.5 * jnp.pi * alpha)
            * omega**alpha
            + caputo_drift**2
        )
        integer_term = omega**2 + integer_drift**2
        return 1.0 / (integer_term * caputo_term)

    def random_walk_transfer_power(frequency):
        omega = 2.0 * jnp.pi * jnp.asarray(frequency, dtype=jnp.float64)
        return 1.0 / omega**2

    def hybrid_eta_from_spectrum_amp(
        spectrum_amp,
        reference_frequency,
        alpha,
        caputo_drift,
        integer_drift,
    ):
        transfer_power = hybrid_transfer_power(
            reference_frequency, alpha, caputo_drift, integer_drift
        )
        return jnp.asarray(spectrum_amp, dtype=jnp.float64) / jnp.sqrt(transfer_power)

    def rw_sigma_from_spectrum_amp(spectrum_amp, reference_frequency):
        transfer_power = random_walk_transfer_power(reference_frequency)
        return jnp.asarray(spectrum_amp, dtype=jnp.float64) / jnp.sqrt(transfer_power)

    def simulate_dm_measurements(rng, dm_values, meas_var):
        dm_values = np.asarray(dm_values, dtype=np.float64).reshape(-1)
        meas_var = np.asarray(meas_var, dtype=np.float64).reshape(-1)
        if meas_var.shape != dm_values.shape:
            raise ValueError("meas_var must have one entry per epoch")

        y = np.zeros_like(dm_values, dtype=np.float64)
        for epoch in range(dm_values.size):
            y[epoch] = dm_values[epoch] + rng.normal(0.0, np.sqrt(meas_var[epoch]))
        return y

    def build_hybrid_caputo_unit_matrices(
        times,
        alpha,
        caputo_drift,
        integer_drift,
    ):
        times_jax = jnp.asarray(times, dtype=jnp.float64)
        caputo_operator = np.asarray(caputo_l1_matrix(times_jax, alpha), dtype=np.float64)
        times_np = np.asarray(times, dtype=np.float64)
        dts = np.diff(times_np)
        if np.any(dts <= 0.0):
            raise ValueError("times must be strictly increasing")

        n_obs = times_np.size
        n_steps = n_obs - 1
        stage_dim = n_obs
        state_dim = 2 * stage_dim
        F = np.zeros((n_steps, state_dim, state_dim), dtype=np.float64)
        noise_vectors = np.zeros((n_steps, state_dim), dtype=np.float64)
        state_slot = np.arange(stage_dim, dtype=np.int64)

        for step, n_now in enumerate(np.arange(1, n_obs, dtype=np.int64)):
            caputo_denominator = caputo_operator[n_now, n_now] - caputo_drift
            integer_denominator = 1.0 - integer_drift * dts[step]
            if caputo_denominator <= 0.0:
                raise ValueError("Caputo denominator must be positive")
            if integer_denominator <= 0.0:
                raise ValueError("integer-stage denominator must be positive")

            history_index = n_now - 1 - state_slot
            has_history = history_index >= 0
            safe_history_index = np.where(has_history, history_index, 0)
            caputo_row = np.where(
                has_history,
                -caputo_operator[n_now, safe_history_index] / caputo_denominator,
                0.0,
            )
            z_noise_gain = 1.0 / caputo_denominator
            x_previous_gain = 1.0 / integer_denominator
            x_z_gain = dts[step] / integer_denominator

            F[step, 0, 0] = x_previous_gain
            F[step, 0, stage_dim:] = x_z_gain * caputo_row
            F[step, stage_dim, stage_dim:] = caputo_row
            F[step, 1 : n_now + 1, 0:n_now] = np.eye(n_now)
            F[
                step,
                stage_dim + 1 : stage_dim + n_now + 1,
                stage_dim : stage_dim + n_now,
            ] = np.eye(n_now)

            noise_vectors[step, 0] = x_z_gain * z_noise_gain
            noise_vectors[step, stage_dim] = z_noise_gain

        unit_Q = noise_vectors[:, :, None] * noise_vectors[:, None, :]
        return F, unit_Q

    def simulate_hybrid_dm(
        rng,
        times,
        alpha,
        caputo_drift,
        integer_drift,
        eta_std,
    ):
        F, unit_Q = build_hybrid_caputo_unit_matrices(
            times, alpha, caputo_drift, integer_drift
        )
        n_obs = np.asarray(times).size
        state = np.zeros(F.shape[-1], dtype=np.float64)
        state_path = np.zeros((n_obs, F.shape[-1]), dtype=np.float64)
        for epoch in range(1, n_obs):
            process_noise = sample_gaussian_psd(rng, eta_std**2 * unit_Q[epoch - 1])
            state = F[epoch - 1] @ state + process_noise
            state_path[epoch] = state
        return state_path[:, 0]

    def make_observation_tensors(y_values, meas_var, n_states):
        y = np.asarray(y_values, dtype=np.float64).reshape(-1, 1)
        var = np.asarray(meas_var, dtype=np.float64).reshape(-1)
        n_obs = var.size
        if y.shape[0] != n_obs:
            raise ValueError("y_values and meas_var must have one entry per epoch")
        H = np.zeros((n_obs, 1, n_states), dtype=np.float64)
        H[:, 0, 0] = 1.0
        R = np.zeros((n_obs, 1, 1), dtype=np.float64)
        for epoch in range(n_obs):
            R[epoch, 0, 0] = var[epoch]
        return y, H, R

    def update_initial_condition(y0, H0, R0, x0, P0):
        y0 = jnp.asarray(y0, dtype=jnp.float64)
        H0 = jnp.asarray(H0, dtype=jnp.float64)
        R0 = jnp.asarray(R0, dtype=jnp.float64)
        P0_HT = P0 @ H0.T
        S0 = H0 @ P0_HT + R0
        K0 = jnp.linalg.solve(S0, P0_HT.T).T
        x0 = x0 + K0 @ (y0 - H0 @ x0)
        I0 = jnp.eye(x0.size, dtype=jnp.float64)
        P0 = (I0 - K0 @ H0) @ P0 @ (I0 - K0 @ H0).T + K0 @ R0 @ K0.T
        return x0, 0.5 * (P0 + P0.T)

    def rw_kf_loglike(log10_spectrum_amp, y_values, meas_var, times, reference_frequency):
        spectrum_amp = jnp.power(10.0, log10_spectrum_amp)
        rw_sigma = rw_sigma_from_spectrum_amp(spectrum_amp, reference_frequency)
        times_jax = jnp.asarray(times, dtype=jnp.float64)
        dts = jnp.diff(times_jax)
        n_obs = int(np.asarray(times).size)
        y, H, R = make_observation_tensors(y_values, meas_var, 1)
        x0 = jnp.zeros(1, dtype=jnp.float64)
        P0 = jnp.eye(1, dtype=jnp.float64) * 1.0e-6
        x0, P0 = update_initial_condition(y[0], H[0], R[0], x0, P0)
        prepared = PreparedKFInputs(
            numeric_impl="jax",
            y=y,
            H=H,
            R=R,
            F=jnp.ones((n_obs - 1, 1, 1), dtype=jnp.float64),
            B=jnp.zeros((n_obs - 1, 1), dtype=jnp.float64),
            Q=(rw_sigma**2 * dts)[:, None, None],
            x0=x0,
            P0=P0,
            mask=jnp.ones_like(y, dtype=jnp.float64),
            obs_dim_by_epoch=np.ones(n_obs, dtype=np.int32),
        )
        return KalmanFilterStandard(prepared).get_likelihood(use_pkf=False)

    def rw_kf_estimate(log10_spectrum_amp, y_values, meas_var, times, reference_frequency):
        spectrum_amp = jnp.power(10.0, log10_spectrum_amp)
        rw_sigma = rw_sigma_from_spectrum_amp(spectrum_amp, reference_frequency)
        times_jax = jnp.asarray(times, dtype=jnp.float64)
        dts = jnp.diff(times_jax)
        n_obs = int(np.asarray(times).size)
        y, H, R = make_observation_tensors(y_values, meas_var, 1)
        x0 = jnp.zeros(1, dtype=jnp.float64)
        P0 = jnp.eye(1, dtype=jnp.float64) * 1.0e-6
        x0, P0 = update_initial_condition(y[0], H[0], R[0], x0, P0)
        prepared = PreparedKFInputs(
            numeric_impl="jax",
            y=y,
            H=H,
            R=R,
            F=jnp.ones((n_obs - 1, 1, 1), dtype=jnp.float64),
            B=jnp.zeros((n_obs - 1, 1), dtype=jnp.float64),
            Q=(rw_sigma**2 * dts)[:, None, None],
            x0=x0,
            P0=P0,
            mask=jnp.ones_like(y, dtype=jnp.float64),
            obs_dim_by_epoch=np.ones(n_obs, dtype=np.int32),
        )
        states = KalmanFilterStandard(prepared).get_states()
        return np.concatenate(
            [np.asarray(x0[:1], dtype=np.float64), np.asarray(states.x_filt[:, 0])]
        )

    def gp_loglike(log10_spectrum_amp, y_values, meas_var, dm_unit_cov):
        spectrum_amp = jnp.power(10.0, log10_spectrum_amp)
        y_flat = jnp.asarray(y_values, dtype=jnp.float64).reshape(-1)
        dm_cov = jnp.asarray(dm_unit_cov, dtype=jnp.float64)
        cov = spectrum_amp**2 * dm_cov
        cov += jnp.diag(jnp.asarray(meas_var, dtype=jnp.float64).reshape(-1))
        chol = jnp.linalg.cholesky(cov)
        alpha_vec = jnp.linalg.solve(chol.T, jnp.linalg.solve(chol, y_flat))
        logdet = 2.0 * jnp.sum(jnp.log(jnp.diag(chol)))
        return -0.5 * (
            logdet + y_flat @ alpha_vec + y_flat.size * jnp.log(2.0 * jnp.pi)
        )

    def gp_posterior_mean(log10_spectrum_amp, y_values, meas_var, dm_unit_cov):
        spectrum_amp = 10.0 ** float(log10_spectrum_amp)
        y_flat = np.asarray(y_values, dtype=np.float64).reshape(-1)
        dm_cov = np.asarray(dm_unit_cov, dtype=np.float64)
        latent_cov = spectrum_amp**2 * dm_cov
        data_cov = latent_cov + np.diag(np.asarray(meas_var, dtype=np.float64))
        return latent_cov @ np.linalg.solve(data_cov, y_flat)

    def caputo_kf_loglike(
        log10_spectrum_amp,
        y_values,
        meas_var,
        F_caputo,
        unit_Q_caputo,
        reference_frequency,
        alpha,
        caputo_drift,
        integer_drift,
    ):
        spectrum_amp = jnp.power(10.0, log10_spectrum_amp)
        eta_std = hybrid_eta_from_spectrum_amp(
            spectrum_amp,
            reference_frequency,
            alpha,
            caputo_drift,
            integer_drift,
        )
        F = jnp.asarray(F_caputo, dtype=jnp.float64)
        unit_Q = jnp.asarray(unit_Q_caputo, dtype=jnp.float64)
        n_obs = int(np.asarray(y_values).shape[0])
        state_dim = int(F.shape[-1])
        stage_dim = n_obs
        y, H, R = make_observation_tensors(y_values, meas_var, state_dim)
        x0 = jnp.zeros(state_dim, dtype=jnp.float64)
        P0 = jnp.zeros((state_dim, state_dim), dtype=jnp.float64)
        P0 = P0.at[0, 0].set(1.0e-6)
        P0 = P0.at[stage_dim, stage_dim].set(1.0e-6)
        x0, P0 = update_initial_condition(y[0], H[0], R[0], x0, P0)
        prepared = PreparedKFInputs(
            numeric_impl="jax",
            y=y,
            H=H,
            R=R,
            F=F,
            B=jnp.zeros((n_obs - 1, state_dim), dtype=jnp.float64),
            Q=eta_std**2 * unit_Q,
            x0=x0,
            P0=P0,
            mask=jnp.ones_like(y, dtype=jnp.float64),
            obs_dim_by_epoch=np.ones(n_obs, dtype=np.int32),
        )
        return KalmanFilterStandard(prepared).get_likelihood(use_pkf=False)

    def caputo_kf_estimate(
        log10_spectrum_amp,
        y_values,
        meas_var,
        F_caputo,
        unit_Q_caputo,
        reference_frequency,
        alpha,
        caputo_drift,
        integer_drift,
    ):
        spectrum_amp = jnp.power(10.0, log10_spectrum_amp)
        eta_std = hybrid_eta_from_spectrum_amp(
            spectrum_amp,
            reference_frequency,
            alpha,
            caputo_drift,
            integer_drift,
        )
        F = jnp.asarray(F_caputo, dtype=jnp.float64)
        unit_Q = jnp.asarray(unit_Q_caputo, dtype=jnp.float64)
        n_obs = int(np.asarray(y_values).shape[0])
        state_dim = int(F.shape[-1])
        stage_dim = n_obs
        y, H, R = make_observation_tensors(y_values, meas_var, state_dim)
        x0 = jnp.zeros(state_dim, dtype=jnp.float64)
        P0 = jnp.zeros((state_dim, state_dim), dtype=jnp.float64)
        P0 = P0.at[0, 0].set(1.0e-6)
        P0 = P0.at[stage_dim, stage_dim].set(1.0e-6)
        x0, P0 = update_initial_condition(y[0], H[0], R[0], x0, P0)
        prepared = PreparedKFInputs(
            numeric_impl="jax",
            y=y,
            H=H,
            R=R,
            F=F,
            B=jnp.zeros((n_obs - 1, state_dim), dtype=jnp.float64),
            Q=eta_std**2 * unit_Q,
            x0=x0,
            P0=P0,
            mask=jnp.ones_like(y, dtype=jnp.float64),
            obs_dim_by_epoch=np.ones(n_obs, dtype=np.int32),
        )
        states = KalmanFilterStandard(prepared).get_states()
        return np.concatenate(
            [np.asarray(x0[:1], dtype=np.float64), np.asarray(states.x_filt[:, 0])]
        )

    def one_parameter_model(loglike_fn, low, high, site_name):
        def _model():
            value = numpyro.sample(
                site_name,
                dist.Uniform(
                    jnp.asarray(low, dtype=jnp.float64),
                    jnp.asarray(high, dtype=jnp.float64),
                ),
            )
            numpyro.factor("loglike", jnp.asarray(loglike_fn(value), dtype=jnp.float64))

        _model._timkf_sampled_param_names = (site_name,)
        return _model

    return (
        build_hybrid_caputo_unit_matrices,
        caputo_kf_estimate,
        caputo_kf_loglike,
        gp_loglike,
        gp_posterior_mean,
        hybrid_eta_from_spectrum_amp,
        hybrid_transfer_power,
        one_parameter_model,
        random_walk_transfer_power,
        rw_kf_estimate,
        rw_kf_loglike,
        simulate_dm_measurements,
        simulate_hybrid_dm,
        spectral_unit_covariance,
    )


@app.cell
def _(
    beta_psd,
    caputo_drift_true,
    caputo_order,
    hybrid_eta_from_spectrum_amp,
    integer_drift_true,
    jnp,
    meas_var,
    n_epochs,
    np,
    reference_frequency_yr,
    seed_value,
    simulate_dm_measurements,
    simulate_hybrid_dm,
    spectral_unit_covariance,
    spectrum_amp_true,
    time_yr,
):
    injection_rng = np.random.default_rng(seed_value + 1)
    gp_unit_cov = spectral_unit_covariance(
        time_yr,
        beta_psd,
        reference_frequency_yr,
        n_modes=max(16, n_epochs // 2),
    )
    gp_chol = np.linalg.cholesky(gp_unit_cov + 1.0e-12 * np.eye(n_epochs))
    gp_dm_true = spectrum_amp_true * (
        gp_chol @ injection_rng.normal(size=n_epochs)
    )
    gp_y = simulate_dm_measurements(injection_rng, gp_dm_true, meas_var)

    hybrid_rng = np.random.default_rng(seed_value + 2)
    hybrid_eta_std_true = float(
        hybrid_eta_from_spectrum_amp(
            jnp.asarray(spectrum_amp_true, dtype=jnp.float64),
            reference_frequency_yr,
            caputo_order,
            caputo_drift_true,
            integer_drift_true,
        )
    )
    hybrid_dm_true = simulate_hybrid_dm(
        hybrid_rng,
        time_yr,
        caputo_order,
        caputo_drift_true,
        integer_drift_true,
        hybrid_eta_std_true,
    )
    hybrid_y = simulate_dm_measurements(hybrid_rng, hybrid_dm_true, meas_var)
    injection_data = {
        "GP injection": {
            "dm_true": gp_dm_true,
            "y": gp_y,
            "truth_log10_spectrum_amp": np.log10(spectrum_amp_true),
        },
        "Hybrid Caputo injection": {
            "dm_true": hybrid_dm_true,
            "y": hybrid_y,
            "truth_log10_spectrum_amp": np.log10(spectrum_amp_true),
        },
    }
    return gp_unit_cov, hybrid_eta_std_true, injection_data


@app.cell
def _(
    build_hybrid_caputo_unit_matrices,
    caputo_drift_true,
    caputo_order,
    integer_drift_true,
    np,
    reference_frequency_yr,
    time_yr,
):
    F_caputo, unit_Q_caputo = build_hybrid_caputo_unit_matrices(
        time_yr,
        caputo_order,
        caputo_drift_true,
        integer_drift_true,
    )
    _shape_check = {
        "caputo_state_dim": int(F_caputo.shape[-1]),
        "n_obs": int(time_yr.size),
        "reference_frequency_yr": float(reference_frequency_yr),
        "unit_Q_rank_hint": int(np.linalg.matrix_rank(unit_Q_caputo[0])),
    }
    return F_caputo, unit_Q_caputo


@app.cell
def _(
    F_caputo,
    caputo_drift_true,
    caputo_kf_loglike,
    caputo_order,
    gp_loglike,
    gp_unit_cov,
    injection_data,
    integer_drift_true,
    log10_spectrum_amp_prior,
    meas_var,
    one_parameter_model,
    reference_frequency_yr,
    rw_kf_loglike,
    time_yr,
    unit_Q_caputo,
):
    model_factories = {
        "RW KF": lambda y_values: one_parameter_model(
            lambda log10_amp: rw_kf_loglike(
                log10_amp, y_values, meas_var, time_yr, reference_frequency_yr
            ),
            log10_spectrum_amp_prior[0],
            log10_spectrum_amp_prior[1],
            "log10_spectrum_amp",
        ),
        "Spectral GP": lambda y_values: one_parameter_model(
            lambda log10_amp: gp_loglike(
                log10_amp, y_values, meas_var, gp_unit_cov
            ),
            log10_spectrum_amp_prior[0],
            log10_spectrum_amp_prior[1],
            "log10_spectrum_amp",
        ),
        "Hybrid Caputo KF": lambda y_values: one_parameter_model(
            lambda log10_amp: caputo_kf_loglike(
                log10_amp,
                y_values,
                meas_var,
                F_caputo,
                unit_Q_caputo,
                reference_frequency_yr,
                caputo_order,
                caputo_drift_true,
                integer_drift_true,
            ),
            log10_spectrum_amp_prior[0],
            log10_spectrum_amp_prior[1],
            "log10_spectrum_amp",
        ),
    }
    model_order = tuple(model_factories)
    injection_order = tuple(injection_data)
    return injection_order, model_factories, model_order


@app.cell
def _(
    injection_data,
    injection_order,
    mo,
    model_factories,
    model_order,
    num_samples,
    num_warmup,
    run_numpyro_model_nuts,
    run_nuts_button,
    seed_value,
):
    nuts_results = {}
    if run_nuts_button.value:
        for _injection_idx, _injection_name in enumerate(injection_order):
            _y_values = injection_data[_injection_name]["y"]
            for _model_idx, _model_name in enumerate(model_order):
                _model_fn = model_factories[_model_name](_y_values)
                _idata = run_numpyro_model_nuts(
                    _model_fn,
                    num_warmup=num_warmup,
                    num_samples=num_samples,
                    num_chains=1,
                    chain_method="sequential",
                    seed=seed_value + 100 * _injection_idx + _model_idx,
                    progress_bar=True,
                    acceptance_prob=0.9,
                )
                nuts_results[(_injection_name, _model_name)] = _idata
        nuts_status = mo.md("NUTS finished for all six injection/model pairs.")
    else:
        nuts_status = mo.md(
            "Click **Run 6 NUTS fits** to sample the two injections under the "
            "random-walk, GP, and hybrid Caputo models."
        )
    nuts_status
    return (nuts_results,)


@app.cell
def _(
    format_nuts_diagnostics_summary,
    injection_order,
    mo,
    model_order,
    np,
    nuts_results,
    spectrum_amp_true,
):
    rows = []
    posterior_summary = {}
    for _injection_name in injection_order:
        for _model_name in model_order:
            _idata = nuts_results.get((_injection_name, _model_name))
            if _idata is None:
                estimate = "not run"
                interval = "not run"
                diagnostics = "not run"
            else:
                site_name = "log10_spectrum_amp"
                _samples = np.asarray(_idata.posterior[site_name].values).reshape(-1)
                amp_samples = 10.0**_samples
                estimate = f"{np.median(amp_samples):.3e}"
                interval = (
                    f"[{np.percentile(amp_samples, 5.0):.3e}, "
                    f"{np.percentile(amp_samples, 95.0):.3e}]"
                )
                diagnostics = format_nuts_diagnostics_summary(_idata, prefix="diag")
                posterior_summary[(_injection_name, _model_name)] = {
                    "site_name": site_name,
                    "samples": _samples,
                    "amp_samples": amp_samples,
                    "diagnostics": diagnostics,
                }

            truth = f"{spectrum_amp_true:.3e}"
            parameter = "spectrum amplitude"
            rows.append(
                "| "
                + " | ".join(
                    [_injection_name, _model_name, parameter, truth, estimate, interval]
                )
                + " |"
            )

    table = "\n".join(
        [
            "| injection | fitted model | sampled parameter | truth | posterior median | 90% interval |",
            "|---|---|---:|---:|---:|---:|",
            *rows,
        ]
    )
    mo.md(f"## NUTS parameter estimates\n\n{table}")
    return (posterior_summary,)


@app.cell
def _(
    caputo_drift_true,
    caputo_order,
    hybrid_eta_std_true,
    integer_drift_true,
    measurement_std,
    mo,
    reference_frequency_yr,
    spectrum_amp_true,
):
    mo.md(f"""
    ### Injection constants

    Known PSD slope: `beta = 8/3`, so the hybrid model uses
    `alpha = {caputo_order:.3f}`.

    Shared spectral amplitude truth at `{reference_frequency_yr:.1f}/yr`:
    `{spectrum_amp_true:.3e}` pc cm^-3.

    Hybrid transfer-function mapping gives eta truth:
    `{hybrid_eta_std_true:.3e}` pc cm^-3 yr^-alpha.

    Fixed measurement-noise model: DM std `{measurement_std:.3e}` pc cm^-3,
    equivalent to `EFAC = 1` and `EQUAD = 0`.

    Fixed hybrid drifts: Caputo `a = {caputo_drift_true:.2f}`, integer
    `b = {integer_drift_true:.2f}` per year.
    """)
    return


@app.cell
def _(injection_data, injection_order, meas_var, np, plt, time_yr):
    series_fig, series_axes = plt.subplots(2, 1, figsize=(10, 6.8), sharex=True)

    for _ax, _injection_name in zip(series_axes, injection_order):
        _y_values = injection_data[_injection_name]["y"]
        _dm_true = injection_data[_injection_name]["dm_true"]
        _ax.errorbar(
            time_yr,
            _y_values,
            yerr=np.sqrt(meas_var),
            fmt="o",
            markersize=3.5,
            alpha=0.55,
            label="measured DM",
        )
        _ax.plot(
            time_yr,
            _dm_true,
            color="black",
            linewidth=1.5,
            label="injected DM",
        )
        _ax.set_title(_injection_name)
        _ax.set_ylabel("DM [pc cm^-3]")
        _ax.grid(True, alpha=0.25)
        _ax.legend(loc="best")

    series_axes[-1].set_xlabel("time [yr]")
    series_fig.tight_layout()
    series_fig
    return


@app.cell
def _(
    injection_order,
    model_order,
    np,
    plt,
    posterior_summary,
    spectrum_amp_true,
):
    posterior_fig_out = None
    if posterior_summary:
        posterior_fig, posterior_axes = plt.subplots(
            len(injection_order), 1, figsize=(10, 5.8), sharex=False
        )
        _styles = {
            "RW KF": ("tab:green",),
            "Spectral GP": ("tab:blue",),
            "Hybrid Caputo KF": ("tab:orange",),
        }
        posterior_axes = np.atleast_1d(posterior_axes)
        for _ax, _injection_name in zip(posterior_axes, injection_order):
            for _model_name in model_order:
                _key = (_injection_name, _model_name)
                if _key not in posterior_summary:
                    continue
                _amp_samples = posterior_summary[_key]["amp_samples"]
                _ax.hist(
                    _amp_samples,
                    bins=28,
                    alpha=0.45,
                    density=True,
                    color=_styles[_model_name][0],
                    label=_model_name,
                )
            _ax.axvline(
                spectrum_amp_true,
                color="black",
                linestyle=":",
                label="spectral truth",
            )
            _ax.set_xscale("log")
            _ax.set_title(_injection_name)
            _ax.set_xlabel("sampled scale")
            _ax.set_ylabel("density")
            _ax.grid(True, alpha=0.25)
            _ax.legend(loc="best")
        posterior_fig.tight_layout()
        posterior_fig_out = posterior_fig
    posterior_fig_out
    return


@app.cell
def _(
    F_caputo,
    caputo_drift_true,
    caputo_kf_estimate,
    caputo_order,
    gp_posterior_mean,
    gp_unit_cov,
    injection_data,
    injection_order,
    integer_drift_true,
    meas_var,
    mo,
    np,
    plt,
    posterior_summary,
    reference_frequency_yr,
    rw_kf_estimate,
    time_yr,
    unit_Q_caputo,
):
    residual_fig_out = None
    if not posterior_summary:
        residual_fig_out = mo.md(
            "Run NUTS to show residuals: measured DM minus each model's "
            "time-domain posterior estimate."
        )
    else:
        residual_fig, residual_axes = plt.subplots(
            len(injection_order), 1, figsize=(10, 6.4), sharex=True
        )
        residual_axes = np.atleast_1d(residual_axes)
        _styles = {
            "RW KF": ("tab:green", "-."),
            "Spectral GP": ("tab:blue", "-"),
            "Hybrid Caputo KF": ("tab:orange", "--"),
        }
        for _ax, _injection_name in zip(residual_axes, injection_order):
            _y_values = injection_data[_injection_name]["y"]
            _ax.axhline(0.0, color="black", linewidth=0.9, alpha=0.55)
            _ax.fill_between(
                time_yr,
                -np.sqrt(meas_var),
                np.sqrt(meas_var),
                color="0.75",
                alpha=0.2,
                linewidth=0,
                label="measurement 1-sigma",
            )
            for _model_name, (_color, _style) in _styles.items():
                _entry = posterior_summary.get((_injection_name, _model_name))
                if _entry is None:
                    continue
                _log10_amp = float(np.median(_entry["samples"]))
                if _model_name == "RW KF":
                    _estimate = rw_kf_estimate(
                        _log10_amp,
                        _y_values,
                        meas_var,
                        time_yr,
                        reference_frequency_yr,
                    )
                elif _model_name == "Spectral GP":
                    _estimate = gp_posterior_mean(
                        _log10_amp, _y_values, meas_var, gp_unit_cov
                    )
                else:
                    _estimate = caputo_kf_estimate(
                        _log10_amp,
                        _y_values,
                        meas_var,
                        F_caputo,
                        unit_Q_caputo,
                        reference_frequency_yr,
                        caputo_order,
                        caputo_drift_true,
                        integer_drift_true,
                    )
                _residual = np.asarray(_y_values) - np.asarray(_estimate)
                # _residual = _residual[1:-1]
                # _residual = _residual - np.mean(_residual)
                _rms = float(np.sqrt(np.mean(_residual**2)))
                _ax.plot(
                    time_yr,
                    _residual,
                    color=_color,
                    linestyle=_style,
                    linewidth=1.3,
                    label=f"{_model_name} rms={_rms:.2e}",
                )
            _ax.set_title(_injection_name)
            _ax.set_ylabel("measurement - estimate")
            _ax.grid(True, alpha=0.25)
            _ax.legend(loc="best")
        residual_axes[-1].set_xlabel("time [yr]")
        residual_fig.tight_layout()
        residual_fig_out = residual_fig
    residual_fig_out
    return


@app.cell
def _(
    beta_psd,
    caputo_drift_true,
    caputo_order,
    hybrid_transfer_power,
    injection_data,
    injection_order,
    integer_drift_true,
    np,
    plt,
    posterior_summary,
    random_walk_transfer_power,
    reference_frequency_yr,
    spectrum_amp_true,
    time_yr,
):
    def _interpolated_periodogram(_times, _values):
        _times = np.asarray(_times, dtype=np.float64)
        _values = np.asarray(_values, dtype=np.float64)
        _dt = float(np.median(np.diff(_times)))
        _grid = np.arange(_times[0], _times[-1] + 0.5 * _dt, _dt)
        _centered = np.interp(_grid, _times, _values) - np.mean(_values)
        _freq = np.fft.rfftfreq(_grid.size, d=_dt)
        _power = (_dt / _grid.size) * np.abs(np.fft.rfft(_centered)) ** 2
        if _power.size > 2:
            _power[1:-1] *= 2.0
        _mask = _freq > 0.0
        return _freq[_mask], _power[_mask]

    def _normalize_at_reference(_freq, _power):
        _freq = np.asarray(_freq, dtype=np.float64)
        _power = np.asarray(_power, dtype=np.float64)
        _positive = np.maximum(_power, np.finfo(np.float64).tiny)
        _norm = np.exp(
            np.interp(
                np.log(reference_frequency_yr),
                np.log(_freq),
                np.log(_positive),
            )
        )
        return _positive / _norm

    def _posterior_amp(_injection_name, _model_name):
        _entry = posterior_summary.get((_injection_name, _model_name))
        if _entry is None:
            return None
        return float(np.median(_entry["amp_samples"]))

    psd_fig, psd_axes = plt.subplots(2, 1, figsize=(10, 7.2), sharex=True)
    _line_styles = {
        "RW KF": ("tab:green", "-."),
        "Spectral GP": ("tab:blue", "-"),
        "Hybrid Caputo KF": ("tab:orange", "--"),
    }

    _freq_model = np.logspace(
        np.log10(1.0 / (time_yr[-1] - time_yr[0])),
        np.log10(0.5 / np.median(np.diff(time_yr))),
        256,
    )
    _rw_shape = np.asarray(
        random_walk_transfer_power(_freq_model)
        / random_walk_transfer_power(reference_frequency_yr),
        dtype=np.float64,
    )
    _gp_shape = (_freq_model / reference_frequency_yr) ** (-beta_psd)
    _hybrid_shape = np.asarray(
        hybrid_transfer_power(
            _freq_model, caputo_order, caputo_drift_true, integer_drift_true
        )
        / hybrid_transfer_power(
            reference_frequency_yr,
            caputo_order,
            caputo_drift_true,
            integer_drift_true,
        ),
        dtype=np.float64,
    )
    _shape_by_model = {
        "RW KF": _rw_shape,
        "Spectral GP": _gp_shape,
        "Hybrid Caputo KF": _hybrid_shape,
    }

    for _ax, _injection_name in zip(psd_axes, injection_order):
        _freq_inj, _power_inj = _interpolated_periodogram(
            time_yr, injection_data[_injection_name]["dm_true"]
        )
        _ax.loglog(
            _freq_inj,
            _normalize_at_reference(_freq_inj, _power_inj),
            color="black",
            linewidth=1.4,
            alpha=0.85,
            label="injected DM periodogram",
        )

        for _model_name, (_color, _style) in _line_styles.items():
            _amp = _posterior_amp(_injection_name, _model_name)
            if _amp is None:
                continue
            _ax.loglog(
                _freq_model,
                _shape_by_model[_model_name],
                color=_color,
                linestyle=_style,
                linewidth=1.5,
                label=f"{_model_name} recovered A={_amp:.2e}",
            )

        if not posterior_summary:
            _ax.loglog(
                _freq_model,
                _gp_shape,
                color="tab:blue",
                linewidth=1.2,
                alpha=0.5,
                label="GP shape at truth slope",
            )
            _ax.loglog(
                _freq_model,
                _hybrid_shape,
                color="tab:orange",
                linewidth=1.2,
                linestyle="--",
                alpha=0.5,
                label="hybrid shape at truth slope",
            )

        _ax.axvline(
            reference_frequency_yr,
            color="0.45",
            linestyle=":",
            linewidth=1.0,
            label="reference frequency",
        )
        _ax.set_title(_injection_name)
        _ax.set_ylabel("relative PSD")
        _ax.grid(True, which="both", alpha=0.25)
        _ax.legend(loc="best")

    psd_axes[-1].set_xlabel("frequency [1/yr]")
    psd_fig.suptitle(
        f"PSD shapes normalized at {reference_frequency_yr:.1f}/yr; "
        f"injected A={spectrum_amp_true:.2e}"
    )
    psd_fig.tight_layout()
    psd_fig
    return


@app.cell
def _(mo):
    _notes_md = r"""
    ## Notes

    The first-order random-walk KF is intentionally misspecified for a
    \(f^{-8/3}\) DM spectrum. It now samples the same reference spectral
    amplitude as the GP and hybrid models, mapping that amplitude to the
    diffusion scale through \(S_{\rm RW}(f)=\sigma_{\rm RW}^2/(2\pi f)^2\).
    This gives the RW model a fair amplitude anchor at `1/yr`, while preserving
    its wrong spectral slope.

    The GP and hybrid Caputo models are both tied to the known spectral slope.
    Their comparison is therefore mostly an amplitude-and-memory comparison:
    the GP places the covariance directly in spectral space, while the hybrid
    model maps the same reference spectral amplitude into the innovation scale
    of a finite-dimensional augmented Kalman filter.
    """
    mo.md(_notes_md)
    return


if __name__ == "__main__":
    app.run()
