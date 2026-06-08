import marimo

__generated_with = "0.20.2"
app = marimo.App(width="medium")


@app.cell
def _():
    import marimo as mo
    import jax
    import jax.numpy as jnp
    import numpy as np
    import matplotlib.pyplot as plt

    from timkf.kalman import KalmanFilterStandard, PreparedKFInputs
    from timkf.models.utils.caputo import caputo_l1_matrix

    return (
        KalmanFilterStandard,
        PreparedKFInputs,
        caputo_l1_matrix,
        jax,
        jnp,
        mo,
        np,
        plt,
    )


@app.cell
def _(mo):
    mo.md(r"""
    # Filtering a Caputo fractional state-space model

    This notebook builds a small, self-contained example of filtering for a
    state-space model whose hidden state obeys a Caputo fractional derivative.

    The key idea is simple:

    1. The Caputo derivative makes the dynamics depend on the whole past.
    2. A Kalman filter wants a Markov state.
    3. We recover a Markov model by augmenting the state with the needed
       history after time discretization.

    I use a **linear Gaussian augmented-state Kalman filter** because it is the
    cleanest pedagogic choice. It keeps the filtering algebra familiar, while
    making the fractional-memory part visible in the transition matrix.
    """)
    return


@app.cell
def _(mo):
    alpha_control = mo.ui.slider(
        start=0.35,
        stop=0.95,
        step=0.05,
        value=0.70,
        label="fractional order alpha",
    )
    drift_control = mo.ui.slider(
        start=-1.50,
        stop=0.0,
        step=0.10,
        value=-0.80,
        label="linear drift a",
    )
    process_noise_control = mo.ui.slider(
        start=0.005,
        stop=0.080,
        step=0.005,
        value=0.030,
        label="process noise std",
    )
    measurement_noise_control = mo.ui.slider(
        start=0.030,
        stop=0.250,
        step=0.010,
        value=0.120,
        label="measurement noise std",
    )
    n_steps_control = mo.ui.slider(
        start=60,
        stop=180,
        step=20,
        value=120,
        label="number of time steps",
    )
    seed_control = mo.ui.slider(
        start=1,
        stop=30,
        step=1,
        value=7,
        label="random seed",
    )

    mo.vstack(
        [
            mo.md("### Demo controls"),
            alpha_control,
            drift_control,
            process_noise_control,
            measurement_noise_control,
            n_steps_control,
            seed_control,
        ]
    )
    return (
        alpha_control,
        drift_control,
        measurement_noise_control,
        n_steps_control,
        process_noise_control,
        seed_control,
    )


@app.cell
def _(mo):
    mo.md(r"""
    ## 1. Continuous-time model

    Consider a one-dimensional hidden state

    \[
    {}^{C}D_t^\alpha x(t) = a x(t) + \sigma_w \xi(t),
    \qquad
    y_n = x(t_n) + v_n,
    \]

    where \(0 < \alpha < 1\), \(a < 0\), \(v_n \sim N(0, R)\), and
    \(\xi(t)\) is represented in the discrete model as process noise.

    The Caputo derivative is

    \[
    {}^{C}D_t^\alpha x(t)
    =
    \frac{1}{\Gamma(1-\alpha)}
    \int_0^t (t-\tau)^{-\alpha} x'(\tau)\,d\tau .
    \]

    This integral is the whole source of the filtering complication. The
    derivative at time \(t\) depends on past increments \(x'(\tau)\), so the
    scalar state \(x(t)\) is not Markov by itself.
    """)
    return


@app.cell
def _(mo):
    mo.md(r"""
    ## 2. L1 discretization of the Caputo derivative

    On a uniform grid \(t_n=n\Delta t\), the standard L1 approximation is

    \[
    {}^{C}D_t^\alpha x(t_n)
    \approx
    c_\alpha
    \sum_{j=0}^{n-1}
    b_j
    \left(x_{n-j}-x_{n-j-1}\right),
    \]

    with

    \[
    b_j = (j+1)^{1-\alpha}-j^{1-\alpha},
    \qquad
    c_\alpha = \frac{1}{\Gamma(2-\alpha)\Delta t^\alpha}.
    \]

    Substituting into \({}^{C}D_t^\alpha x(t_n)=a x_n+w_n\) and solving
    implicitly for \(x_n\) gives

    \[
    x_n =
    \sum_{j=1}^{n-1}
    \frac{-c_\alpha(b_j-b_{j-1})}{c_\alpha-a}x_{n-j}
    +
    \frac{c_\alpha b_{n-1}}{c_\alpha-a}x_0
    +
    \eta_n .
    \]

    This equation is already a state transition, but it uses all older states.
    For a finite horizon, no memory truncation is needed: we put the history
    directly into the state vector.
    """)
    return


@app.cell
def _(
    alpha_control,
    caputo_l1_matrix,
    drift_control,
    jnp,
    measurement_noise_control,
    n_steps_control,
    process_noise_control,
    seed_control,
):
    alpha = float(alpha_control.value)
    drift = float(drift_control.value)
    process_std = float(process_noise_control.value)
    measurement_std = float(measurement_noise_control.value)
    n_steps = int(n_steps_control.value)
    seed = int(seed_control.value)

    dt = 0.05
    time = dt * jnp.arange(n_steps + 1, dtype=jnp.float64)
    caputo_operator = caputo_l1_matrix(time, alpha)
    denominator = jnp.diag(caputo_operator) - drift

    if jnp.any(denominator[1:] <= 0.0):
        raise ValueError(
            "The implicit L1 transition is singular when W[n,n] - drift <= 0."
        )
    state_dim = n_steps + 1
    step_index = jnp.arange(1, n_steps + 1)[:, None]
    state_slot = jnp.arange(state_dim)[None, :]
    history_index = step_index - 1 - state_slot
    has_history = history_index >= 0
    safe_history_index = jnp.where(has_history, history_index, 0)
    transition_first_rows = jnp.where(
        has_history,
        -caputo_operator[step_index, safe_history_index] / denominator[step_index],
        0.0,
    )

    transition_mats = jnp.zeros((n_steps, state_dim, state_dim), dtype=jnp.float64)
    transition_mats = transition_mats.at[:, 0, :].set(transition_first_rows)
    shift_rows = jnp.arange(1, state_dim)
    shift_cols = jnp.arange(state_dim - 1)
    shift_active = shift_rows[None, :] <= step_index
    transition_mats = transition_mats.at[:, shift_rows, shift_cols].set(
        shift_active.astype(jnp.float64)
    )
    return (
        caputo_operator,
        denominator,
        measurement_std,
        n_steps,
        process_std,
        seed,
        state_dim,
        time,
        transition_mats,
    )


@app.cell
def _(mo):
    mo.md(r"""
    ## 3. Markovian augmentation

    Define the augmented state at step \(n\) as

    \[
    z_n = [x_n, x_{n-1}, x_{n-2}, \ldots, x_0, 0, \ldots]^T .
    \]

    Then

    \[
    z_n = F_n z_{n-1} + G\eta_n,
    \qquad
    y_n = H z_n + v_n,
    \]

    where \(H=[1,0,\ldots,0]\), \(G=[1,0,\ldots,0]^T\), and the first row of
    \(F_n\) contains the L1 memory coefficients. The lower rows simply shift
    the history down by one slot.

    This is an ordinary linear Gaussian state-space model, except the
    transition matrix \(F_n\) changes with time as more history becomes
    available.
    """)
    return


@app.cell
def _(
    jax,
    jnp,
    measurement_std,
    n_steps,
    np,
    process_std,
    seed,
    state_dim,
    transition_mats,
):
    rng = np.random.default_rng(seed)
    initial_state = jnp.zeros(state_dim, dtype=jnp.float64)
    initial_state = initial_state.at[0].set(1.0)

    # The process noise is the already-scaled innovation eta_n in the discrete
    # transition, not the raw continuous-time forcing.
    process_innovations = jnp.asarray(
        rng.normal(0.0, process_std, size=n_steps), dtype=jnp.float64
    )

    def simulation_step(previous_state, inputs):
        transition, process_innovation = inputs
        next_state = transition @ previous_state
        next_state = next_state.at[0].add(process_innovation)
        return next_state, next_state[0]

    _, x_tail = jax.lax.scan(
        simulation_step, initial_state, (transition_mats, process_innovations)
    )
    x_true = jnp.concatenate([initial_state[:1], x_tail])

    measurement_innovations = jnp.asarray(
        rng.normal(0.0, measurement_std, size=n_steps + 1), dtype=jnp.float64
    )
    observations = x_true + measurement_innovations
    return observations, x_true


@app.cell
def _(
    KalmanFilterStandard,
    PreparedKFInputs,
    jnp,
    measurement_std,
    n_steps,
    observations,
    process_std,
    state_dim,
    transition_mats,
):
    eye = jnp.eye(state_dim, dtype=jnp.float64)

    mean = jnp.zeros(state_dim, dtype=jnp.float64)
    covariance = jnp.zeros((state_dim, state_dim), dtype=jnp.float64)
    covariance = covariance.at[0, 0].set(0.70**2)

    measurement_variance = measurement_std**2
    process_variance = process_std**2

    # Update the initial condition from y_0.
    innovation = observations[0] - mean[0]
    innovation_variance = covariance[0, 0] + measurement_variance
    kalman_gain = covariance[:, 0] / innovation_variance
    mean = mean + kalman_gain * innovation
    gain_observation = jnp.outer(kalman_gain, eye[0])
    covariance = (
        (eye - gain_observation)
        @ covariance
        @ (eye - gain_observation).T
        + jnp.outer(kalman_gain, kalman_gain) * measurement_variance
    )
    covariance = 0.5 * (covariance + covariance.T)

    y = observations[:, None]
    H = jnp.zeros((n_steps + 1, 1, state_dim), dtype=jnp.float64)
    H = H.at[:, 0, 0].set(1.0)
    R = jnp.full((n_steps + 1, 1, 1), measurement_variance, dtype=jnp.float64)
    B = jnp.zeros((n_steps, state_dim), dtype=jnp.float64)
    Q = jnp.zeros((n_steps, state_dim, state_dim), dtype=jnp.float64)
    Q = Q.at[:, 0, 0].set(process_variance)
    mask = jnp.ones((n_steps + 1, 1), dtype=jnp.float64)
    obs_dim_by_epoch = jnp.ones(n_steps + 1, dtype=jnp.int32)

    prepared = PreparedKFInputs(
        numeric_impl="jax",
        y=y,
        H=H,
        R=R,
        F=transition_mats,
        B=B,
        Q=Q,
        x0=mean,
        P0=covariance,
        mask=mask,
        obs_dim_by_epoch=obs_dim_by_epoch,
    )
    states = KalmanFilterStandard(prepared).get_states()

    filtered_mean = jnp.concatenate([mean[:1], states.x_filt[:, 0]])
    filtered_std = jnp.concatenate(
        [
            jnp.sqrt(jnp.maximum(covariance[0, 0], 0.0))[None],
            jnp.sqrt(jnp.maximum(states.P_filt[:, 0, 0], 0.0)),
        ]
    )
    predicted_mean = jnp.concatenate(
        [jnp.zeros(1, dtype=jnp.float64), states.x_pred[:, 0]]
    )
    predicted_std = jnp.concatenate(
        [
            jnp.asarray([0.70], dtype=jnp.float64),
            jnp.sqrt(jnp.maximum(states.P_pred[:, 0, 0], 0.0)),
        ]
    )
    return filtered_mean, filtered_std, predicted_mean, predicted_std


@app.cell
def _(mo):
    mo.md(r"""
    ## 4. Kalman filtering equations

    Once the augmented model is written as

    \[
    z_n = F_n z_{n-1} + G\eta_n,
    \qquad
    y_n = H z_n + v_n,
    \]

    the filter is the standard Kalman filter:

    \[
    \begin{aligned}
    m^-_n &= F_n m_{n-1}, \\
    P^-_n &= F_n P_{n-1}F_n^T + GQG^T, \\
    K_n &= P^-_nH^T(HP^-_nH^T + R)^{-1}, \\
    m_n &= m^-_n + K_n(y_n-Hm^-_n), \\
    P_n &= (I-K_nH)P^-_n(I-K_nH)^T + K_nRK_n^T .
    \end{aligned}
    \]

    The only fractional part is the construction of \(F_n\). After that, the
    filter is ordinary.
    """)
    return


@app.cell
def _(
    filtered_mean,
    filtered_std,
    observations,
    plt,
    predicted_mean,
    predicted_std,
    time,
    x_true,
):
    filter_fig, filter_ax = plt.subplots(figsize=(10, 4.8))
    filter_ax.plot(time, x_true, color="tab:red", linewidth=2.2, label="hidden state")
    filter_ax.scatter(
        time,
        observations,
        color="#8f3f2f",
        alpha=0.45,
        s=14,
        label="noisy observations",
    )
    filter_ax.plot(
        time,
        predicted_mean,
        color="#a16700",
        linewidth=1.4,
        linestyle="--",
        label="one-step prediction",
    )
    filter_ax.fill_between(
        time,
        predicted_mean - 1.96 * predicted_std,
        predicted_mean + 1.96 * predicted_std,
        color="#d8a03d",
        alpha=0.12,
        linewidth=0,
    )
    filter_ax.plot(
        time,
        filtered_mean,
        color="#214c9a",
        linewidth=2.2,
        label="filtered estimate",
    )
    filter_ax.fill_between(
        time,
        filtered_mean - 1.96 * filtered_std,
        filtered_mean + 1.96 * filtered_std,
        color="#4b72c2",
        alpha=0.18,
        linewidth=0,
        label="filtered 95% band",
    )
    filter_ax.set_xlabel("time")
    filter_ax.set_ylabel("state")
    filter_ax.set_title("Augmented-state Kalman filter for a Caputo fractional model")
    filter_ax.grid(True, alpha=0.25)
    filter_ax.legend(loc="best")
    filter_fig.tight_layout()
    filter_fig
    return


@app.cell
def _(filtered_mean, mo, np, observations, x_true):
    observation_rmse = float(
        np.sqrt(np.mean(np.asarray(observations - x_true) ** 2))
    )
    filter_rmse = float(np.sqrt(np.mean(np.asarray(filtered_mean - x_true) ** 2)))
    improvement = 100.0 * (1.0 - filter_rmse / observation_rmse)

    mo.md(
        f"""
        ### Error summary

        Observation RMSE: `{observation_rmse:.4f}`

        Filtered-state RMSE: `{filter_rmse:.4f}`

        Relative RMSE reduction: `{improvement:.1f}%`
        """
    )
    return


@app.cell
def _(caputo_operator, denominator, mo, n_steps, np, plt):
    displayed_lags = min(20, n_steps - 1)
    lag_index = np.arange(1, displayed_lags + 1)
    lag_coefficients = np.asarray(
        -caputo_operator[n_steps, n_steps - displayed_lags : n_steps][::-1]
        / denominator[n_steps]
    )
    final_initial_state_coefficient = float(
        -caputo_operator[n_steps, 0] / denominator[n_steps]
    )

    memory_fig, memory_ax = plt.subplots(figsize=(10, 3.8))
    memory_ax.stem(lag_index, lag_coefficients, basefmt=" ")
    memory_ax.set_xlabel("lag j in x[n-j]")
    memory_ax.set_ylabel("transition coefficient")
    memory_ax.set_title("First-row memory coefficients in the augmented transition")
    memory_ax.grid(True, alpha=0.25)
    memory_fig.tight_layout()

    mo.vstack(
        [
            memory_fig,
            mo.md(
                f"""
                At the final horizon, the coefficient multiplying the initial
                state `x_0` is `{final_initial_state_coefficient:.4f}`.
                A smaller `alpha` usually leaves more visible long-memory weight
                in older lags; as `alpha` approaches one, the model becomes closer
                to an ordinary first-order state equation.
                """
            ),
        ]
    )
    return


@app.cell
def _(mo):
    mo.md(r"""
    ## 5. Hybrid Caputo-plus-integer red-noise example

    A useful continuous-time reference model is

    \[
    (D_t^\alpha-a)z(t)=\sigma \xi(t),\qquad
    \left(\frac{d}{dt}-b\right)x(t)=z(t),
    \]

    where \(a<0\), \(b<0\), and \(\xi(t)\) is white forcing. Its formal
    transfer-function spectrum is

    \[
    S_x(\omega)
    =
    \frac{\sigma^2}
    {(\omega^2+b^2)
    \left[
    |\omega|^{2\alpha}
    -2a\cos(\pi\alpha/2)|\omega|^\alpha
    +a^2
    \right]} .
    \]

    The drifts mainly set turnover scales: roughly \(|b|\) for the ordinary
    stage and \(|a|^{1/\alpha}\) for the Caputo stage. Far above both turnover
    frequencies, the asymptotic spectrum becomes

    \[
    S_x(\omega)\propto \omega^{-2(\alpha+1)} .
    \]

    So a target high-frequency red-noise spectrum
    \(S_x(\omega)\propto \omega^{-\beta}\) suggests

    \[
    \alpha = \frac{\beta}{2} - 1 .
    \]

    The filter model below uses the same L1 Caputo matrix helper and the same
    `KalmanFilterStandard` interface. For comparison, the injected latent red
    process is drawn from a separate spectral Gaussian process with the target
    power law, so the truth is not generated by the hybrid filter model itself.
    """)
    return


@app.cell
def _(mo):
    red_beta_control = mo.ui.slider(
        start=25.0 / 12.0,
        stop=47.0 / 12.0,
        step=1.0 / 12.0,
        value=8.0 / 3.0,
        label="target red spectrum beta",
    )
    red_caputo_drift_control = mo.ui.slider(
        start=-2.0,
        stop=-0.001,
        step=0.01,
        value=-0.05,
        label="hybrid Caputo drift a",
    )
    red_integer_drift_control = mo.ui.slider(
        start=-2.0,
        stop=-0.001,
        step=0.01,
        value=-0.05,
        label="hybrid integer drift b",
    )
    red_process_noise_control = mo.ui.slider(
        start=0.010,
        stop=0.250,
        step=0.005,
        value=0.050,
        label="GP/process scale std",
    )
    red_measurement_noise_control = mo.ui.slider(
        start=0.010,
        stop=0.250,
        step=0.010,
        value=0.10,
        label="hybrid measurement noise std",
    )
    red_ordinary_drift_control = mo.ui.slider(
        start=-2.0,
        stop=-0.001,
        step=0.01,
        value=-0.05,
        label="ordinary KF drift",
    )
    red_n_steps_control = mo.ui.slider(
        start=128,
        stop=512,
        step=16,
        value=256,
        label="hybrid number of time steps",
    )
    red_seed_control = mo.ui.slider(
        start=1,
        stop=40,
        step=1,
        value=11,
        label="hybrid random seed",
    )

    mo.vstack(
        [
            mo.md("### Hybrid red-noise controls"),
            red_beta_control,
            red_caputo_drift_control,
            red_integer_drift_control,
            red_process_noise_control,
            red_measurement_noise_control,
            red_ordinary_drift_control,
            red_n_steps_control,
            red_seed_control,
        ]
    )
    return (
        red_beta_control,
        red_caputo_drift_control,
        red_integer_drift_control,
        red_measurement_noise_control,
        red_n_steps_control,
        red_ordinary_drift_control,
        red_process_noise_control,
        red_seed_control,
    )


@app.cell
def _(
    caputo_l1_matrix,
    jnp,
    red_beta_control,
    red_caputo_drift_control,
    red_integer_drift_control,
    red_measurement_noise_control,
    red_n_steps_control,
    red_ordinary_drift_control,
    red_process_noise_control,
    red_seed_control,
):
    red_beta = float(red_beta_control.value)
    red_caputo_order = 0.5 * red_beta - 1.0
    red_caputo_drift = float(red_caputo_drift_control.value)
    red_integer_drift = float(red_integer_drift_control.value)
    red_process_std = float(red_process_noise_control.value)
    red_measurement_std = float(red_measurement_noise_control.value)
    red_ordinary_drift = float(red_ordinary_drift_control.value)
    red_n_steps = int(red_n_steps_control.value)
    red_seed = int(red_seed_control.value)

    if not 0.0 < red_caputo_order < 1.0:
        raise ValueError("The hybrid Caputo-plus-integer stack requires 2 < beta < 4.")

    red_time = jnp.arange(red_n_steps + 1, dtype=jnp.float64)
    red_caputo_operator = caputo_l1_matrix(red_time, red_caputo_order)
    red_caputo_denominator = jnp.diag(red_caputo_operator) - red_caputo_drift
    red_integer_denominator = 1.0 - red_integer_drift
    red_ordinary_denominator = 1.0 - red_ordinary_drift

    if jnp.any(red_caputo_denominator[1:] <= 0.0):
        raise ValueError("The hybrid L1 transition is singular when W[n,n] - a <= 0.")
    if red_integer_denominator <= 0.0:
        raise ValueError("The integer transition is singular when 1 - b <= 0.")
    if red_ordinary_denominator <= 0.0:
        raise ValueError("The ordinary KF transition is singular when 1 - drift <= 0.")

    red_integer_gain = 1.0 / red_integer_denominator
    red_ordinary_phi = 1.0 / red_ordinary_denominator
    red_stage_dim = red_n_steps + 1
    red_state_dim = 2 * red_stage_dim

    red_step_index = jnp.arange(1, red_n_steps + 1)[:, None]
    red_state_slot = jnp.arange(red_stage_dim)[None, :]
    red_history_index = red_step_index - 1 - red_state_slot
    red_has_history = red_history_index >= 0
    red_safe_history_index = jnp.where(red_has_history, red_history_index, 0)
    red_caputo_rows = jnp.where(
        red_has_history,
        -red_caputo_operator[red_step_index, red_safe_history_index]
        / red_caputo_denominator[red_step_index],
        0.0,
    )

    red_transition_mats = jnp.zeros(
        (red_n_steps, red_state_dim, red_state_dim), dtype=jnp.float64
    )
    red_transition_mats = red_transition_mats.at[:, 0, 0].set(red_integer_gain)
    red_transition_mats = red_transition_mats.at[:, 0, red_stage_dim:].set(
        red_integer_gain * red_caputo_rows
    )
    red_transition_mats = red_transition_mats.at[:, red_stage_dim, red_stage_dim:].set(
        red_caputo_rows
    )

    red_shift_rows = jnp.arange(1, red_stage_dim)
    red_shift_cols = jnp.arange(red_stage_dim - 1)
    red_shift_active = red_shift_rows[None, :] <= red_step_index
    red_transition_mats = red_transition_mats.at[
        :, red_shift_rows, red_shift_cols
    ].set(red_shift_active.astype(jnp.float64))
    red_transition_mats = red_transition_mats.at[
        :, red_stage_dim + red_shift_rows, red_stage_dim + red_shift_cols
    ].set(red_shift_active.astype(jnp.float64))

    red_process_variance = red_process_std**2
    red_measurement_variance = red_measurement_std**2
    red_ordinary_process_variance = red_process_variance * (
        1.0 - red_ordinary_phi**2
    )
    red_noise_vector = jnp.zeros((red_n_steps, red_state_dim), dtype=jnp.float64)
    red_noise_vector = red_noise_vector.at[:, 0].set(red_integer_gain)
    red_noise_vector = red_noise_vector.at[:, red_stage_dim].set(1.0)
    red_process_cov = (
        red_process_variance
        * red_noise_vector[:, :, None]
        * red_noise_vector[:, None, :]
    )
    return (
        red_beta,
        red_caputo_drift,
        red_caputo_order,
        red_integer_drift,
        red_measurement_std,
        red_measurement_variance,
        red_n_steps,
        red_ordinary_drift,
        red_ordinary_phi,
        red_ordinary_process_variance,
        red_process_cov,
        red_process_variance,
        red_seed,
        red_stage_dim,
        red_state_dim,
        red_time,
        red_transition_mats,
    )


@app.cell
def _(
    jax,
    jnp,
    red_beta,
    red_measurement_std,
    red_n_steps,
    red_process_variance,
    red_seed,
    red_time,
):
    red_key, red_measurement_key = jax.random.split(jax.random.PRNGKey(red_seed))
    red_gp_modes = max(1, red_n_steps // 2)
    red_low_frequency = 1.0 / (red_time[-1] - red_time[0])
    red_frequencies = red_low_frequency * jnp.arange(
        1, red_gp_modes + 1, dtype=jnp.float64
    )
    red_phase = (
        2.0
        * jnp.pi
        * (red_time - red_time[0])[:, None]
        * red_frequencies[None, :]
    )
    red_spectral_weights = red_frequencies ** (-red_beta)
    red_cos_basis = jnp.cos(red_phase)
    red_sin_basis = jnp.sin(red_phase)
    red_mode_scales = jnp.sqrt(
        red_process_variance * red_spectral_weights / jnp.sum(red_spectral_weights)
    )
    red_mode_coefficients = jax.random.normal(
        red_key, (2, red_gp_modes), dtype=jnp.float64
    )
    red_x_true = red_cos_basis @ (
        red_mode_scales * red_mode_coefficients[0]
    ) + red_sin_basis @ (
        red_mode_scales * red_mode_coefficients[1]
    )
    red_observations = red_x_true + red_measurement_std * jax.random.normal(
        red_measurement_key, (red_n_steps + 1,), dtype=jnp.float64
    )
    return red_observations, red_x_true


@app.cell
def _(
    KalmanFilterStandard,
    PreparedKFInputs,
    jnp,
    red_measurement_variance,
    red_n_steps,
    red_observations,
    red_process_cov,
    red_process_variance,
    red_stage_dim,
    red_state_dim,
    red_transition_mats,
):
    red_eye = jnp.eye(red_state_dim, dtype=jnp.float64)
    red_mean = jnp.zeros(red_state_dim, dtype=jnp.float64)
    red_covariance = jnp.zeros((red_state_dim, red_state_dim), dtype=jnp.float64)
    red_covariance = red_covariance.at[0, 0].set(red_process_variance)
    red_covariance = red_covariance.at[red_stage_dim, red_stage_dim].set(
        red_process_variance
    )

    red_innovation = red_observations[0] - red_mean[0]
    red_innovation_variance = red_covariance[0, 0] + red_measurement_variance
    red_gain = red_covariance[:, 0] / red_innovation_variance
    red_mean = red_mean + red_gain * red_innovation
    red_gain_observation = jnp.outer(red_gain, red_eye[0])
    red_covariance = (
        (red_eye - red_gain_observation)
        @ red_covariance
        @ (red_eye - red_gain_observation).T
        + jnp.outer(red_gain, red_gain) * red_measurement_variance
    )
    red_covariance = 0.5 * (red_covariance + red_covariance.T)

    red_y = red_observations[:, None]
    red_H = jnp.zeros((red_n_steps + 1, 1, red_state_dim), dtype=jnp.float64)
    red_H = red_H.at[:, 0, 0].set(1.0)
    red_R = jnp.full(
        (red_n_steps + 1, 1, 1), red_measurement_variance, dtype=jnp.float64
    )
    red_B = jnp.zeros((red_n_steps, red_state_dim), dtype=jnp.float64)
    red_mask = jnp.ones((red_n_steps + 1, 1), dtype=jnp.float64)
    red_obs_dim_by_epoch = jnp.ones(red_n_steps + 1, dtype=jnp.int32)

    red_prepared = PreparedKFInputs(
        numeric_impl="jax",
        y=red_y,
        H=red_H,
        R=red_R,
        F=red_transition_mats,
        B=red_B,
        Q=red_process_cov,
        x0=red_mean,
        P0=red_covariance,
        mask=red_mask,
        obs_dim_by_epoch=red_obs_dim_by_epoch,
    )
    red_states = KalmanFilterStandard(red_prepared).get_states()

    red_filtered_mean = jnp.concatenate([red_mean[:1], red_states.x_filt[:, 0]])
    red_filtered_std = jnp.concatenate(
        [
            jnp.sqrt(jnp.maximum(red_covariance[0, 0], 0.0))[None],
            jnp.sqrt(jnp.maximum(red_states.P_filt[:, 0, 0], 0.0)),
        ]
    )
    red_predicted_mean = jnp.concatenate([red_mean[:1], red_states.x_pred[:, 0]])
    return red_filtered_mean, red_filtered_std, red_predicted_mean


@app.cell
def _(
    KalmanFilterStandard,
    PreparedKFInputs,
    jnp,
    red_measurement_variance,
    red_n_steps,
    red_observations,
    red_ordinary_phi,
    red_ordinary_process_variance,
):
    ordinary_mean = jnp.asarray([0.0], dtype=jnp.float64)
    ordinary_covariance = jnp.asarray(
        [[red_ordinary_process_variance]], dtype=jnp.float64
    )

    ordinary_innovation = red_observations[0] - ordinary_mean[0]
    ordinary_innovation_variance = (
        ordinary_covariance[0, 0] + red_measurement_variance
    )
    ordinary_gain = ordinary_covariance[:, 0] / ordinary_innovation_variance
    ordinary_mean = ordinary_mean + ordinary_gain * ordinary_innovation
    ordinary_covariance = (
        (1.0 - ordinary_gain[0]) ** 2 * ordinary_covariance
        + jnp.outer(ordinary_gain, ordinary_gain) * red_measurement_variance
    )

    ordinary_prepared = PreparedKFInputs(
        numeric_impl="jax",
        y=red_observations[:, None],
        H=jnp.ones((red_n_steps + 1, 1, 1), dtype=jnp.float64),
        R=jnp.full(
            (red_n_steps + 1, 1, 1), red_measurement_variance, dtype=jnp.float64
        ),
        F=jnp.full((red_n_steps, 1, 1), red_ordinary_phi, dtype=jnp.float64),
        B=jnp.zeros((red_n_steps, 1), dtype=jnp.float64),
        Q=jnp.full(
            (red_n_steps, 1, 1), red_ordinary_process_variance, dtype=jnp.float64
        ),
        x0=ordinary_mean,
        P0=ordinary_covariance,
        mask=jnp.ones((red_n_steps + 1, 1), dtype=jnp.float64),
        obs_dim_by_epoch=jnp.ones(red_n_steps + 1, dtype=jnp.int32),
    )
    ordinary_states = KalmanFilterStandard(ordinary_prepared).get_states()

    ordinary_filtered_mean = jnp.concatenate(
        [ordinary_mean, ordinary_states.x_filt[:, 0]]
    )
    return (ordinary_filtered_mean,)


@app.cell
def _(
    mo,
    np,
    ordinary_filtered_mean,
    plt,
    red_beta,
    red_caputo_drift,
    red_caputo_order,
    red_filtered_mean,
    red_filtered_std,
    red_integer_drift,
    red_measurement_variance,
    red_observations,
    red_ordinary_drift,
    red_predicted_mean,
    red_time,
    red_x_true,
):
    red_time_np = np.asarray(red_time)
    red_x_true_np = np.asarray(red_x_true)
    red_observations_np = np.asarray(red_observations)
    ordinary_filtered_mean_np = np.asarray(ordinary_filtered_mean)
    red_filtered_mean_np = np.asarray(red_filtered_mean)
    red_filtered_std_np = np.asarray(red_filtered_std)
    red_predicted_mean_np = np.asarray(red_predicted_mean)

    red_rmse_obs = float(
        np.sqrt(np.mean((red_observations_np - red_x_true_np) ** 2))
    )
    red_rmse_filter = float(
        np.sqrt(np.mean((red_filtered_mean_np - red_x_true_np) ** 2))
    )
    red_improvement = 100.0 * (1.0 - red_rmse_filter / red_rmse_obs)
    ordinary_rmse = float(
        np.sqrt(np.mean((ordinary_filtered_mean_np - red_x_true_np) ** 2))
    )
    red_measurement_noise = red_observations_np - red_x_true_np
    ordinary_residual = red_observations_np - ordinary_filtered_mean_np
    red_filtered_residual = red_observations_np - red_filtered_mean_np
    red_predicted_residual = red_observations_np - red_predicted_mean_np
    _red_measurement_std = float(np.sqrt(red_measurement_variance))

    red_series = red_x_true_np - np.mean(red_x_true_np)
    red_freq = np.fft.rfftfreq(red_series.size, d=1.0)
    red_power = np.abs(np.fft.rfft(red_series)) ** 2 / red_series.size
    red_positive = red_freq > 0.0
    red_freq_positive = red_freq[red_positive]
    red_power_positive = red_power[red_positive]
    red_ref_index = min(4, red_freq_positive.size - 1)
    red_reference_power = red_power_positive[red_ref_index] * (
        red_freq_positive / red_freq_positive[red_ref_index]
    ) ** (-red_beta)
    red_filtered_series = red_filtered_mean_np - np.mean(red_filtered_mean_np)
    red_filtered_power = (
        np.abs(np.fft.rfft(red_filtered_series)) ** 2 / red_filtered_series.size
    )
    red_filtered_power_positive = red_filtered_power[red_positive]
    red_predicted_series = red_predicted_mean_np - np.mean(red_predicted_mean_np)
    red_predicted_power = (
        np.abs(np.fft.rfft(red_predicted_series)) ** 2 / red_predicted_series.size
    )
    red_predicted_power_positive = red_predicted_power[red_positive]
    red_white_reference_power = np.full_like(
        red_freq_positive,
        red_measurement_variance,
    )

    red_fig, (red_ax_series, red_ax_residual, red_ax_psd) = plt.subplots(
        3, 1, figsize=(10, 9.4)
    )
    red_ax_series.plot(
        red_time_np,
        red_x_true_np,
        color="tab:red",
        linewidth=1.8,
        label="GP hidden red process",
    )
    red_ax_series.scatter(
        red_time_np,
        red_observations_np,
        color="#8f3f2f",
        alpha=0.35,
        s=12,
        label="noisy observations",
    )
    red_ax_series.plot(
        red_time_np,
        ordinary_filtered_mean_np,
        color="tab:green",
        linewidth=1.3,
        linestyle="-.",
        label="ordinary KF",
    )
    red_ax_series.plot(
        red_time_np,
        red_filtered_mean_np,
        color="#214c9a",
        linewidth=1.8,
        label="hybrid filtered estimate",
    )
    red_ax_series.fill_between(
        red_time_np,
        red_filtered_mean_np - 1.96 * red_filtered_std_np,
        red_filtered_mean_np + 1.96 * red_filtered_std_np,
        color="#4b72c2",
        alpha=0.18,
        linewidth=0,
    )
    red_ax_series.set_xlabel("time step")
    red_ax_series.set_ylabel("state")
    red_ax_series.grid(True, alpha=0.25)
    red_ax_series.legend(loc="best")

    red_ax_residual.axhline(0.0, color="black", linewidth=0.9, alpha=0.45)
    red_ax_residual.fill_between(
        red_time_np,
        -1.96 * _red_measurement_std,
        1.96 * _red_measurement_std,
        color="0.7",
        alpha=0.16,
        linewidth=0,
        label="measurement-noise 95% band",
    )
    red_ax_residual.scatter(
        red_time_np,
        red_measurement_noise,
        color="#8f3f2f",
        alpha=0.28,
        s=10,
        label="realized measurement noise",
    )
    red_ax_residual.plot(
        red_time_np,
        ordinary_residual,
        color="tab:green",
        linewidth=1.1,
        linestyle="-.",
        label="ordinary KF residual",
    )
    red_ax_residual.plot(
        red_time_np,
        red_predicted_residual,
        color="#6f8fd6",
        linewidth=1.1,
        linestyle="--",
        label="hybrid predicted residual",
    )
    red_ax_residual.plot(
        red_time_np,
        red_filtered_residual,
        color="#214c9a",
        linewidth=1.3,
        label="hybrid filtered residual",
    )
    red_ax_residual.set_xlabel("time step")
    red_ax_residual.set_ylabel("observation residual")
    red_ax_residual.grid(True, alpha=0.25)
    red_ax_residual.legend(loc="best")

    red_ax_psd.loglog(
        red_freq_positive,
        red_power_positive,
        color="tab:purple",
        linewidth=1.5,
        label="GP periodogram",
    )
    red_ax_psd.loglog(
        red_freq_positive,
        red_filtered_power_positive,
        color="#214c9a",
        linewidth=1.4,
        label="hybrid filtered periodogram",
    )
    red_ax_psd.loglog(
        red_freq_positive,
        red_predicted_power_positive,
        color="#6f8fd6",
        linestyle="--",
        linewidth=1.2,
        label="hybrid predicted periodogram",
    )
    red_ax_psd.loglog(
        red_freq_positive,
        red_white_reference_power,
        color="0.45",
        linestyle=":",
        linewidth=1.2,
        label="measurement-noise PSD reference",
    )
    red_ax_psd.loglog(
        red_freq_positive,
        red_reference_power,
        color="black",
        linestyle="--",
        linewidth=1.2,
        label=f"omega^-{red_beta:.2f} reference",
    )
    red_ax_psd.set_xlabel("frequency")
    red_ax_psd.set_ylabel("power")
    red_ax_psd.grid(True, which="both", alpha=0.25)
    red_ax_psd.legend(loc="best")
    red_fig.tight_layout()

    mo.vstack(
        [
            red_fig,
            mo.md(
                f"""
                GP target: `omega^-{red_beta:.2f}`. Hybrid filter uses Caputo order
                `{red_caputo_order:.3f}`, Caputo drift `{red_caputo_drift:.3f}`,
                and integer drift `{red_integer_drift:.3f}`. Ordinary KF drift:
                `{red_ordinary_drift:.3f}`.

                Observation RMSE: `{red_rmse_obs:.4f}`

                Ordinary KF RMSE: `{ordinary_rmse:.4f}`

                Hybrid fractional KF RMSE: `{red_rmse_filter:.4f}`

                Relative RMSE reduction: `{red_improvement:.1f}%`
                """
            ),
        ]
    )
    return


@app.cell
def _(mo):
    mo.md(r"""
    ## 6. What this example teaches

    The filtering problem is not hard because the Kalman filter changes. It is
    hard because the state representation changes.

    In an ordinary first-order model, \(x_n\) summarizes the past. In a Caputo
    model, \(x_n\) does not summarize the past; the derivative remembers older
    increments. The augmented state restores the Markov property by carrying
    the history that the derivative needs.

    For this finite demonstration, the augmentation is exact for the L1
    discretized model. In a long online system, the augmented dimension grows.
    Practical implementations then need a principled reduced-memory method,
    such as a sum-of-exponentials approximation to the Caputo kernel, a fixed
    finite-memory modeling assumption, or a latent representation justified by
    the physics.
    """)
    return


@app.cell
def _(mo):
    mo.md(r"""
    ## 7. Could this describe superdiffusive turbulent systems?

    Yes, but with important qualifications.

    A Caputo **time** derivative is mainly a way to encode temporal memory.
    In diffusion equations with \(0<\alpha<1\), time-fractional Caputo
    dynamics are often associated with subdiffusive waiting-time memory.
    Superdiffusive turbulent transport, by contrast, is often tied to spatial
    nonlocality, long jumps, Levy-walk behavior, coherent structures, or
    long-range correlations. Those effects are commonly modeled with spatial
    fractional operators, fractional advection-diffusion equations, or
    fractional Langevin models rather than a scalar Caputo-in-time state model
    alone.

    Still, Caputo fractional state-space models can be useful for turbulent
    systems when the reduced variables have genuine memory. They can act as
    data-assimilating surrogate models for quantities such as tracer moments,
    modal amplitudes, fluxes, or coarse observables. To claim superdiffusion,
    the model should reproduce a scaling law such as

    \[
    \mathbb{E}\{|X(t)-X(0)|^2\}\propto t^\beta,
    \qquad \beta>1,
    \]

    and its noise model should match the observed statistics. If the
    turbulent increments are heavy-tailed or strongly non-Gaussian, a particle
    filter, ensemble Kalman filter, or robust Kalman variant may be more
    faithful than the linear Gaussian filter used here for pedagogy.
    """)
    return


if __name__ == "__main__":
    app.run()
