import marimo

__generated_with = "0.20.2"
app = marimo.App(width="medium")


@app.cell
def _():
    import marimo as mo
    import matplotlib.pyplot as plt
    import numpy as np
    import scienceplots

    from timkf.constants import SECONDS_PER_DAY
    from timkf.simulation.two_component_dm import simulate_two_component_dm_epochs
    from timkf.simulation.toas import simulate_toas
    from timkf.pipeline import PulsarDataLoader

    # plt.style.use("science")
    return SECONDS_PER_DAY, mo, np, plt, simulate_two_component_dm_epochs


@app.cell
def _(mo):
    mo.md(r"""
    # Two-component noise versus generic red noise

    This notebook draws one latent phase realization from the existing `timkf` two-component model, then compares it with generic Gaussian red-noise realizations whose one-sided power spectra scale as \(f^{-2}\) and \(f^{-4}\).
    """)
    return


@app.cell
def _(mo):
    mo.md(r"""
    ## What makes the two-component PSD different?

    The two-component phase PSD used here can be written, up to the overall one-sided PSD convention, as

    \[
    S_{\phi_{\rm c}}(\omega)
    \propto
    \frac{
        Q_{\rm tot}(1-f_{\rm s})
        \left\{
            \omega^2
            +
            \left[
                \frac{x_{\rm s}^2 f_{\rm s}}{1-f_{\rm s}} + (1-x_{\rm s})^2
            \right]\tau^{-2}
        \right\}
    }{
        \omega^4(\omega^2+\tau^{-2})
    },
    \]

    where \(f_{\rm s} = Q_{\rm s} / (Q_{\rm s} + Q_{\rm c})\) is the notebook parameter `fqs`. Defining

    \[
    C =
    \frac{x_{\rm s}^2 f_{\rm s}}{1-f_{\rm s}} + (1-x_{\rm s})^2 ,
    \]

    so \(C=1\) occurs exactly when

    \[
    f_{\rm s} = 1 - \frac{x_{\rm s}}{2}.
    \]

    More generally, \(C\approx 1\) when \(f_{\rm s}/(1-f_{\rm s})\approx(2-x_{\rm s})/x_{\rm s}\). For example, if \(x_{\rm s}\approx 1\), the cancellation happens for \(f_{\rm s}\approx 1/2\), not for either extreme \(f_{\rm s}\ll1\) or \(1-f_{\rm s}\ll1\). In that same \(x_{\rm s}\approx1\) regime, small \(f_{\rm s}\) gives \(C\ll1\), while \(f_{\rm s}\) very close to one gives \(C\gg1\).

    the spectral shape is

    \[
    S_{\phi_{\rm c}}(\omega)
    \propto
    \omega^{-4}\frac{\omega^2+C\tau^{-2}}{\omega^2+\tau^{-2}} .
    \]

    Therefore the two-component PSD is not just a generic power-law red noise: it has a coupling-time break near \(\omega\sim\tau^{-1}\), plus a numerator break near \(\omega\sim\sqrt{C}\tau^{-1}\). It behaves differently from a single generic red-noise PSD when these breaks fall inside the observed frequency band and \(C\) is far from one.

    - If \(C\approx 1\), the numerator and denominator breaks nearly cancel, so the spectrum looks like a generic \(f^{-4}\) red noise over the whole band.
    - If \(C\ll 1\), there is an intermediate range \(\sqrt{C}\tau^{-1}\ll\omega\ll\tau^{-1}\) where the spectrum is shallower, \(S_{\phi_{\rm c}}\propto\omega^{-2}\).
    - If \(C\gg 1\), there is an intermediate range \(\tau^{-1}\ll\omega\ll\sqrt{C}\tau^{-1}\) where the spectrum is steeper, \(S_{\phi_{\rm c}}\propto\omega^{-6}\).
    - Outside the break region, especially if the available frequencies are all well below or well above the relevant knees, the realization can look like an ordinary \(f^{-4}\) red-noise process even though its physical origin is two-component coupling.

    This also means the distinction is not present uniformly across all frequencies. At both sufficiently low and sufficiently high frequencies the two-component PSD returns to an \(f^{-4}\)-like slope; only the transition region around the two knees carries the shape information. If \(C=1\) exactly, the two breaks cancel and the PSD is a pure \(f^{-4}\) shape at all frequencies, up to normalization.

    In the time-domain comparison below, the two-component traces are RMS-normalized only for visual comparison; the periodograms use the unscaled simulated realizations.
    """)
    return


@app.cell
def _(SECONDS_PER_DAY, np):
    seed = 20260614
    rng = np.random.default_rng(seed)

    start_mjd = 53000.0
    years = 20.0
    cadence_days = .3
    times_days = np.arange(0.0, years * 365.25, cadence_days, dtype=np.float64)
    # times_days = times_days + rng.random(size=times_days.size) * cadence_days / 2
    times_sec = (start_mjd + times_days) * SECONDS_PER_DAY
    dt_sec = cadence_days * SECONDS_PER_DAY

    omega_ref = 1024.460252
    # omega_ref = 15.951229
    two_component_params = {
        "tau": 10.0**5.6,
        "x_s": 1 - 5e-3,
        # "x_s": 10**(-1.5),
        "Qtot": 10.0**-25.7,
        "fqs": [1.0e-4, 1.0 - 1.0e-4],
        # "fqs": [1.0e-4],
        "Qdm": 10.0**-40.0,
        "lag": 2e-10,
        "delta_omgc_0": -0.0e-9,
        # "delta_omgc_dot": -0.05e-18,
        "delta_omgc_dot": -0.0e-18,
        "delta_phic_0": 0.0,
        "delta_phis_0": 0.0,
        "delta_dm_0": 0.0,
        "EFAC_GLOBAL": 1.0,
        "EQUAD_GLOBAL": 0.0,
        "jitter_GLOBAL": 0.0,
    }
    _variant_keys = [
        _key for _key, _value in two_component_params.items() if isinstance(_value, list)
    ]
    _variant_lengths = [len(two_component_params[_key]) for _key in _variant_keys]
    if not _variant_lengths:
        _n_variants = 1
    elif len(set(_variant_lengths)) != 1 or _variant_lengths[0] == 0:
        raise ValueError("All list-valued two_component_params entries must have the same nonzero length.")
    else:
        _n_variants = _variant_lengths[0]

    two_component_param_sets = {}
    for _idx in range(_n_variants):
        _params = {
            _key: (_value[_idx] if _key in _variant_keys else _value)
            for _key, _value in two_component_params.items()
        }
        _label = (
            ", ".join(f"{_key}={_params[_key]:.4g}" for _key in _variant_keys)
            if _variant_keys
            else "baseline"
        )
        two_component_param_sets[_label] = _params
    return (
        dt_sec,
        omega_ref,
        rng,
        seed,
        times_days,
        times_sec,
        two_component_param_sets,
    )


@app.cell
def _(np):
    def sample_power_law_red_noise(
        rng: np.random.Generator,
        n_samples: int,
        dt_sec: float,
        exponent: float,
        target_rms: float,
    ) -> np.ndarray:
        """Draw a zero-mean Gaussian series with approximate PSD proportional to f^-exponent."""
        freqs = np.fft.rfftfreq(n_samples, d=dt_sec)
        coeff = np.zeros(freqs.shape, dtype=np.complex128)

        positive = freqs > 0.0
        scale = freqs[positive] ** (-0.5 * exponent)
        coeff[positive] = scale * (
            rng.normal(size=positive.sum()) + 1j * rng.normal(size=positive.sum())
        )

        if n_samples % 2 == 0:
            coeff[-1] = coeff[-1].real + 0.0j

        series = np.fft.irfft(coeff, n=n_samples)
        series -= np.mean(series)
        rms = np.std(series)
        if not np.isfinite(rms) or rms <= 0.0:
            raise ValueError("Generated a degenerate red-noise realization.")
        return series * (target_rms / rms)


    def periodogram_psd(series: np.ndarray, dt_sec: float) -> tuple[np.ndarray, np.ndarray]:
        """Hann-windowed one-sided periodogram for quick realization-level comparison."""
        y = np.asarray(series, dtype=np.float64)
        y = y - np.mean(y)
        window = np.hanning(y.size)
        yf = np.fft.rfft(y * window)
        freqs = np.fft.rfftfreq(y.size, d=dt_sec)

        psd = dt_sec * np.abs(yf) ** 2 / np.sum(window**2)
        if y.size > 2:
            psd[1:-1] *= 2.0
        return freqs[1:], psd[1:]


    def band_limited_power_law_psd(
        freq_hz: np.ndarray,
        exponent: float,
        target_rms: float,
        *,
        f_min_hz: float,
        f_max_hz: float,
    ) -> np.ndarray:
        """One-sided PSD A f^-exponent normalized over the sampled frequency band."""
        if np.isclose(exponent, 1.0):
            amplitude = target_rms**2 / np.log(f_max_hz / f_min_hz)
        else:
            amplitude = (
                target_rms**2
                * (1.0 - exponent)
                / (f_max_hz ** (1.0 - exponent) - f_min_hz ** (1.0 - exponent))
            )
        return amplitude * freq_hz**(-exponent)


    def two_component_phase_psd(freq_hz: np.ndarray, params: dict) -> np.ndarray:
        """One-sided continuous-time PSD for delta_phic driven by 2C white torques."""
        tau = float(params["tau"])
        x_s = float(params["x_s"])
        Qtot = float(params["Qtot"])
        fqs = float(params["fqs"])

        tauc = tau / x_s
        taus = tau / (1.0 - x_s)
        Qc = Qtot * (1.0 - fqs)
        Qs = Qtot * fqs

        omega = 2.0 * np.pi * np.asarray(freq_hz, dtype=np.float64)
        iomega = 1j * omega
        det = iomega * (iomega + 1.0 / tau)

        return 2.0 * Qtot * (
            omega**2 * (1 - fqs) + (x_s**2 * fqs + (1 - x_s) ** 2 * (1 - fqs)) / tau**2
        ) / np.abs(det * iomega) ** 2

    return (
        band_limited_power_law_psd,
        periodogram_psd,
        sample_power_law_red_noise,
        two_component_phase_psd,
    )


@app.cell
def _(
    np,
    omega_ref,
    seed,
    simulate_two_component_dm_epochs,
    times_sec,
    two_component_param_sets,
):
    phase_variance = 1.0e-30
    two_component_noises = {}
    for _idx, (_label, _params) in enumerate(two_component_param_sets.items()):
        sim = simulate_two_component_dm_epochs(
            times=times_sec,
            nu_ep_MHz=[np.asarray([14000.0], dtype=np.float64) for _ in times_sec],
            meas_cov_diag=[
                np.asarray([phase_variance], dtype=np.float64) for _ in times_sec
            ],
            params=_params,
            omega_ref=omega_ref,
            dm_process="rw",
            seed=seed + _idx,
        )

        _noise = np.asarray(sim["x_true"][:, 0], dtype=np.float64)
        two_component_noises[_label] = _noise - np.mean(_noise)
    target_rms = np.max(
        [np.std(_noise) for _noise in two_component_noises.values()]
    )
    two_component_time_noises = {}
    two_component_time_scales = {}
    for _label, _noise in two_component_noises.items():
        _rms = np.std(_noise)
        two_component_time_scales[_label] = target_rms / _rms
        two_component_time_noises[_label] = _noise * two_component_time_scales[_label]

    # injection_parfile = "/Users/Eric.Dong/Downloads/project-tau_eos_radius/notebooks/fake-simulate.par"

    # psr, states = simulate_toas(
    #     injection_per_pulsar=two_component_params,
    #     anchor_mjd=(start_mjd + times_days),
    #     parfile=injection_parfile,
    #     toa_meas_err_us=0.003,
    #     seed=seed,
    # )
    # pdl = PulsarDataLoader(force_global_system_tag=True)
    # payload = pdl.load(
    #     parfile=injection_parfile,
    #     timfile=injection_parfile.replace(".par", ".tim"),
    #     data_mode="nb",
    # )
    # times = payload.times_toa
    # two_component_noises = {"TOA residual": payload.phase_tempo_resid - np.mean(payload.phase_tempo_resid)}
    # target_rms = np.max([np.std(_noise) for _noise in two_component_noises.values()])
    return (
        target_rms,
        two_component_noises,
        two_component_time_noises,
        two_component_time_scales,
    )


@app.cell
def _(dt_sec, rng, sample_power_law_red_noise, target_rms, times_days):
    red_exponents = (2.0, 4.0)
    red_noise = {
        _exponent: sample_power_law_red_noise(
            rng=rng,
            n_samples=times_days.size,
            dt_sec=dt_sec,
            exponent=_exponent,
            target_rms=target_rms,
        )
        for _exponent in red_exponents
    }
    return (red_noise,)


@app.cell
def _(
    plt,
    red_noise,
    times_days,
    two_component_time_noises,
    two_component_time_scales,
):
    fig_time, axes = plt.subplots(1, 2, figsize=(12, 4.2), sharey=True)

    _colors = plt.rcParams["axes.prop_cycle"].by_key()["color"]
    for _idx, (_label, _noise) in enumerate(two_component_time_noises.items()):
        _scale = two_component_time_scales[_label]
        if _scale == 1.0:
            _aug_label = rf"{_label}"
        else:
            _aug_label = rf"{_label}, scaled $\times{_scale:.2g}$"
        axes[0].plot(
            times_days / 365.25,
            _noise,
            color=_colors[_idx % len(_colors)],
            lw=1.2,
            label=_aug_label,
        )
    axes[0].set_title("Two-component realizations, RMS-normalized")
    axes[0].set_xlabel("Time [yr]")
    axes[0].set_ylabel(r"scaled $\delta\phi_c$ [rad]")
    axes[0].legend(frameon=False)

    for _exponent, _color in zip(red_noise, ("tab:green", "tab:purple")):
        axes[1].plot(
            times_days / 365.25,
            red_noise[_exponent],
            lw=1.2,
            color=_color,
            label=rf"$S(f) \propto f^{{-{_exponent:g}}}$",
        )
    axes[1].set_title("Generic red-noise realizations")
    axes[1].set_xlabel("Time [yr]")
    axes[1].legend(frameon=False)

    # fig_time.suptitle(
    #     f"Time-domain comparison; 2C traces scaled to RMS = {target_rms:.2e} rad"
    # )
    fig_time.tight_layout()
    fig_time
    return


@app.cell
def _(
    SECONDS_PER_DAY,
    band_limited_power_law_psd,
    dt_sec,
    periodogram_psd,
    plt,
    red_noise,
    target_rms,
    two_component_noises,
    two_component_param_sets,
    two_component_phase_psd,
):
    fig_psd, axes_psd = plt.subplots(1, 1, figsize=(6, 4.6), sharex=True)

    _colors = plt.rcParams["axes.prop_cycle"].by_key()["color"]
    for _idx, _label in enumerate(two_component_noises):
        _color = _colors[_idx % len(_colors)]
        freq_hz, psd = periodogram_psd(two_component_noises[_label], dt_sec)
        axes_psd.loglog(
            freq_hz * SECONDS_PER_DAY,
            psd / SECONDS_PER_DAY,
            color=_color,
            lw=1.1,
            label=rf"2C noise, {_label}",
            alpha=0.35,
        )
        axes_psd.loglog(
            freq_hz * SECONDS_PER_DAY,
            two_component_phase_psd(freq_hz, two_component_param_sets[_label])
            / SECONDS_PER_DAY,
            color=_color,
            ls="--",
            lw=1.4,
            # label=rf"2C PSD, {_label}",
        )
    for _exponent, _color in zip(red_noise, ("tab:green", "tab:purple")):
        freq_hz, psd = periodogram_psd(red_noise[_exponent], dt_sec)
        axes_psd.loglog(
            freq_hz * SECONDS_PER_DAY,
            psd / SECONDS_PER_DAY,
            lw=1.2,
            color=_color,
            label=rf"generic red noise, $f^{{-{_exponent:g}}}$",
            alpha=0.35,
        )
        axes_psd.loglog(
            freq_hz * SECONDS_PER_DAY,
            band_limited_power_law_psd(
                freq_hz,
                _exponent,
                target_rms,
                f_min_hz=freq_hz[0],
                f_max_hz=freq_hz[-1],
            )
            / SECONDS_PER_DAY,
            lw=1.2,
            ls="--",
            color=_color,
            # label=rf"$f^{{-{_exponent:g}}}$ theory",
        )

    axes_psd.set_title("Periodograms of simulated noises")
    axes_psd.set_xlabel(r"Frequency [day$^{-1}$]")
    axes_psd.legend(frameon=False)
    axes_psd.grid(alpha=0.25, which="both")
    # fig_psd.suptitle("Periodograms with theoretical spectra")
    fig_psd.tight_layout()
    fig_psd
    return


@app.cell
def _(mo):
    mo.md(r"""
    ## Note on an alternative noise-fraction parameterization

    The regime bookkeeping becomes cleaner if we define an amplitude-like torque-noise fraction instead of a spin-noise fraction:

    \[
    \left(f_{\xi_{\rm c}}\right)^2
    =
    \frac{\langle|\xi_{\rm c}|^2\rangle}
    {\langle|\xi_{\rm s}|^2\rangle+\langle|\xi_{\rm c}|^2\rangle},
    \qquad
    \left(f_{\xi_{\rm s}}\right)^2
    =
    \frac{\langle|\xi_{\rm s}|^2\rangle}
    {\langle|\xi_{\rm s}|^2\rangle+\langle|\xi_{\rm c}|^2\rangle},
    \]

    so \((f_{\xi_{\rm c}})^2+(f_{\xi_{\rm s}})^2=1\). With \(I_i=x_i I_{\rm tot}\), \(x_{\rm c}=1-x_{\rm s}\), and \(Q_i=\langle|\xi_i|^2\rangle/I_i^2\),

    \[
    Q_{\rm c}\propto \left(\frac{f_{\xi_{\rm c}}}{x_{\rm c}}\right)^2,
    \qquad
    Q_{\rm s}\propto \left(\frac{f_{\xi_{\rm s}}}{x_{\rm s}}\right)^2 .
    \]

    In that convention the shape can be written as

    \[
    S_{\phi_{\rm c}}(\omega)
    \propto
    \frac{
        (f_{\xi_{\rm c}}/x_{\rm c})^2\omega^2+\tau^{-2}
    }{
        \omega^4(\omega^2+\tau^{-2})
    }
    \propto
    \omega^{-4}
    \frac{1+(x_{\rm c}/f_{\xi_{\rm c}})^2(\omega\tau)^{-2}}
         {1+(\omega\tau)^{-2}} .
    \]

    So the exact all-frequency cancellation condition is

    \[
    f_{\xi_{\rm c}} = x_{\rm c} .
    \]

    For power-law driving noises, being indistinguishable from a generic single power law across all frequencies is restrictive. If \(\xi_{\rm c}\) and \(\xi_{\rm s}\) have the same spectral index, their common power-law factor pulls out, and the remaining two-component rational factor must still cancel, i.e. \(f_{\xi_{\rm c}}=x_{\rm c}\). If the two driving noises have different spectral indices, exact degeneracy with one generic power law requires one component to dominate over the full frequency range. The useful crust-observed limit is \(\xi_{\rm c}\gg\xi_{\rm s}\), so \(f_{\xi_{\rm c}}\simeq1\); then cancellation further requires \(x_{\rm c}\simeq1\), equivalently \(x_{\rm s}\ll1\). A superfluid-dominated formal edge exists, but it is not as useful for the observed crust phase. On a finite observed band, approximate degeneracy can still happen whenever the knees sit outside the band.
    """)
    return


if __name__ == "__main__":
    app.run()
