# Setup
import numpy as np
import jax.numpy as jnp
import jax
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec

from timkf.constants import SECONDS_PER_DAY
from timkf.models import TwoComponentPhaseModelWithDM
from timkf.kalman import KalmanFilterStandard
from timkf.pipeline import (
    get_fixed_param_items,
    build_two_component_dm_transform_fn,
    AnalysisRunner,
    PulsarDataLoader,
)
from timkf.diagnostics import make_cornerplot
from timkf.simulation.toas import simulate_toas
from timkf.diagnostics import idata_theta_to_2d, load_saved_idata

try:
    import scienceplots

    # plt.style.use("science")
except ImportError:
    pass

jax.config.update("jax_enable_x64", True)
SEED = 20260304
rng = np.random.default_rng(SEED)
print("np.longdouble info:", np.finfo(np.longdouble))

# =============== CELL 1: Simulation parameters ===============
# Reference spin trend used for residualization
# OMEGA_REF = 1090.7  # rad/s
OMEGA_REF = 1024.460252  # rad/s
# OMEGA_DOT_REF = -1.08e-14  # rad/s^2
OMEGA_DOT_REF = -8.0402539701722147637e-16 * 2 * np.pi

DATA_MODE = "nb"


def compute_lag_est(omega_dot, tau=None, x_s=None):
    if x_s is None:
        x_s = 1e-4
    if tau is None:
        tau = 1e6
    return tau * np.abs(omega_dot) / x_s


TAU_INJECT = 10 ** (5.6)
X_S_INJECT = 5e-3
X_C_INJECT = 1.0 - X_S_INJECT
RATIO_INJECT = X_S_INJECT / X_C_INJECT
Q_TOT_OLD_INJECT = 10**-24.2
FQS_OLD_INJECT = 1e-4
Q_XIC_INJECT = Q_TOT_OLD_INJECT * (1.0 - FQS_OLD_INJECT) * X_C_INJECT**2
Q_XIS_INJECT = Q_TOT_OLD_INJECT * FQS_OLD_INJECT * X_S_INJECT**2
Q_XITOT_INJECT = Q_XIC_INJECT + Q_XIS_INJECT
P_XIC_INJECT = Q_XIC_INJECT / Q_XITOT_INJECT
lag_est = compute_lag_est(OMEGA_DOT_REF, tau=TAU_INJECT, x_s=X_S_INJECT)
print(f"lag estimate: {lag_est:.2e} rad/s")

truth_sampled = {
    # Two-component + DM dynamics
    "log10tau": np.log10(TAU_INJECT),  # seconds
    "ratio": RATIO_INJECT,  # x_s / x_c
    "log10Q_xitot": np.log10(Q_XITOT_INJECT),  # rad^2/s^3
    "p_xic": P_XIC_INJECT,  # dimensionless
    "log10Qdm": -30,  # pc^2/cm^6/s
    "lag": -0.1 * lag_est,  # rad/s
    "z_delta_omgc_0": -0.0,  # rad/s
    "z_delta_omgc_dot": -5e-2,  # rad/s^2
    # Measurement hyperparameters
    "EFAC_GLOBAL": 0.6,
    "log10EQUAD_GLOBAL": -4.1,  # rad
    "log10jitter_GLOBAL": -10,  # rad
    # Explicit initial phases required by current simulation API
    "delta_phic_0": 0.0,
    "delta_phis_0": 0.0,
    # "delta_omgs_0": 0.0,  # rad/s
    "delta_dm_0": 0.0,  # pc/cm^3
    # "log10tau_dm": 7.1,  # seconds
}


def transform_fn(theta):
    return build_two_component_dm_transform_fn(data_mode=DATA_MODE, dm_process="rw")(
        theta
    )


true_params = {
    k: np.asarray(v, dtype=np.float64) for k, v in transform_fn(truth_sampled).items()
}

# 15 years of nominal weekly cadence, then jitter + random dropouts.
START_MJD = 53000.0
DAYS_PER_YEAR = 365.0
YEARS = 10.0
CADENCE_DAYS = 3.0
nominal_days = np.arange(
    START_MJD, START_MJD + YEARS * DAYS_PER_YEAR, CADENCE_DAYS, dtype=np.float64
)

# Non-uniform visits: jitter around weekly cadence + random dropouts
anchor_mjd = nominal_days + rng.uniform(
    -CADENCE_DAYS / 2, CADENCE_DAYS / 2, size=nominal_days.size
)
anchor_mjd = np.sort(anchor_mjd)
anchor_mjd = anchor_mjd[rng.uniform(size=anchor_mjd.size) > 0.2]  # keep ~80%


# injection_parfile = "../outdir_injection_noDM-toasim/fake_J0437-4715.par"
injection_parfile = "/fred/oz022/wdong/tau_eos_radius/notebooks/B1953+29-simulate.par"

psr, metadata_sim = simulate_toas(
    injection_per_pulsar=true_params,
    anchor_mjd=anchor_mjd,
    parfile=injection_parfile,
    toa_meas_err_us=0.03,
    seed=SEED,
)

jnp.savez("/fred/oz022/wdong/tau_eos_radius/outdir_injection_noDM-toasim-Q24/simulation_metadata.npz", **metadata_sim)
print(f"Simulated {psr.nobs} TOAs for pulsar {psr.name}.")
print(f"Metadata shape: {metadata_sim['x_true'].shape}")

# =============== CELL 2: Load and plot data ===============
pdl = PulsarDataLoader(force_global_system_tag=True)
payload = pdl.load(
    parfile=injection_parfile,
    timfile=injection_parfile.replace(".par", ".tim"),
    data_mode=DATA_MODE,
)
times = payload.times_toa
y_resid = payload.phase_tempo_resid

fig = plt.figure(figsize=(10, 12))
ax = fig.add_subplot(2, 1, 1)
ax.plot(
    times / SECONDS_PER_DAY,
    metadata_sim["y_by_epoch"],
    "o",
    label=r"injected $\delta \phi$ with meas noise",
    color="tab:green",
    markersize=2,
)
ax.plot(
    times / SECONDS_PER_DAY,
    metadata_sim["x_true"][:, 0],
    "x",
    label=r"injected true $\delta \phi$",
    color="tab:orange",
    markersize=3,
)

ax = fig.add_subplot(2, 1, 2)
ax_res = ax.twinx()
ax.plot(
    times / SECONDS_PER_DAY, y_resid, "o", label=r"tempo $\delta \phi$", markersize=4
)
ax.plot(
    times / SECONDS_PER_DAY,
    metadata_sim["x_true"][:, 0],
    "x",
    label=r"injected true $\delta \phi$",
    color="tab:orange",
    markersize=3,
)
ax_res.plot(
    times / SECONDS_PER_DAY,
    y_resid - metadata_sim["x_true"][:, 0],
    "o",
    color="tab:gray",
    markersize=4,
)
ax.set_xlabel("Time [days]")
ax.set_ylabel("$\delta \phi$ [rad]")
ax_res.set_ylabel("tempo residual - injected $\delta \phi$ [rad]")
# fig.legend()
ax.legend()
# plt.show()
plt.savefig("/fred/oz022/wdong/tau_eos_radius/outdir_injection_noDM-toasim-Q24/data_overview.png", dpi=300)

# =============== CELL 3: Warmup and compare KF likelihood ===============
# Optional check: direct residual-data model should match likelihood at truth
model_resid = TwoComponentPhaseModelWithDM(
    times=times,
    data=y_resid,
    meas_cov_diag=payload.var_by_epoch,
    nu_ep_MHz=jnp.ones_like(payload.freq_mhz) * 1e40,
    omega_ref=payload.omgc0_par,
    data_mode=DATA_MODE,
    dm_process="rw",
    system_tag_by_epoch=payload.system_tag_by_epoch,
)

prepared_resid = model_resid.prepare(true_params)

ll_skf = KalmanFilterStandard(prepared_resid).get_likelihood()
print("loglike(resid-data model):", float(ll_skf))
ll_pkf = KalmanFilterStandard(prepared_resid).get_likelihood(use_pkf=True)
print("loglike(resid-data model, PKF):", float(ll_pkf))


# =============== CELL 4: Set up priors and inference model ===============
prior_input = {
    "log10tau": ("u", 3.0, 9.0),
    "ratio": ("logu", 1e-4, 1e4),
    "log10Q_xitot": ("u", -28.5, -18.0),
    "p_xic": ("u", 0.0, 1.0),
    # "log10Qdm": ("u", -16.0, -10.0),
    "log10Qdm": ("d", -30.0),
    "lag": ("u", -10 * lag_est, 10 * lag_est),
    "z_delta_omgc_0": ("u", -10.0, 10.0),
    "z_delta_omgc_dot": ("u", -10.0, 10.0),
    "EFAC_GLOBAL": ("u", 0.01, 5.0),
    "log10EQUAD_GLOBAL": ("u", -10.0, -2.0),
    # "log10EQUAD_GLOBAL": ("d", -10.0),
    # "log10jitter_GLOBAL": ("u", -10.0, -2.0),
    "log10jitter_GLOBAL": ("d", -10.0),
    "delta_phic_0": ("d", 0.0),
    "delta_phis_0": ("d", 0.0),
    # "delta_omgs_0": ("d", 0.0),
    "delta_dm_0": ("d", 0.0),
    # "log10tau_dm": ("u", 3.0, 9.0),
}

runner = AnalysisRunner()
prior_specs = runner.setup_priors(
    prior_dict_input=prior_input, tempo_psr=None, derive_missing_spin_priors=False
)
sampled_names = runner.get_sampled_param_names()
transform_fn = build_two_component_dm_transform_fn(data_mode=DATA_MODE, dm_process="rw")


def evaluate_loglike(params: dict) -> jnp.ndarray:
    prepared = model_resid.prepare(params)
    return KalmanFilterStandard(prepared).get_likelihood(use_pkf=True)
    # return KalmanFilterStandard(prepared).get_likelihood()


model_fn = runner.build_numpyro_model(
    loglike_fn=evaluate_loglike, transform_fn=transform_fn
)

# =============== CELL 5: Run inference ===============
# set smaller values for quick smoke, then increase
NUM_WARMUP = 400
NUM_SAMPLES = 600
ACC_PROB = 0.9
SAVE_DIR = "/fred/oz022/wdong/tau_eos_radius/outdir_injection_noDM-toasim-Q24"
# SAVE_DIR = "../outdir_injection_noDM-toasim-Q26"
_par_squeeze = [name + f"{v:.4f}" for name, v in true_params.items()]
SAVE_PATH = f"{SAVE_DIR}/2C-{'-'.join(_par_squeeze)}-samples.nc"
print("save path:", SAVE_PATH)

try:
    idata = load_saved_idata(out_directory=None, samples_path=SAVE_PATH)
except FileNotFoundError:
    # init_values = runner.draw_initial_values(rng=rng)
    # idata = runner.run_nuts(
    #     model_fn=model_fn,
    #     init_values=init_values,
    #     num_warmup=NUM_WARMUP,
    #     num_samples=NUM_SAMPLES,
    #     num_chains=1,
    #     seed=SEED,
    #     acceptance_prob=ACC_PROB,
    # )
    idata = runner.run_nested(
        model_fn=model_fn,
        num_samples=NUM_SAMPLES,
        constructor_kwargs={"num_live_points": 50 * len(sampled_names)},
        termination_kwargs={"dlogZ": 0.001},
        seed=SEED,
        results_path=SAVE_PATH.replace(".nc", "-results.json"),
    )
    idata.to_netcdf(SAVE_PATH)

# print(idata.sample_stats)
samples = idata_theta_to_2d(idata, expected_names=sampled_names)

samples_dict = {name: samples[:, i] for i, name in enumerate(sampled_names)}
print("samples shape:", samples.shape)
print("backend:", idata.attrs.get("backend"))

# =============== CELL 6: Plot results ===============
LATEX_NAME_MAP = {
    "EFAC_GLOBAL": r"$\rm{EFAC}_{\rm{global}}$",
    "DMEFAC_GLOBAL": r"$\rm{DMEFAC}_{\rm{global}}$",
    "log10EQUAD_GLOBAL": r"$\log_{10}\rm{EQUAD}_{\rm{global}}$",
    "log10DMEQUAD_GLOBAL": r"$\log_{10}\rm{DMEQUAD}_{\rm{global}}$",
    "log10jitter_GLOBAL": r"$\log_{10}{\rm{jitter}}_{\rm{global}}$",
    "log10Qdm": r"$\log_{10}Q_{\rm{DM}}$",
    "log10Q_xitot": r"$\log_{10}Q_{\xi_{\rm{tot}}}$",
    "p_xic": r"$p_{\xi_{\rm{c}}}$",
    "log10tau_dm": r"$\log_{10}\tau_{\rm{DM}}$",
    "log10tau": r"$\log_{10}\tau$",
    "ratio": r"$x_{\rm{s}}/x_{\rm{c}}$",
    "z_delta_omgc_0": r"$Z_{\delta\Omega_{\rm{c,0}}}$",
    "z_delta_omgc_dot": r"$Z_{\delta\dot{\Omega}_{\rm{c}}}$",
}

make_cornerplot(
    idata=idata,
    out_path=None,
    latex_labels=LATEX_NAME_MAP,
    truths=truth_sampled,
    truth_color="tab:red",
    quantiles=[0.16, 0.5, 0.84],
    # smooth=0.5,
    # prior_support={name: prior_input[name][1:] for name in sampled_names}
)
plt.savefig(f"{SAVE_DIR}/cornerplot.png", dpi=300)


# =============== CELL 7: Plot residuals with posterior samples ===============
# Convert posterior median sampled params -> physical params and run state filtering
sample_med = {name: np.median(np.asarray(samples_dict[name])) for name in sampled_names}
p_med = get_fixed_param_items(prior_specs)
p_med.update(transform_fn({**sample_med, **p_med}))

kf_np = KalmanFilterStandard(model_resid.prepare(p_med))
state_np = kf_np.get_states()

gs = GridSpec(5, 1, figure=plt.figure(figsize=(10, 12)))
axs = [plt.subplot(gs[i]) for i in range(5)]
_state_labels = [
    "$\\delta \\phi_c$",
    "$\\delta \\phi_s$",
    "$\\delta \\Omega_c$",
    "$\\delta \\Omega_s$",
    "$\\delta \\text{DM}$",
]
for i, slabel in enumerate(_state_labels):
    axs[i].set_title(slabel)
    axs[i].plot(
        times[1:] / SECONDS_PER_DAY,
        metadata_sim["x_true"][1:, i],
        label="Injected",
        lw=2,
        color="tab:orange",
    )
    axs[i].plot(
        times[1:] / SECONDS_PER_DAY,
        np.asarray(state_np.x_pred)[:, i],
        label="Predicted (posterior median)",
        lw=1.5,
    )
    ax_twin = axs[i].twinx()
    ax_twin.plot(
        times[1:] / SECONDS_PER_DAY,
        np.asarray(metadata_sim["x_true"][1:, i] - state_np.x_pred[:, i]),
        color="gray",
        alpha=0.5,
        label="Residual",
        lw=1,
    )
    ax_twin.set_ylabel("residual")
    if i == 1:
        axs[i].legend(loc="upper left")
        ax_twin.legend(loc="upper right")
# phic
axs[0].set_xlabel("time [day]")
axs[0].set_ylabel("$\\delta \\phi_c$ [rad]")
# phis
axs[1].set_xlabel("time [day]")
axs[1].set_ylabel("$\\delta \\phi_s$ [rad]")
# omgc
axs[2].set_xlabel("time [day]")
axs[2].set_ylabel("$\\delta \\Omega_c$ [rad / s]")
# omgs
axs[3].set_xlabel("time [day]")
axs[3].set_ylabel("$\\delta \\Omega_s$ [rad / s]")
# dm
axs[4].set_xlabel("time [day]")
axs[4].set_ylabel("$\\delta \\text{DM}$ [pc / cm^3]")
plt.tight_layout()
plt.savefig(f"{SAVE_DIR}/residuals.png", dpi=300)
