import logging
from libstempo import toasim as t2sim
import numpy as np

from timkf.pipeline.data_loader import PulsarDataLoader

from .two_component_dm import simulate_two_component_dm_epochs
from ..constants import SECONDS_PER_DAY


logger = logging.getLogger(__name__)
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(levelname)s - %(name)s - %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)


def simulate_toas(
    injection_per_pulsar: dict, parfile: str, anchor_mjd, toa_meas_err_us, seed=None
):
    """Simulate TOAs for a pulsar with a given set of parameters.

    Parameters
    ----------
    injection_per_pulsar : float
        The parameter value to inject for the pulsar.
    parfile : str
        The path to the par file containing the pulsar parameters.
    anchor_mjd : array-like
        The MJD times at which to simulate the TOAs.
    seed : int, optional
        The random seed for reproducible results.

    Returns
    -------
    psr : toasim.Pulsar
        A simulated pulsar object containing the generated TOAs.
    """
    logger.info(
        f"Simulating TOAs with raw measurement error of {toa_meas_err_us:.2f} microseconds based on injected parameters."
    )
    psr = t2sim.fakepulsar(parfile=parfile, obstimes=anchor_mjd, toaerr=toa_meas_err_us)
    timfile = parfile.replace(".par", ".tim")
    psr.savetim(timfile)

    t_ref_mjd = np.asarray(psr.stoas, dtype=np.longdouble)
    logger.debug(
        f"Simulating noiseless TOAs (with measurement errors) for pulsar {psr.name} at MJDs: {t_ref_mjd}"
    )

    pdl = PulsarDataLoader(force_global_system_tag=True)
    payload = pdl.load(
        parfile=parfile,
        timfile=timfile,
        data_mode="nb",
    )
    psr = payload.psr
    logger.info(f"Loaded the simulated pulsar {psr.name} with {psr.nobs} TOAs.")
    logger.info(
        f"Pulsar parameters: F0={psr['F0']}, F1={psr['F1']}, PEPOCH={psr['PEPOCH']}"
    )
    times = psr.stoas * SECONDS_PER_DAY
    sim_outputs = simulate_two_component_dm_epochs(
        times=times,
        nu_ep_MHz=np.ones_like(payload.freq_mhz) * 1e40,
        meas_cov_diag=payload.var_by_epoch,
        params=injection_per_pulsar,
        omega_ref=payload.omgc0_par,
        dm_process="rw",
        seed=seed,
    )
    delta_phis = np.array(sim_outputs["y_by_epoch"], dtype=np.longdouble).flatten()
    states_true = sim_outputs["x_true"]

    omega_ref = psr["F0"].val + psr["F1"].val * (t_ref_mjd - psr["PEPOCH"].val)
    omega_ref *= 2 * np.pi
    logger.info(
        f"Calculated reference angular frequency (omega_ref) at first TOA: {omega_ref[0]:.6f} rad/s, at last TOA: {omega_ref[-1]:.6f} rad/s."
    )

    delta_t_sec = -delta_phis / omega_ref

    logger.info(
        f"Injecting timing residuals with max amplitude {np.max(np.abs(delta_t_sec)):.2e} seconds, average amplitude {np.mean(np.abs(delta_t_sec)):.2e} seconds, and min amplitude {np.min(np.abs(delta_t_sec)):.2e} seconds."
    )

    psr.stoas[:] += delta_t_sec / SECONDS_PER_DAY

    # add measurement errors back to the TOAs (since the simulation of residuals is noiseless)
    # efac = np.float64(injection_per_pulsar.get("EFAC_GLOBAL", 1.0))
    # equad = np.float64(injection_per_pulsar.get("EQUAD_GLOBAL", 0.0))
    # jitter = np.float64(injection_per_pulsar.get("jitter_GLOBAL", 0.0))
    # t2sim.add_efac(psr, efac, seed=seed)
    # t2sim.add_equad(psr, equad, seed=seed)
    # t2sim.add_jitter(psr, jitter, seed=seed)

    # save the modified TOAs back to the tim file
    psr.savetim(timfile)

    return psr, states_true
