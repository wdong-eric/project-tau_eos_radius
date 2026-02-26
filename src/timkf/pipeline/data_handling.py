import numpy as np
import libstempo as tempo
from typing import Tuple, Literal
from astropy import units as u

from ..constants import DAY_TO_SECONDS
from timkf import NP_LONGDOUBLE_TYPE


class PulsarDataLoader:
    """Load pulsar timing data into NumPy arrays.

    Notes:
    - `dtype` controls output precision family (`numpy` or `jax`), but returned
      arrays are plain NumPy so they can be consumed by either backend.
    """

    def __init__(self, dtype: str, software: str = "tempo"):
        self.supported_software = ["tempo"]
        self.supported_dtypes = ["numpy", "jax"]

        self.software = software
        self._validate_software()
        self.dtype = dtype
        self._validate_dtype()

    def _validate_software(self):
        if self.software not in self.supported_software:
            raise ValueError(
                f"Software {self.software} not supported. Currently only supported: {', '.join(self.supported_software)}"
            )

    def _validate_dtype(self):
        if self.dtype not in self.supported_dtypes:
            raise ValueError(
                f"Data type {self.dtype} not supported. Currently only supported: {', '.join(self.supported_dtypes)}"
            )

    def load(self, parfile: str, timfile: str):
        psr = tempo.tempopulsar(parfile=parfile, timfile=timfile)
        # sorted index
        isort = psr.pets().argsort()
        # pulse emission times (pets) is in units of days
        pets = np.asarray(psr.pets()[isort], dtype=NP_LONGDOUBLE_TYPE)
        # time in seconds, shifted so that the first pet is 0
        times = (pets - pets[0]) * DAY_TO_SECONDS
        # phase \propto pulse_number
        phases = np.asarray(psr.pulse_number[isort], dtype=NP_LONGDOUBLE_TYPE)
        # phase relative to the first pulse (i.e. set the phase of the first pulse to 0)
        phases -= phases[0]

        # f_0 is in units of Hz
        f_0 = NP_LONGDOUBLE_TYPE(psr["F0"].val)
        # f_dot is in units of Hz/s
        f_dot = NP_LONGDOUBLE_TYPE(psr["F1"].val)
        # PEPOCH is in units of days (MJD)
        pe_epoch = NP_LONGDOUBLE_TYPE(psr["PEPOCH"].val)
        # update f_0 deterministically to the first pet
        f_0 = f_0 + f_dot * (pets[0] - pe_epoch) * DAY_TO_SECONDS
        # toaerrs are in units of us -> convert to seconds
        toa_errors = np.asarray(
            u.us.to(u.s, psr.toaerrs[isort]), dtype=NP_LONGDOUBLE_TYPE
        )
        # phase measurement error (to leading order)
        R_phase = (toa_errors * f_0) ** 2
        # record the frequency channel
        f_channel = np.asarray(psr.freqs[isort], dtype=NP_LONGDOUBLE_TYPE)  # MHz

        # Convert phase quantities to radians.
        phases = phases * (2 * np.pi)
        R_phase = R_phase * (2 * np.pi) ** 2
        omgc0_par = f_0 * 2 * np.pi
        omgc_dot_par = f_dot * 2 * np.pi

        return self._package_data(
            times, phases, R_phase, f_channel, omgc0_par, omgc_dot_par, psr
        )

    def _package_data(
        self, times, phases, R_phase, f_bands, omgc0_par, omgc_dot_par, psr
    ) -> Tuple[
        Tuple[
            Literal["times"], Literal["phases"], Literal["R_phase"], Literal["f_bands"]
        ],
        Tuple[Literal["omgc0_par"], Literal["omgc_dot_par"]],
        Tuple[Literal["tempopulsar"], Literal["tempo2_residuals"]],
    ]:
        tempo2_residuals = np.asarray(psr.phaseresiduals(), dtype=NP_LONGDOUBLE_TYPE)
        tempo2_residuals = tempo2_residuals * (2 * np.pi)

        times = np.asarray(times, dtype=NP_LONGDOUBLE_TYPE)
        phases = np.asarray(phases, dtype=NP_LONGDOUBLE_TYPE)
        R_phase = np.asarray(R_phase, dtype=NP_LONGDOUBLE_TYPE)
        omgc0_par = NP_LONGDOUBLE_TYPE(omgc0_par)
        omgc_dot_par = NP_LONGDOUBLE_TYPE(omgc_dot_par)

        return (
            (times, phases, R_phase, f_bands),
            (omgc0_par, omgc_dot_par),
            (psr, tempo2_residuals),
        )
