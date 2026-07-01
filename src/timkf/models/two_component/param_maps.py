from typing import NamedTuple


class ParamSet2C(NamedTuple):
    ratio: object
    Q_xitot: object
    p_xic: object
    tau: object = None
    lag: object = None
    omgc_dot: object = None

    @classmethod
    def from_xi_fraction(
        cls,
        *,
        ratio,
        Q_xitot,
        p_xic,
        tau=None,
        lag=None,
        omgc_dot=None,
    ):
        return cls(
            ratio=ratio,
            Q_xitot=Q_xitot,
            p_xic=p_xic,
            tau=tau,
            lag=lag,
            omgc_dot=omgc_dot,
        )

    @classmethod
    def from_legacy_qc_qs_ratio(
        cls,
        *,
        Qc,
        Qs,
        ratio,
        tau=None,
        lag=None,
        omgc_dot=None,
    ):
        x_c, x_s = x_split_from_ratio(ratio)
        Q_xic = Qc * x_c**2
        Q_xis = Qs * x_s**2
        Q_xitot = Q_xic + Q_xis
        p_xic = Q_xic / Q_xitot
        return cls(
            ratio=ratio,
            Q_xitot=Q_xitot,
            p_xic=p_xic,
            tau=tau,
            lag=lag,
            omgc_dot=omgc_dot,
        )

    @property
    def x_c(self):
        return 1.0 / (1.0 + self.ratio)

    @property
    def x_s(self):
        return self.ratio / (1.0 + self.ratio)

    @property
    def Q_xic(self):
        return self.Q_xitot * self.p_xic

    @property
    def Q_xis(self):
        return self.Q_xitot * (1.0 - self.p_xic)

    @property
    def Qc(self):
        return self.Q_xic / self.x_c**2

    @property
    def Qs(self):
        return self.Q_xis / self.x_s**2

    @property
    def tauc(self):
        return self._required("tau") / self.x_s

    @property
    def taus(self):
        return self._required("tau") / self.x_c

    @property
    def Nc(self):
        return (
            self._required("omgc_dot")
            + self.x_s * self._required("lag") / self._required("tau")
        )

    @property
    def Ns(self):
        return (
            self._required("omgc_dot")
            - self.x_c * self._required("lag") / self._required("tau")
        )

    def _required(self, field_name):
        value = getattr(self, field_name)
        if value is None:
            raise ValueError(
                f"ParamSet2C.{field_name} is required for this derived quantity."
            )
        return value


def x_split_from_ratio(ratio):
    x_c = 1.0 / (1.0 + ratio)
    x_s = ratio / (1.0 + ratio)
    return x_c, x_s
