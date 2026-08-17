"""Canonical two-component inertia and torque-noise parameterization."""

from typing import NamedTuple


class ParamSet2C(NamedTuple):
    ratio: object
    Q_xitot: object
    p_xic: object

    @classmethod
    def from_xi_fraction(cls, *, ratio, Q_xitot, p_xic):
        return cls(ratio=ratio, Q_xitot=Q_xitot, p_xic=p_xic)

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
