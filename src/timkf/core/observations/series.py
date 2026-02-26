from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

import numpy as np


@dataclass(frozen=True)
class EpochObservation:
    y: np.ndarray
    H: np.ndarray
    R: np.ndarray

    @property
    def obs_dim(self) -> int:
        return int(np.asarray(self.y).shape[0])


@dataclass(frozen=True)
class ObservationSeries:
    epochs: tuple[EpochObservation, ...]

    def __post_init__(self):
        if len(self.epochs) == 0:
            raise ValueError("ObservationSeries cannot be empty")

        n_states = None
        for idx, ep in enumerate(self.epochs):
            y = np.asarray(ep.y)
            H = np.asarray(ep.H)
            R = np.asarray(ep.R)

            # Validate shapes: y, 1D array; H, 2D matrix; R, 2D matrix
            if y.ndim != 1:
                raise ValueError(f"Epoch {idx}: y must be 1D, got shape {y.shape}")
            if H.ndim != 2:
                raise ValueError(f"Epoch {idx}: H must be 2D, got shape {H.shape}")
            if R.ndim != 2:
                raise ValueError(f"Epoch {idx}: R must be 2D, got shape {R.shape}")

            # Validate dimensions
            m = y.shape[0]
            if H.shape[0] != m:
                raise ValueError(f"Epoch {idx}: H rows {H.shape[0]} != y dim {m}")
            if R.shape != (m, m):
                raise ValueError(f"Epoch {idx}: R shape {R.shape} must be ({m}, {m})")

            if n_states is None:
                n_states = H.shape[1]
            elif H.shape[1] != n_states:
                raise ValueError(
                    f"Epoch {idx}: H columns {H.shape[1]} != expected state dim {n_states}"
                )

    @classmethod
    def from_dense(cls, y, H, R) -> "ObservationSeries":
        """
        Construct an ObservationSeries from dense arrays, where each epoch's data is stacked along the first dimension.
        y: (N, m) array of observations for N epochs, each with m channels
        H: (N, m, n_state) array of measurement matrices for N epochs
        R: (N, m, m) array of measurement covariance matrices for N epochs
        """
        y_arr = np.asarray(y)
        H_arr = np.asarray(H)
        R_arr = np.asarray(R)

        if y_arr.ndim != 2:
            raise ValueError(f"y must be 2D (N, m), got {y_arr.shape}")
        if H_arr.ndim != 3:
            raise ValueError(f"H must be 3D (N, m, n_state), got {H_arr.shape}")
        if R_arr.ndim != 3:
            raise ValueError(f"R must be 3D (N, m, m), got {R_arr.shape}")

        n_obs = y_arr.shape[0]
        if H_arr.shape[0] != n_obs or R_arr.shape[0] != n_obs:
            raise ValueError("y, H, R must have matching epoch dimension")

        epochs = tuple(
            EpochObservation(y=y_arr[t], H=H_arr[t], R=R_arr[t]) for t in range(n_obs)
        )
        return cls(epochs=epochs)

    @classmethod
    def from_ragged(
        cls,
        y_by_epoch: Sequence[np.ndarray],
        H_by_epoch: Sequence[np.ndarray],
        R_by_epoch: Sequence[np.ndarray],
    ) -> "ObservationSeries":
        if not (len(y_by_epoch) == len(H_by_epoch) == len(R_by_epoch)):
            raise ValueError("y_by_epoch, H_by_epoch, R_by_epoch must have same length")

        epochs = tuple(
            EpochObservation(y=np.asarray(y), H=np.asarray(H), R=np.asarray(R))
            for y, H, R in zip(y_by_epoch, H_by_epoch, R_by_epoch)
        )
        return cls(epochs=epochs)

    @property
    def is_ragged(self) -> bool:
        dims = {ep.obs_dim for ep in self.epochs}
        return len(dims) > 1

    @property
    def max_obs_dim(self) -> int:
        return max(ep.obs_dim for ep in self.epochs)

    @property
    def n_obs(self) -> int:
        return len(self.epochs)

    @property
    def n_states(self) -> int:
        return int(np.asarray(self.epochs[0].H).shape[1])
