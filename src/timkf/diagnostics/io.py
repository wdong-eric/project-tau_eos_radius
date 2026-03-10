from __future__ import annotations

from pathlib import Path

import numpy as np


def load_saved_samples(
    *,
    out_directory: str,
    samples_path: str | None,
    expected_names: list[str] | None = None,
) -> np.ndarray:
    """Load saved posterior samples from disk and validate parameter names."""
    resolved = (
        Path(samples_path) if samples_path else Path(out_directory) / "samples.npz"
    )
    if not resolved.exists():
        raise FileNotFoundError(
            f"Saved samples file not found: {resolved}. "
            "Run sampling first or pass --samples_path."
        )

    with np.load(resolved, allow_pickle=True) as payload:
        if "samples" not in payload:
            raise ValueError(
                f"Invalid samples file: missing 'samples' array in {resolved}"
            )
        samples = np.asarray(payload["samples"], dtype=np.float64)
        if expected_names is not None and "names" in payload:
            loaded_names = [str(v) for v in payload["names"].tolist()]
            if loaded_names != list(expected_names):
                raise ValueError(
                    "Saved sample parameter names do not match current run setup.\n"
                    f"Saved:   {loaded_names}\n"
                    f"Current: {list(expected_names)}"
                )
    return samples
