"""Resume a real JAXNS checkpoint in a fresh interpreter for integration tests."""

import json
import sys
from pathlib import Path
from unittest.mock import patch

import jax
import numpy as np
from jaxns.checkpoint import CheckpointManager
from jaxns.core import NestedSampler

from psrspin.inference import run_jaxns_model
from psrspin.statespace.filtering import rust_whitening


def main():
    output = Path(sys.argv[1])
    settings = json.loads(Path(sys.argv[2]).read_text())
    expected_backend = sys.argv[3]
    assert not rust_whitening._registered

    with jax.default_device(jax.devices("cpu")[0]):
        with CheckpointManager(output / "nested_checkpoint") as manager:
            state = manager.load()
        assert state is not None
        hybrid = state.model.prior_model.fn.args[1].hybrid_model
        assert hybrid.whitening_backend == expected_backend
        assert not rust_whitening._registered
        assert float(state.expected_log_Z_uncert) > settings["logz_uncertainty"]
        assert not (output / "ns_results.pkl").exists()

        # A fresh run with the same seed could also match the reference outputs.
        with patch.object(
            NestedSampler,
            "_initialise",
            side_effect=AssertionError("must resume the saved sampler state"),
        ):
            idata = run_jaxns_model(state.model, output_dir=output, **settings)

    assert rust_whitening._registered == (expected_backend == "rust_ffi")
    report = {
        "initial_num_samples": int(state.num_samples),
        "attrs": idata.attrs,
        "posterior": {
            name: np.asarray(values).tolist()
            for name, values in idata.posterior.data_vars.items()
        },
    }
    (output / "resume_report.json").write_text(json.dumps(report))


if __name__ == "__main__":
    main()
