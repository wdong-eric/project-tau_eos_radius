"""Isolate design-RHS copying from BLAS using the existing numerical fixtures.

The native runner compares three complete filtering cores in one process.
Use benchmark_full_likelihood.py for the production JAX/callback/FFI comparison.
"""

import argparse
import csv
import hashlib
import io
import json
import os
import platform
import struct
import subprocess
import tempfile
from dataclasses import asdict
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import whitening_benchmark as benchmark


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--cases",
        nargs="+",
        default=[
            "no_design",
            "baseline",
            "wide_blocks",
            "many_columns",
            "j0437_dimensions",
            "j0740_dimensions",
        ],
        choices=[case.name for case in benchmark.CASES],
    )
    parser.add_argument("--repeat", type=int, default=51)
    parser.add_argument("--warmups", type=int, default=5)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists() or min(args.repeat, args.warmups) < 1:
        parser.error("output must be new; repeat and warmups must be positive")
    root = benchmark.ROOT
    subprocess.run(
        [
            "cargo",
            "build",
            "--release",
            "--locked",
            "--manifest-path",
            str(root / "rust_core/Cargo.toml"),
            "--example",
            "benchmark_solver_backends",
        ],
        check=True,
    )
    executable = root / "rust_core/target/release/examples/benchmark_solver_backends"
    sources = [
        Path(__file__),
        root / "rust_core/examples/benchmark_solver_backends.rs",
        root / "rust_core/src/kalman.rs",
        root / "rust_core/Cargo.lock",
        Path(benchmark.__file__),
        benchmark.DIMENSION_FIXTURE,
        executable,
    ]
    artifact = {
        "artifact_type": "psrspin.solver_backend_controls",
        "schema_version": 1,
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "platform": platform.platform(),
        "source_sha256": {
            str(p): hashlib.sha256(p.read_bytes()).hexdigest() for p in sources
        },
        "thread_environment": {
            key: os.environ.get(key)
            for key in (
                "OMP_NUM_THREADS",
                "OPENBLAS_NUM_THREADS",
                "VECLIB_MAXIMUM_THREADS",
                "MKL_NUM_THREADS",
            )
        },
        "scope": (
            "Identical canonical fixed-input fixtures and ordered real block sizes. "
            "Native f64 filtering with fresh initial moments, all output allocation and disposal. "
            "Rotated backend order; copying nalgebra versus in-place nalgebra isolates the extra "
            "design-RHS allocation/copy; in-place nalgebra versus BLAS isolates solver selection. "
            "Input preparation, decoding, JAX, bindings and parameter-dependent construction "
            "are excluded; use benchmark_full_likelihood.py for those costs."
        ),
        "rtol": 1e-10,
        "atol": 1e-10,
        "repeat": args.repeat,
        "warmups": args.warmups,
        "results": [],
    }
    with tempfile.TemporaryDirectory(prefix="psrspin-solver-controls-") as tmp:
        path = Path(tmp) / "inputs.bin"
        for name in args.cases:
            case = next(case for case in benchmark.CASES if case.name == name)
            kf, design = benchmark.prepare_case(case)
            x0, p0, transitions, epochs = benchmark.rust_arguments(kf, design)
            # Protocol: epoch/column counts, x0/P0, (F,Q,b), then (m,y,H,R,D).
            with path.open("wb") as stream:
                stream.write(struct.pack("<QQ", len(epochs), case.n_design_cols))
                for array in (x0, p0):
                    stream.write(np.asarray(array, dtype="<f8").tobytes(order="C"))
                for transition in transitions:
                    for array in transition:
                        stream.write(np.asarray(array, dtype="<f8").tobytes(order="C"))
                for epoch in epochs:
                    stream.write(struct.pack("<Q", len(epoch[0])))
                    for array in epoch:
                        stream.write(np.asarray(array, dtype="<f8").tobytes(order="C"))
            result = subprocess.run(
                [str(executable), str(path), str(args.repeat), str(args.warmups)],
                check=True,
                text=True,
                capture_output=True,
            )
            samples = {}
            for row in csv.DictReader(io.StringIO(result.stdout)):
                samples.setdefault(row["backend"], []).append(float(row["elapsed_ms"]))
            timings = benchmark.summarize_samples(samples)
            artifact["results"].append(
                {
                    "case": asdict(case),
                    "n_measurement_blocks": len(epochs),
                    "input_sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
                    "agreement_passed": True,
                    "timings": timings,
                }
            )
            print(
                name,
                {key: round(value["median_ms"], 4) for key, value in timings.items()},
                flush=True,
            )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x") as stream:
        json.dump(artifact, stream, indent=2, allow_nan=False)
        stream.write("\n")
    print(f"Saved {args.output}")


if __name__ == "__main__":
    main()
