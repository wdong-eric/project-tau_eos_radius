"""Profile real-block whitening with column-count controls or an external sampler.

Reuses the benchmark's exact block sequences, physical parameter points and
numerical checks. See benchmark/README.md for commands and timing boundaries.
"""

from dataclasses import asdict, replace
from datetime import datetime, timezone
import argparse
import hashlib
import json
import os
from pathlib import Path
import platform
import time

import jax
import numpy as np
import psrspin_core
import psrspin_core.psrspin_core as native

import benchmark_rust_jax as benchmark


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--case", choices=[c.name for c in benchmark.CASES], default="j0740_dimensions")
    parser.add_argument("--columns", nargs="+", type=int)
    parser.add_argument("--repeat", type=int, default=51)
    parser.add_argument("--warmups", type=int, default=5)
    parser.add_argument("--sample-backend", choices=("rust", "jax"))
    parser.add_argument("--seconds", type=float, default=30.0)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists() or args.output.with_suffix(".hlo.txt").exists():
        parser.error("output already exists")
    if args.repeat < 1 or args.warmups < 1 or not np.isfinite(args.seconds) or args.seconds <= 0:
        parser.error("repeat, warmups and seconds must be positive")
    if args.columns is not None and (min(args.columns) < 0 or args.sample_backend):
        parser.error("columns must be nonnegative and apply only to column-count controls")
    case = next(c for c in benchmark.CASES if c.name == args.case)
    if not jax.config.x64_enabled:
        raise RuntimeError("float64 is required")
    jax.config.update("jax_enable_compilation_cache", False)
    sources = [Path(__file__), Path(benchmark.__file__), benchmark.DIMENSION_FIXTURE,
               benchmark.ROOT / "rust_core/src/kalman.rs", Path(native.__file__)]
    artifact = {
        "artifact_type": "psrspin.whitening_core_profile", "schema_version": 1,
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "platform": platform.platform(), "jax": jax.__version__, "numpy": np.__version__,
        "source_sha256": {str(p): hashlib.sha256(p.read_bytes()).hexdigest() for p in sources},
        "scope": "Synthetic values with exact fixture block sequence; CPU float64; full dynamics and design whitening.",
        "case": asdict(case), "repeat": args.repeat, "warmups": args.warmups,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with jax.default_device(jax.devices("cpu")[0]):
        if args.sample_backend:
            kf, design = benchmark.prepare_case(case)
            dts = np.diff(benchmark.epoch_times(case))
            points = (
                np.array([benchmark.REFERENCE_TAU, .25, 1e-24 * case.process_noise_scale, .4, 1.]),
                np.array([.65 * benchmark.REFERENCE_TAU, .8, 1.7e-24 * case.process_noise_scale, .7, .8]),
            )
            prepared = psrspin_core.PreparedTwoComponentWhitening(
                dts, benchmark.rust_epochs(kf, design), state_coordinates=case.state_coordinates,
                **benchmark.FIXED_PARAMETERS,
            )
            leaves = jax.device_put({"dts": dts, "fixed": benchmark.FIXED_PARAMETERS,
                                     "y": kf.y, "H": kf.H, "R": kf.R, "design": design})
            device_points = jax.device_put(points)
            jax.block_until_ready((leaves, device_points))
            compiled = benchmark.dynamics_target(kf.obs_dim_by_epoch, case.state_coordinates).lower(
                device_points[0], **leaves,
            ).compile()
            calls = {
                "rust": lambda i: prepared.run_whitening(*points[i]),
                "jax": lambda i: jax.block_until_ready(compiled(device_points[i], **leaves)),
            }
            artifact["max_abs_error_by_point"] = [
                benchmark.check_agreement(kf, design, calls["jax"](i), calls["rust"](i))
                for i in range(len(points))
            ]
            args.output.with_suffix(".hlo.txt").write_text(compiled.as_text())
            call = calls[args.sample_backend]
            for i in range(args.warmups):
                call(i % len(points))
            print(f"READY pid={os.getpid()} backend={args.sample_backend} seconds={args.seconds}", flush=True)
            start = time.perf_counter()
            count = 0
            while time.perf_counter() - start < args.seconds:
                call(count % len(points))
                count += 1
            artifact["external_sampling"] = {
                "backend": args.sample_backend, "pid": os.getpid(), "calls": count,
                "elapsed_s": time.perf_counter() - start,
                "scope": "Setup/checks/warmups precede READY; loop timing may be perturbed by sampler attachment.",
            }
        else:
            columns = args.columns if args.columns is not None else [0, 16, case.n_design_cols, 128]
            artifact["controls"] = []
            for width in dict.fromkeys(columns):
                current = replace(case, n_design_cols=width)
                start = time.perf_counter()
                kf, design = benchmark.prepare_case(current)
                common_setup_s = time.perf_counter() - start
                measured = benchmark.run_dynamics_evaluations(
                    current, kf, design, common_setup_s=common_setup_s,
                    repeat=args.repeat, warmups=args.warmups,
                )
                artifact["controls"].append({"n_design_cols": width, **measured})
                times = measured["timings"]
                core = measured["rust_profile"]["core"]["median_ms"]
                print(f"K={width}: Rust={times['rust_native_dynamics']['median_ms']:.3f} ms, "
                      f"JAX={times['jax']['median_ms']:.3f} ms, Rust core={core:.3f} ms", flush=True)
    with args.output.open("x") as stream:
        json.dump(artifact, stream, indent=2, allow_nan=False)
        stream.write("\n")
    print(f"Saved {args.output}")


if __name__ == "__main__":
    main()
