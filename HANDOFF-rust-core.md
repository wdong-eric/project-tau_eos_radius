# Rust numerical core: implementation handoff

## Current interfaces after the 2026-11-15 cleanup

This worktree is `/Users/Eric.Dong/Downloads/project-tau_eos_radius-rust`.
Inspect the live files and Git status before continuing; user changes may be staged.
The current cleanup was delegated to Codex for review. Subsequent guided work
should follow the user's current instructions rather than infer permission to edit.

## Production ownership

`HybridModel._whiten` selects JAX, Rust callback or Rust FFI. Python/JAX currently
constructs `x0/P0/F/Q/B` and the observation/design arrays. The callback and FFI
routes share `rust_core/src/native_whitening.rs`, which converts the borrowed
C-order buffers and invokes the Kalman forward and reverse routines.

- `rust_core/src/python.rs` only declares modules and exports the callback
  forward/pullback functions and optional FFI registration.
- `rust_core/src/python/native_whitening.rs` adapts NumPy buffers for callbacks.
- `rust_core/src/python/ffi.rs` exposes the XLA handler capsules.
- `rust_core/src/ffi/handlers.cc` adapts typed XLA FFI calls to the Rust C ABI in
  `rust_core/src/native_whitening/ffi.rs`.
- The native boundary supports two or three states and zero design columns.
  Inert padding contributes no observations, whitening output or cotangents.
- Native pullbacks recompute their forward tape. Parameter transforms, physical
  derivatives, marginalization and sampling remain in Python/JAX.

The old standalone/prepared Python whitening APIs, Rust physical-parameter
benchmark classes and internal profiling methods have been removed. Do not
reintroduce them to benchmark production performance.

## Native two-component model

`rust_core/src/state_space_models/two_component.rs` provides:

- `TwoComponentParameters::new(tau, xratio_sc, c_xi)`, where `c_xi` is the symmetric
  2x2 covariance intensity of total-inertia-normalized torques `(xi_c, xi_s)`,
  in rad^2/s^3. The caller owns finite/positive/PSD input validation. Zero and
  singular covariance are allowed.
- `StateCoordinates::{PhicOmgcXsdlag, PhicOmgcOmgs}` selects the state ordering.
- `discretize_transition(dt, params, omgc_dot, lag, state_coords)` returns
  `StateTransition<T, 3>`. `dt` is in seconds. F, Q and B share the same enum;
  `lag` affects only original-coordinate dynamics.
- `make_initial_state(phic_0, omgc_0, lag, delta_lag_0, params,
  third_state_variance, state_coords)` returns `StateMoments<T, 3>`.
  The variance belongs to the selected third coordinate: `Var(x_s * delta_lag)`
  or `Var(delta_lag)`. Phase and crust frequency are conditioned on.
- `stationary_xsdlag_variance(params)` and `stationary_lag_variance(params)`
  supply those variances. Use the scaled variance directly in scaled coordinates
  to avoid unnecessary division/multiplication by small `x_s`.

Arithmetic remains generic over `T: RealField`. The tests cover correlated,
zero and rank-one noise, kernel limits, coordinate transformations, whitening
against dense moments, and derivatives in
`[tau, ratio, C11, C12, C22, measurement_scale]` coordinates.

These native physical builders are currently separate from the production
JAX/callback/FFI route. Moving physical construction across that boundary is a
future design discussion, explicitly deferred until after this cleanup. Do not
change scientific conventions or add a new production binding implicitly.

## Verification and benchmarks

From the repository root, run native tests with the FFI feature and this
checkout's Python interpreter (also used to locate JAX headers):

```bash
PYO3_PYTHON="$PWD/.venv/bin/python" cargo test --offline \
  --manifest-path rust_core/Cargo.toml --features ffi --lib
```

Build the current extension before Python tests; an old installed binary does
not verify changed Rust sources. Build instructions and the focused test commands
are in [benchmark/README.md](benchmark/README.md).

Production comparisons use `scripts/benchmark_full_likelihood.py`, including
synchronized JAX/callback/FFI likelihood, gradient and NUTS workloads. Shared
synthetic fixtures live in `scripts/whitening_benchmark.py`. Native timers remain
in `rust_core/examples/benchmark_whitening.rs` and `benchmark_solver_backends.rs`.
Their timings exclude Python/JAX integration and are labelled accordingly.
Historical performance notes live in [benchmark/HISTORY.md](benchmark/HISTORY.md).

Preserve dirty worktrees, the conditional initial-state convention and the
first-epoch rule: `x0/P0` apply at the first observation and E epochs have E-1
transitions. Keep numerical parity, implementation checks, timing observations
and scientific recovery evidence distinct.
