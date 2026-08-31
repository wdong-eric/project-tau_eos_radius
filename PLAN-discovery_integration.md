# Single-pulsar `psrspin`–Discovery integration

> **Historical plan.** The `HybridLikelihood` boundary described below was
> superseded on 2026-09-01 by `psrspin.hybrid.HybridModel`, which owns likelihood
> evaluation and residual simulation. The original plan is retained here as
> implementation history.

## Summary

Retain only the project-specific physics and numerics in `psrspin`: the physical two-component model, Kalman innovation whitening, a physical 1C null model, simulation, and an independent dense covariance oracle. Delegate conventional timing, white-noise definitions, ECORR masks, Fourier design matrices, PSDs, and coefficient-space GP algebra to PINT and Discovery.

The existing [kfgp.tex](/Users/Eric.Dong/Downloads/project-tau_eos_radius/docs/kfgp/kfgp.tex:233) cannot be used literally yet: its Gaussian determinant signs, whitening notation, phase/time sign, and state convention must first be reconciled with the implementation. Preserve the original and record the agreed implementation contract in `kfgp-copy.tex`; back-port manuscript changes only after scientific sign-off.

Canonical flow:

```text
PINT residual/design data
  + Discovery EFAC/EQUAD/ECORR definitions
  + psrspin physical 2C mean and covariance
      -> one KF scan: z = We, T_tilde = W T, log|C_KF|
      -> Discovery coefficient-space Woodbury
      -> fully normalized log likelihood
```

## Ownership and interfaces

| Responsibility | Canonical owner | Action |
|---|---|---|
| `.par/.tim`, reference residuals, timing derivatives | PINT | Replace production libstempo preprocessing |
| Standard component factories | Discovery | Use through one validation adapter |
| 2C/1C physical dynamics and parameters | `psrspin` | Retain and simplify |
| EFAC/EQUAD/ECORR definitions | Discovery | Evaluate through Discovery; assemble all into KF \(R_i\) blocks |
| Kalman whitening and dense physical covariance | `psrspin` | Retain as production path plus oracle |
| Fourier, DM, chromatic and achromatic GP design matrices/PSDs | Discovery | Remove local equivalents |
| Priors, NumPyro NUTS and jaxns evidence | Strict `psrspin` registry | Retain because Discovery’s regex/uniform-prior layer cannot express the required physical and proper timing priors |

Introduce three public contracts:

- `PreparedTimingData`: construction-validated, repository-owned residuals in seconds in one canonical array order; unaveraged `ssb_toa_s` after PINT's standard pre-binary delays (including configured dispersion terms) for timing/GP design-matrix rows; full-delay `state_time_s` for pulse-emission/physical evolution; nominal uncertainties, frequencies, backend flags, PINT design matrix with labels and units, and one scalar fixed-`F0` reference spin frequency. Observational runs construct it from `.par/.tim`; synthetic work constructs it directly and supplies it to `assemble_runtime`.

- `ParameterRegistry`: assembled from the selected physical model and Discovery components. Every parameter has exactly one owner and one explicit prior or fixed value; missing and unknown entries are errors.

- `HybridLikelihood`: a JAX-float64 callable returning one fully normalized scalar log likelihood. `PreparedKFInputs` remains an internal numerical carrier rather than another public abstraction.

## Implementation changes

1. **Lock the scientific contract**

   - Use the exact reduced state
     \[
     x=(\delta\phi_c,\delta\Omega_c,\delta\Omega_s)
     \]
     implemented in [two_component.py](/Users/Eric.Dong/Downloads/project-tau_eos_radius/src/psrspin/statespace/models/two_component.py). Remove `delta_phis_0` from production parameters.
   - Sample `delta_lag_0` and set
     \[
     \delta\Omega_{s,0}
     =\delta\Omega_{c,0}-\mathrm{lag}+\delta\mathrm{lag}_0.
     \]
   - Condition the stochastic process at the first retained observation block's pulse-emission/state time: sampled initial mean, \(P_0=0\), no subtraction of the first measured residual, and every TOA included in the likelihood.
   - Keep internal phase units, but use PINT's fixed-`F0` residual convention in v1 and expose seconds through
     \[
     H_{ij}=(-1/\Omega_{\rm ref},0,0),
     \qquad \Omega_{\rm ref}=2\pi F_0.
     \]
     Correct the manuscript’s opposite sign and replace \(L_S^{-1/2}\) with the actual triangular solve \(L_S^{-1}\).
   - Implement the physical 1C null through the same state-space interface; its \(Q=0\) limit replaces the separate WTN wrapper.

2. **Build timing and measurement inputs**

   - Add a PINT adapter that evaluates one fixed timing solution and labeled linear design matrix. Sampling never calls PINT.
   - Remove the 2C-owned offset/F0/F1 columns before any normalization or SVD. Retain other astrometric, binary, jump, DM/DMX, and higher-spin columns only with explicit proper zero-mean Gaussian priors bound to their original PINT labels and units. PINT's fitter design-matrix sign cancels in the marginalized covariance; any future nonzero prior mean must handle that sign explicitly.
   - Use Discovery’s diagonal noise factory with the explicit T2EQUAD convention, \(N_j={\rm EFAC}_b^2(\sigma_j^2+{\rm EQUAD}_b^2)\), and its `enterprise=False` ECORR support-matrix/covariance factory, including singleton epochs, for backend selection and amplitudes. Lock both choices in adapter tests and document them in the runtime architecture.
   - Construct each KF measurement block as
     \[
     R_i=\operatorname{diag}(N_i)
       +U_{{\rm ECORR},i}\Phi_{\rm ECORR}U_{{\rm ECORR},i}^{T}.
     \]
     This replaces the current asymmetric-prone jitter construction while retaining generic padded block updates.
   - Derive blocks as connected components of the union of Discovery’s global-epoch and backend-specific ECORR-support relations. Use the fixed nominal-uncertainty-weighted mean `state_time_s` for each KF block, retain unaveraged `ssb_toa_s` for timing/GP response rows, and record each block’s maximum span on both model time axes.
   - Support scalar TOA residuals only in v1. Archive direct wideband `pp_dm/pp_dme`, local DM RW/OU states, and phase-plus-DM observation rows.

3. **Integrate Discovery without a fork**

   - Pin the Git dependency explicitly to `e981c0c607f6d8563e8801f3ccf83cb14e557d12`.
   - Use Discovery for Fourier power-law, DM, chromatic, optional achromatic robustness, and coefficient covariance construction.
   - Treat proper timing uncertainty as another marginalized linear-Gaussian term \(M_{\rm extra}\Lambda_\beta M_{\rm extra}^T\); do not use Discovery’s \(10^{40}\) timing approximation.
   - Let \(\Psi=(\Psi_{\rm DM},\Psi_{\rm chrom},\Psi_{\rm ach})\) and \(T=(\Psi,M)\) in the canonical coefficient order. In one outer likelihood call, evaluate \(T\), run the existing [innovation-whitening scan](/Users/Eric.Dong/Downloads/project-tau_eos_radius/src/psrspin/statespace/filtering/_kalman_core.py) once, and obtain \((z,\widetilde T=W T,\log|C_{\rm KF}|)\).
   - Feed `z` and the whitened design matrix `T_tilde` through private adapter entries to Discovery’s verified [`WoodburyKernel_varFP`](https://github.com/nanograv/discovery/blob/e981c0c607f6d8563e8801f3ccf83cb14e557d12/src/discovery/matrix.py#L1070-L1102), then add
     \[
     -\tfrac12\log|C_{\rm KF}|-\tfrac{n}{2}\log(2\pi).
     \]
     Private adapter entries must never appear in the public parameter registry.
   - Keep imports isolated behind the adapter. Do not fork Discovery; later propose a documented upstream whitening interface without blocking v1.
   - Accept Discovery's transient dense \(N\times K\) ECORR support matrix during one-shot preprocessing in v1; compress and discard it before inference so retained sampling storage remains linear. Record this exception and benchmark it. If it becomes limiting, compare a compact replacement against Discovery, using the archived [`assign_epoch_ids_gap`](/Users/Eric.Dong/Downloads/project-tau_eos_radius/archive/legacy_timkf/src/timkf/pipeline/toa_proproc/narrowband.py) only as an existing algorithmic reference rather than silently changing epoch semantics.

4. **Replace the runtime and archive legacy paths**

   - Add one versioned Pydantic/TOML run schema and a `psrspin run CONFIG.toml` entry point. CLI overrides are operational only; scientific settings live in the resolved configuration saved with each run.
   - Use exact likelihood-coordinate parameter names with explicit fixed, uniform, or log-uniform declarations; do not retain legacy aliases or latent transforms. The labeled Gaussian timing prior remains analytically marginalized rather than sampled.
   - Allow zero Fourier/timing coefficients so the same runtime also covers a pure-KF 1C or 2C run.
   - Use the same normalized likelihood and registry for NumPyro NUTS and local jaxns evidence.
   - Preserve ArviZ output, resolved configuration, top-level input snapshots, sampler diagnostics, and evidence metadata. Treat each output directory as one trusted run workspace instead of maintaining a second fingerprint/resume protocol around the sampler.
   - After parity gates pass, move superseded paths into `archive/legacy_timkf/` with a replacement map and no runtime compatibility shims. Milestone 4 archives the INI/CLI/prior factories, old run/population/Slurm wrappers, WTN wrapper, mpmath backend, and their tests. Milestone 5A archives the remaining libstempo, four-/five-state, NumPy-backend, local-GP, old observation-builder, DM-state diagnostic, notebook, benchmark, and container island after replacing its scientific coverage. Active nonproduction checks live explicitly under `psrspin.reference`; active synthetic data use `simulate_hybrid_residuals` with the same three-state dynamics and Discovery components as inference.
   - Retain a small independent NumPy/SciPy reference based on continuous-time matrix exponentials/Van Loan covariance construction, avoiding a second copy of the production closed-form JAX formulas.

## Milestone 5B — physical recovery, performance, and model discrimination

Execute the following stages in order.

Questions intentionally postponed until the first integration pass is complete
are tracked in [DEFERRED-first_pass_questions.md](DEFERRED-first_pass_questions.md).
They are not additional acceptance gates unless explicitly promoted into this
plan.

1. **Physical-parameter recovery**

   - Start with a deterministic two-component relaxation: inject nonzero `delta_lag_0`, use an irregular baseline covering both \(t\ll\tau\) and several \(\tau\), and sample `tau`, `delta_lag_0`, and the phase/spin initial conditions while stochastic torque and Fourier GPs are disabled.
   - Keep equilibrium `lag` fixed: scalar crust-phase data are exactly invariant to it, so changing it only translates the hidden superfluid-frequency coordinate. Lock this contract with a residual-and-likelihood invariance test rather than claiming recovery. Also keep `ratio` fixed in the deterministic \(Q_{\xi\mathrm{tot}}=0\) gate, where the crust mean identifies only \(x_{\rm s}\,\delta\mathrm{lag}_0\); test that invariance explicitly. Release `delta_omgc_dot` in paired longer-baseline fits that first fix `tau` and then free it as an explicit spin-down--relaxation degeneracy experiment.
   - Add nonzero `Q_xitot` in paired fits with `ratio` fixed and free while keeping an interior `p_xic` fixed. Sample `delta_omgc_dot` and report whether the stochastic covariance breaks the deterministic `ratio`--`delta_lag_0` ridge or leaves strong finite-data correlations. Then release `Q_xitot`, followed by `p_xic`, and include the exact `p_xic=0` unidentifiable boundary as a stress test. Repeat over several process-noise realizations rather than relying on one injection, and report the derived coordinates \(A_{\rm lag}=x_{\rm s}\delta\mathrm{lag}_0\), \(\kappa_1=p_{\xi\mathrm{c}}(1+\mathrm{ratio})-1\), and \(\kappa_2=p_{\xi\mathrm{c}}\mathrm{ratio}^2+(1-p_{\xi\mathrm{c}})\) alongside native-parameter recovery and correlations.
   - Finally add Discovery EFAC/EQUAD/ECORR and DM/achromatic GP terms, testing whether nuisance processes broaden or bias the physical posterior.
   - Keep one small deterministic recovery case in the opt-in test suite. Run the higher-dimensional, multi-seed experiments as reproducible scientific studies rather than per-commit tests.
   - Require predeclared recovery intervals, finite log probabilities, no material NUTS divergences, acceptable ESS/\(\hat R\), and a bounded jaxns consistency/evidence case using the same registry and likelihood.

   **First-pass status (2026-08-17): complete.** The deterministic structural and
   four-chain recovery gates pass, and the ten completed paired-study runs are
   preserved under `results-physical-recovery/5b1b/`. Universal calibration of
   `tau` information is explicitly deferred to
   [DEFERRED-first_pass_questions.md](DEFERRED-first_pass_questions.md).

2. **Performance and memory validation**

   - Extend the canonical benchmark across TOA count, measurement-block size, and Fourier-coefficient count, recording cold compilation, warm likelihood, warm value/gradient, compiled memory, and device metadata.
   - Measure Discovery's one-shot dense ECORR preprocessing peak separately from retained sampling memory.
   - Verify structurally and empirically that production performs one KF scan, never materializes \(W\), and does not allocate an \(N_{\rm TOA}^2\) covariance during inference.
   - Make performance claims only for measured hardware/configurations and save machine-readable benchmark artifacts.

   **First-pass status (2026-08-17): complete on the recorded Apple M3 Pro CPU
   configuration.** The seven-case artifact is
   [`benchmark/results/canonical-hybrid-BatBook-Pro-arm64-20260817.json`](benchmark/results/canonical-hybrid-BatBook-Pro-arm64-20260817.json).
   Every primal likelihood used one KF scan, and neither the primal nor the
   evaluated likelihood/value-and-gradient trace contained an exact
   \(N_{\rm TOA}\)-by-\(N_{\rm TOA}\) or flattened \(N_{\rm TOA}^2\) array.
   Retained runtime storage and warm execution scaled approximately linearly
   over the measured TOA sweep; the separately measured transient Discovery
   ECORR support matrix showed its documented quadratic scaling.

3. **Physical 1C-versus-2C model discrimination**

   - Inject detectable two-component relaxations and verify that the evidence favours 2C under declared priors.
   - Inject genuine one-component data and verify that the pipeline does not spuriously favour 2C.
   - Map the cadence, baseline, process-noise, and GP regimes in which `tau` becomes weakly identified or unidentifiable.

**Optional selected-point trajectory diagnostics.** These are not required to validate the likelihood or complete Milestone 5B. Add them only if posterior-predictive checks or physical interpretation need a time-domain decomposition of the inferred relaxation. Because the Discovery coefficients are analytically marginalized, a correct diagnostic must condition the physical states and latent linear coefficients jointly at a posterior median, MAP point, or a small set of selected draws; do not smooth at every likelihood evaluation or subtract an arbitrary GP curve before filtering.

## Verification and acceptance

- Prove the three-state \(F,Q,B\), dense covariance, and likelihood equal the retained marginal of the four-state implementation over irregular and small/large \(\Delta t/\tau\).
- Test the seconds/radians sign convention with forward injection and recovery.
- Verify `delta_lag_0=0` reproduces equilibrium initialization and nonzero values reproduce the analytic transient mean.
- Compare every Discovery-derived \(R_i\) against the flat covariance \(N+U_{\rm ECORR}\Phi U_{\rm ECORR}^T\), including mixed backends, singleton epochs, padding, symmetry, and positive definiteness.
- Compare the production likelihood and gradients against an independently materialized
  \[
  C=C_{\rm 2C}+R+\Psi\Phi\Psi^T+M\Lambda_\beta M^T.
  \]
  Require log-likelihood agreement at `rtol=atol=1e-8` and physical/linear-component gradients at `rtol=atol=1e-5`.
- Add hard failures for invalid positional permutations or coverage, missing units, unknown parameters, incomplete prior coverage, non-SPD timing priors, duplicated ownership, and retained offset/F0/F1 timing columns.
- Add deterministic NUTS and jaxns synthetic smoke/recovery tests using the same likelihood, plus the pinned Discovery test suite.
- Benchmark that production performs one KF scan, never materializes \(W\) or an \(N_{\rm TOA}^2\) covariance during inference, and allocates only observation/response arrays plus coefficient-space matrices after the documented one-shot dense Discovery ECORR preprocessing exception.
- Preserve the dirty staged and untracked user work throughout migration; archive or replace it only after its behavior is covered by the new tests.

## Assumptions

- V1 is single-pulsar, fixed-PINT-linearization, JAX/x64, and timing-residual-only.
- JAX/x64 is the only runtime numerical backend. NumPy/SciPy is retained only in independent reference calculations, never as a selectable model mode.
- V1 uses PINT's fixed-`F0` seconds convention, Discovery T2EQUAD, and singleton-inclusive `enterprise=False` ECORR.
- ECORR uses the selected epoch-block \(R_i\) convention; sub-epoch physical evolution is intentionally represented by one fixed pulse-emission/state time, while timing/GP response rows retain their unaveraged SSB TOAs. The runtime logs the resulting block dimensions and maximum spans.
- Discovery DM GP is the only stochastic DM owner; no local Markov DM state.
- Additional achromatic GP components are explicitly named robustness hypotheses, not automatically interpreted as intrinsic red noise or a GWB.
- Cross-pulsar PTA/GWB support and per-posterior-draw latent smoothing are deferred; trajectory reconstruction is post-processing at selected parameter points.
