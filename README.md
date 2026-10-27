# psrspin

State-space Pulsar INference (SPIN) with Enterprise, PINT/Tempo2, and Discovery.

The canonical runtime holds four top-level products: configuration, prepared
`SpinPulsar`, hybrid model, and parameter registry. Execution uses the registry
to construct the selected NumPyro or JAXNS model. The hybrid model owns the
public `TimingObservationModel` together with its linear design and physical
models, and exposes the log likelihood used by inference.

Run the versioned command-line interface with `uv run psrspin --help`.

Start with [configs/psrspin.example.toml](configs/psrspin.example.toml), replacing
its input paths and pulsar-specific parameter names and timing covariance.
Run configurations use schema v3 and accept direct par/tim or prepared Feather
input. Use Feather for production on OzSTAR; see the
[input and migration guide](src/psrspin/ARCHITECTURE.md#input-configuration-and-migration).

## [submit on OzSTAR](scripts/submit_ozstar.py)
[Slurm options] psrspin run CONFIG.toml [PSRSPIN_ARGS...]

[Slurm options] script SCRIPT.py [SCRIPT_ARGS...]
-----
Example:
```bash
uv run python scripts/submit_ozstar.py --image containers/timing_env-96ed07b66df2.sif --bind "/fred/oz022/wdong/data/:/fred/oz022/wdong/data/" --time 48:00:00 --cpus-per-task 2 --parallel-cpu-chains --mem 3G --job-name="J0740+6620-nuts-parallel" psrspin run configs/reals/J0740+6620.toml
```
