# psrspin

State-space Pulsar INference (SPIN) with PINT and Discovery.

The canonical runtime exposes five top-level products: configuration, timing
dataset, hybrid likelihood, parameter registry, and NumPyro model. The hybrid
likelihood owns the public `TimingObservationModel` together with its linear
and physical models.

Run the versioned command-line interface with `uv run psrspin --help`.
