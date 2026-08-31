# psrspin

State-space Pulsar INference (SPIN) with PINT and Discovery.

The canonical runtime exposes five top-level products: configuration, timing
dataset, hybrid model, parameter registry, and NumPyro model. The hybrid model
owns the public `TimingObservationModel` together with its linear design and
physical models, and exposes the normalized log likelihood used by inference.

Run the versioned command-line interface with `uv run psrspin --help`.
