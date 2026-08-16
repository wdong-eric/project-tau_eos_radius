# Minimal single-pulsar noise modelling script with Discovery

import os, argparse
import numpy as np

import jax
import jax.random

import discovery as ds
import discovery.signals as signals
import discovery.likelihood as likelihood

import discovery.samplers.numpyro as ds_numpyro
import discovery.samplers.jaxns as ds_jaxns

# Parse command-line arguments
parser = argparse.ArgumentParser()
parser.add_argument("-dir", dest="dir", required=True, help="Directory containing pulsar .feather files")
parser.add_argument("-psrname", dest="psrname", required=True, help="Pulsar name (feather filename stem)")
parser.add_argument("--ns", action="store_true", help="Use nested sampling (jaxns) instead of NUTS (numpyro)")
args = parser.parse_args()

feather_dir = args.dir
psrname = args.psrname

# Load pulsar
fp = os.path.join(feather_dir, f"{psrname}.feather")
psr = ds.Pulsar.read_feather(fp)

# Fourier/FFT GP size based on maximum cadence (larger cadence_days => fewer components/knots)
max_cadence_days = 60
Tspan = signals.getspan(psr)
components = int(Tspan / (max_cadence_days * 86400.0))
knots = 2 * components + 1  # used by FFTInt models

# Build model components
model_components = []

# Data vector: residuals (numpy array)
model_components.append(psr.residuals)

# Timing model: GP over design matrix
tm = signals.makegp_timing(psr, svd=True)
model_components.append(tm)

# White noise: EFAC + (TN)EQUAD per backend (provide a noise dictionary to fix these)
model_components.append(signals.makenoise_measurement(psr, tnequad=True))

# ECORR (commented out for speed)
# model_components.append(signals.makegp_ecorr(psr))

# Red noise GP (achromatic), using FFT-covariance approximation
red_noise = signals.makegp_fftcov(psr, signals.powerlaw, components=knots, name="red_noise")
model_components.append(red_noise)

# DM GP (chromatic  freq^-2), using FFT-covariance DM helper
dm_gp = signals.makegp_fftcov_dm(psr, signals.powerlaw, components=knots, name="dm_gp")
model_components.append(dm_gp)

# Construct likelihood
model = likelihood.PulsarLikelihood(model_components)

# Collect parameters from each component (Discovery convention)
all_params = []
for comp in model_components:
    if hasattr(comp, "params"):
        all_params.extend(comp.params)

model.all_params = list(all_params)
model.logL.params = sorted(set(all_params))

print("Model parameters:")
for p in model.logL.params:
    print("  ", p)

# Choose sampler
if args.ns:
    # Nested sampling (for when you need the model evidence)
    nsmodel = ds_jaxns.makemodel(model.logL)
    sampler = ds_jaxns.makesampler_nested(
        nsmodel,
        max_samples=int(1e6),
        parameter_estimation=True)
else:
    # NUTS / HMC
    npmodel = ds_numpyro.makemodel_transformed(model.logL)
    sampler = ds_numpyro.makesampler_nuts(npmodel, num_warmup=512, num_samples=1024)

# Run sampler
key = jax.random.PRNGKey(np.random.randint(0, 2**32 - 1)) # random seed
sampler.run(key)

# Save outputs
outdir = os.path.join(feather_dir, "results")
os.makedirs(outdir, exist_ok=True)

save_base = os.path.join(outdir, psrname + "_basic" + ("_ns" if args.ns else ""))
print("Saving to:", save_base)

sampler.make_plots(save_name=save_base)
chain = sampler.to_df()
chain.to_pickle(save_base + ".pickle")
