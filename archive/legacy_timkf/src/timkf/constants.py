"""Package-level constants."""

# Time unit conversion used by pulsar data loaders.
SECONDS_PER_DAY = 86400.0

K_DM = 4.148808e3  # MHz^2 cm^3 pc^-1 s

# Placeholder variance for padded (invalid) channels in padded sampler tensors.
# These channels are inert via H=0 and y=0, so this value contributes only
# a parameter-independent constant to the likelihood while keeping S symmetric positive definite (SPD).
PADDED_R_DIAG = 1.0
OBS_KIND_PHASE_ID = 0
OBS_KIND_DM_ID = 1
OBS_KIND_TIMING_ID = 2

DEFAULT_RAW_SYSTEM_TAG = "UNKNOWN"
DEFAULT_SYSTEM_TAG = "GLOBAL"
# Ordered list of tim-file flag names; early returned flags take precedence
DEFAULT_SYSTEM_TAG_FLAGS: tuple[str, ...] = ("group", "f")
WIDEBAND_SYSTEM_TAG_FLAGS: tuple[str, ...] = ("f", "group")
# DM measurement flags for wideband data
WIDEBAND_DM_FLAG = ("pp_dm", "pp_dme")
# Regular expression pattern for matching DMX
DMX_PARAM_RE_MATCH = r"^(DMX|DMXR1|DMXR2)_(\d{4})$"

# Default gap threshold for segmenting pulsar time series data for multi-channel DM estimation.
DEFAULT_GAP_THRESHOLD_SEC = 1.0

# scale parameters for omgc_0 and omgc_dot (improves NUTS geometry)
Z_OMGC0 = 1e-9
Z_OMGC_DOT = 1e-18
