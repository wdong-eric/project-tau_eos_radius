"""Owned, row-aligned timing products used by the inference runtime.

``TimingDataset`` is the boundary between one fixed timing-model evaluation and
sampling.  In particular, no PINT objects cross this boundary.  The two
relative time axes deliberately have different meanings: ``ssb_toa_s`` is the
unaveraged PINT pre-binary-delay-corrected row clock used by timing/GP
responses, while ``state_time_s`` is the full-delay-corrected pulse-emission
clock used by the physical state model.  Both are measured from
``time_origin_mjd_tdb``.  ``site_toa_mjd`` retains the timestamp as written in
the input TOA record, before PINT's observatory-clock and ``TIME`` corrections.
"""

from __future__ import annotations

import hashlib
import json
import re
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from pathlib import Path

import numpy as np

_OWNED_TIMING_LABELS = frozenset({"Offset", "F0", "F1"})
_FEATHER_KIND = "psrspin.TimingDataset"
_FEATHER_VERSION = 3
_HASH_RE = re.compile(r"^[0-9a-f]{64}$")


def _owned_array(value, *, dtype, ndim: int, name: str) -> np.ndarray:
    """Return a writable, contiguous NumPy copy owned by the dataset."""
    array = np.array(value, dtype=dtype, copy=True, order="C")
    if array.ndim != ndim:
        raise ValueError(f"{name} must be {ndim}-dimensional")
    return array


def _string_array(value, *, name: str) -> np.ndarray:
    strings = []
    for item in value:
        if not isinstance(item, str):
            raise TypeError(f"{name} values must be strings, not {type(item).__name__}")
        strings.append(item)
    width = max((len(item) for item in strings), default=1)
    return _owned_array(strings, dtype=f"<U{max(width, 1)}", ndim=1, name=name)


def _row_id_array(value) -> np.ndarray:
    """Return the owned, read-only integer row identity."""
    array = np.asarray(value)
    if array.ndim != 1:
        raise ValueError("row_id must be 1-dimensional")
    if array.dtype.kind not in "iu" or array.dtype.kind == "b":
        raise TypeError("row_id must contain integer values")
    if array.dtype.kind == "u" and array.size:
        if np.max(array) > np.iinfo(np.int64).max:
            raise ValueError("row_id values must fit in signed 64-bit integers")
    row_id = _owned_array(array, dtype=np.int64, ndim=1, name="row_id")
    row_id.flags.writeable = False
    return row_id


def _canonical_pairs(
    value: Iterable[Sequence[str]], *, name: str, hash_values: bool = False
) -> tuple[tuple[str, str], ...]:
    pairs_list = []
    for key, item in value:
        if not isinstance(key, str) or not isinstance(item, str):
            raise TypeError(f"{name} keys and values must be strings")
        pairs_list.append((key, item))
    pairs = tuple(pairs_list)
    if len({key for key, _ in pairs}) != len(pairs):
        raise ValueError(f"{name} keys must be unique")
    if any(not key.strip() for key, _ in pairs):
        raise ValueError(f"{name} keys must be nonblank")
    if hash_values and any(_HASH_RE.fullmatch(item) is None for _, item in pairs):
        raise ValueError(f"{name} values must be lowercase SHA-256 digests")
    return tuple(sorted(pairs))


def _longdouble_text(value: np.longdouble) -> str:
    return np.format_float_scientific(
        np.longdouble(value), unique=True, trim="k", exp_digits=2
    )


def _update_strings(digest, name: str, values: Iterable[str]) -> None:
    digest.update(name.encode("utf-8"))
    for value in values:
        encoded = value.encode("utf-8")
        digest.update(len(encoded).to_bytes(8, "little"))
        digest.update(encoded)


def _update_float64(digest, name: str, values) -> None:
    array = np.ascontiguousarray(np.asarray(values, dtype="<f8"))
    digest.update(name.encode("utf-8"))
    digest.update(np.asarray(array.shape, dtype="<i8").tobytes())
    digest.update(array.tobytes())


def _update_int64(digest, name: str, values) -> None:
    array = np.ascontiguousarray(np.asarray(values, dtype="<i8"))
    digest.update(name.encode("utf-8"))
    digest.update(np.asarray(array.shape, dtype="<i8").tobytes())
    digest.update(array.tobytes())


@dataclass(slots=True, eq=False)
class TimingDataset:
    """Fixed timing products with one verified row order and time origin."""

    pulsar_name: str
    residual_s: np.ndarray
    site_toa_mjd: np.ndarray
    site_time_scale: np.ndarray
    ssb_toa_s: np.ndarray
    state_time_s: np.ndarray
    time_origin_mjd_tdb: np.longdouble
    nominal_uncertainty_s: np.ndarray
    frequency_mhz: np.ndarray
    backend_flags: np.ndarray
    omega_ref_rad_s: np.ndarray
    sky_position_icrs: np.ndarray
    timing_design_matrix: np.ndarray
    timing_design_labels: tuple[str, ...]
    timing_design_units: tuple[str, ...]
    removed_owned_labels: tuple[str, ...]
    row_id: np.ndarray
    input_hashes: tuple[tuple[str, str], ...]
    software_versions: tuple[tuple[str, str], ...]
    provenance: tuple[tuple[str, str], ...]

    def __post_init__(self) -> None:
        if not isinstance(self.pulsar_name, str):
            raise TypeError("pulsar_name must be a string")
        if not self.pulsar_name.strip():
            raise ValueError("pulsar_name must be nonblank")

        arrays = {
            "residual_s": _owned_array(
                self.residual_s, dtype=np.float64, ndim=1, name="residual_s"
            ),
            "site_toa_mjd": _owned_array(
                self.site_toa_mjd,
                dtype=np.longdouble,
                ndim=1,
                name="site_toa_mjd",
            ),
            "site_time_scale": _string_array(
                self.site_time_scale, name="site_time_scale"
            ),
            "ssb_toa_s": _owned_array(
                self.ssb_toa_s, dtype=np.float64, ndim=1, name="ssb_toa_s"
            ),
            "state_time_s": _owned_array(
                self.state_time_s, dtype=np.float64, ndim=1, name="state_time_s"
            ),
            "nominal_uncertainty_s": _owned_array(
                self.nominal_uncertainty_s,
                dtype=np.float64,
                ndim=1,
                name="nominal_uncertainty_s",
            ),
            "frequency_mhz": _owned_array(
                self.frequency_mhz, dtype=np.float64, ndim=1, name="frequency_mhz"
            ),
            "backend_flags": _string_array(self.backend_flags, name="backend_flags"),
            "omega_ref_rad_s": _owned_array(
                self.omega_ref_rad_s,
                dtype=np.float64,
                ndim=1,
                name="omega_ref_rad_s",
            ),
            "row_id": _row_id_array(self.row_id),
        }
        for name, array in arrays.items():
            setattr(self, name, array)

        n_rows = self.residual_s.size
        if n_rows == 0:
            raise ValueError("TimingDataset must contain at least one row")
        for name, array in arrays.items():
            if array.size != n_rows:
                raise ValueError(
                    f"{name} has {array.size} rows; expected the common row "
                    f"count {n_rows}"
                )

        finite_names = (
            "residual_s",
            "site_toa_mjd",
            "ssb_toa_s",
            "state_time_s",
            "nominal_uncertainty_s",
            "frequency_mhz",
            "omega_ref_rad_s",
        )
        for name in finite_names:
            if not np.all(np.isfinite(getattr(self, name))):
                raise ValueError(f"{name} must be finite")
        for name in ("nominal_uncertainty_s", "frequency_mhz", "omega_ref_rad_s"):
            if np.any(getattr(self, name) <= 0.0):
                raise ValueError(f"{name} must be positive")
        if not np.array_equal(
            self.omega_ref_rad_s,
            np.full(n_rows, self.omega_ref_rad_s[0], dtype=np.float64),
        ):
            raise ValueError(
                "omega_ref_rad_s must be constant for the v1 fixed-F0 convention"
            )
        if any(not item.strip() for item in self.site_time_scale):
            raise ValueError("site_time_scale values must be nonblank")
        if any(not item.strip() for item in self.backend_flags):
            raise ValueError("backend_flags values must be nonblank")
        if np.any(np.diff(self.state_time_s) < 0.0):
            raise ValueError("state_time_s must be chronologically nondecreasing")
        if self.state_time_s[0] != 0.0:
            raise ValueError(
                "state_time_s must use the first state time as zero origin"
            )
        if np.any(self.row_id < 0) or np.unique(self.row_id).size != n_rows:
            raise ValueError("row_id must contain unique nonnegative indices")

        origin = np.longdouble(self.time_origin_mjd_tdb)
        if not np.isfinite(origin):
            raise ValueError("time_origin_mjd_tdb must be finite")
        self.time_origin_mjd_tdb = origin

        position = _owned_array(
            self.sky_position_icrs,
            dtype=np.float64,
            ndim=1,
            name="sky_position_icrs",
        )
        if position.shape != (3,) or not np.all(np.isfinite(position)):
            raise ValueError("sky_position_icrs must be a finite length-3 vector")
        if not np.isclose(np.linalg.norm(position), 1.0, rtol=1.0e-10, atol=1.0e-12):
            raise ValueError("sky_position_icrs must be a unit vector")
        self.sky_position_icrs = position

        design = _owned_array(
            self.timing_design_matrix,
            dtype=np.float64,
            ndim=2,
            name="timing_design_matrix",
        )
        if design.shape[0] != n_rows:
            raise ValueError("timing_design_matrix row count must match TimingDataset")
        if not np.all(np.isfinite(design)):
            raise ValueError("timing_design_matrix must be finite")
        self.timing_design_matrix = design

        labels = tuple(self.timing_design_labels)
        units = tuple(self.timing_design_units)
        removed = tuple(self.removed_owned_labels)
        for name, values in (
            ("timing_design_labels", labels),
            ("timing_design_units", units),
            ("removed_owned_labels", removed),
        ):
            if any(not isinstance(item, str) for item in values):
                raise TypeError(f"{name} values must be strings")
        if design.shape[1] != len(labels) or len(labels) != len(units):
            raise ValueError(
                "timing design matrix columns, labels, and units must have "
                "equal lengths"
            )
        if len(set(labels)) != len(labels):
            raise ValueError("timing_design_labels must be unique")
        if any(not label.strip() for label in labels):
            raise ValueError("timing_design_labels must be nonblank")
        if any(not unit.strip() for unit in units):
            raise ValueError("timing_design_units must be explicit and nonblank")
        retained_owned = _OWNED_TIMING_LABELS.intersection(labels)
        if retained_owned:
            raise ValueError(
                "retained PINT design labels duplicate physical-model ownership: "
                + ", ".join(sorted(retained_owned))
            )
        if len(set(removed)) != len(removed) or not set(removed).issubset(
            _OWNED_TIMING_LABELS
        ):
            raise ValueError(
                "removed_owned_labels must be unique exact Offset/F0/F1 labels"
            )
        self.timing_design_labels = labels
        self.timing_design_units = units
        self.removed_owned_labels = removed

        input_hashes = _canonical_pairs(
            self.input_hashes, name="input_hashes", hash_values=True
        )
        software_versions = _canonical_pairs(
            self.software_versions, name="software_versions"
        )
        provenance = _canonical_pairs(self.provenance, name="provenance")
        self.input_hashes = input_hashes
        self.software_versions = software_versions
        self.provenance = provenance

    @property
    def n_rows(self) -> int:
        return self.residual_s.size

    @property
    def reference_omega_rad_s(self) -> float:
        return float(self.omega_ref_rad_s[0])

    @property
    def dataset_fingerprint(self) -> str:
        """Fingerprint the dataset's current scientific content."""
        return self._calculate_dataset_fingerprint()

    def _calculate_dataset_fingerprint(self) -> str:
        """Fingerprint every scientific field persisted by the Feather format."""
        digest = hashlib.sha256()
        _update_strings(digest, "pulsar_name", (self.pulsar_name,))
        _update_strings(
            digest,
            "time_origin_mjd_tdb",
            (_longdouble_text(self.time_origin_mjd_tdb),),
        )
        _update_float64(digest, "residual_s", self.residual_s)
        _update_strings(
            digest,
            "site_toa_mjd",
            (_longdouble_text(value) for value in self.site_toa_mjd),
        )
        _update_strings(digest, "site_time_scale", self.site_time_scale)
        _update_float64(digest, "ssb_toa_s", self.ssb_toa_s)
        _update_float64(digest, "state_time_s", self.state_time_s)
        _update_float64(digest, "nominal_uncertainty_s", self.nominal_uncertainty_s)
        _update_float64(digest, "frequency_mhz", self.frequency_mhz)
        _update_strings(digest, "backend_flags", self.backend_flags)
        _update_float64(digest, "omega_ref_rad_s", self.omega_ref_rad_s)
        _update_float64(digest, "sky_position_icrs", self.sky_position_icrs)
        _update_float64(digest, "timing_design_matrix", self.timing_design_matrix)
        _update_strings(digest, "timing_design_labels", self.timing_design_labels)
        _update_strings(digest, "timing_design_units", self.timing_design_units)
        _update_strings(digest, "removed_owned_labels", self.removed_owned_labels)
        _update_int64(digest, "row_id", self.row_id)
        for name, pairs in (
            ("input_hashes", self.input_hashes),
            ("software_versions", self.software_versions),
            ("provenance", self.provenance),
        ):
            _update_strings(digest, name, (f"{key}\0{value}" for key, value in pairs))
        return digest.hexdigest()

    def to_feather(self, path: str | Path) -> None:
        """Write the versioned psrspin Feather format."""
        write_timing_dataset_feather(self, path)

    @classmethod
    def from_feather(cls, path: str | Path) -> TimingDataset:
        """Read only the versioned psrspin Feather format."""
        return read_timing_dataset_feather(path)


def _feather_metadata(dataset: TimingDataset) -> dict[str, object]:
    return {
        "kind": _FEATHER_KIND,
        "version": _FEATHER_VERSION,
        "pulsar_name": dataset.pulsar_name,
        "time_origin_mjd_tdb": _longdouble_text(dataset.time_origin_mjd_tdb),
        "sky_position_icrs": dataset.sky_position_icrs.tolist(),
        "timing_design_labels": list(dataset.timing_design_labels),
        "timing_design_units": list(dataset.timing_design_units),
        "removed_owned_labels": list(dataset.removed_owned_labels),
        "input_hashes": [list(pair) for pair in dataset.input_hashes],
        "software_versions": [list(pair) for pair in dataset.software_versions],
        "provenance": [list(pair) for pair in dataset.provenance],
        "dataset_fingerprint": dataset.dataset_fingerprint,
    }


def write_timing_dataset_feather(dataset: TimingDataset, path: str | Path) -> None:
    """Write ``dataset`` without downcasting high-precision site/origin MJDs."""
    try:
        import pyarrow as pa
        from pyarrow import feather
    except ModuleNotFoundError as exc:  # pragma: no cover - dependency error path
        raise ModuleNotFoundError(
            "pyarrow is required for the versioned TimingDataset Feather format"
        ) from exc

    columns = {
        "residual_s": pa.array(dataset.residual_s),
        "site_toa_mjd_decimal": pa.array(
            [_longdouble_text(value) for value in dataset.site_toa_mjd]
        ),
        "site_time_scale": pa.array(dataset.site_time_scale.tolist()),
        "ssb_toa_s": pa.array(dataset.ssb_toa_s),
        "state_time_s": pa.array(dataset.state_time_s),
        "nominal_uncertainty_s": pa.array(dataset.nominal_uncertainty_s),
        "frequency_mhz": pa.array(dataset.frequency_mhz),
        "backend_flags": pa.array(dataset.backend_flags.tolist()),
        "omega_ref_rad_s": pa.array(dataset.omega_ref_rad_s),
        "row_id": pa.array(dataset.row_id),
    }
    for column, values in enumerate(dataset.timing_design_matrix.T):
        columns[f"timing_design_{column:06d}"] = pa.array(values)

    table = pa.table(columns)
    metadata = dict(table.schema.metadata or {})
    metadata[b"psrspin_timing_dataset"] = json.dumps(
        _feather_metadata(dataset), sort_keys=True, separators=(",", ":")
    ).encode("utf-8")
    feather.write_feather(table.replace_schema_metadata(metadata), Path(path))


def read_timing_dataset_feather(path: str | Path) -> TimingDataset:
    """Read a versioned psrspin cache and reject other Feather formats."""
    try:
        from pyarrow import feather
    except ModuleNotFoundError as exc:  # pragma: no cover - dependency error path
        raise ModuleNotFoundError(
            "pyarrow is required for the versioned TimingDataset Feather format"
        ) from exc

    table = feather.read_table(Path(path))
    encoded = (table.schema.metadata or {}).get(b"psrspin_timing_dataset")
    if encoded is None:
        raise ValueError(
            "not a versioned psrspin TimingDataset Feather file; other Feather "
            "formats lack the required identity, time axes, units, and fingerprint"
        )
    try:
        metadata = json.loads(encoded)
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise ValueError("invalid psrspin TimingDataset Feather metadata") from exc
    if (
        metadata.get("kind") != _FEATHER_KIND
        or metadata.get("version") != _FEATHER_VERSION
    ):
        raise ValueError("unsupported psrspin TimingDataset Feather kind or version")

    n_design = len(metadata.get("timing_design_labels", ()))
    base_columns = {
        "residual_s",
        "site_toa_mjd_decimal",
        "site_time_scale",
        "ssb_toa_s",
        "state_time_s",
        "nominal_uncertainty_s",
        "frequency_mhz",
        "backend_flags",
        "omega_ref_rad_s",
        "row_id",
    }
    expected_columns = base_columns | {
        f"timing_design_{column:06d}" for column in range(n_design)
    }
    if set(table.column_names) != expected_columns:
        raise ValueError(
            "versioned TimingDataset Feather columns do not match metadata"
        )

    def numeric(name: str, dtype) -> np.ndarray:
        return np.asarray(table[name].combine_chunks().to_numpy(), dtype=dtype)

    def strings(name: str) -> list[str]:
        values = table[name].to_pylist()
        if any(not isinstance(item, str) for item in values):
            raise ValueError(
                f"versioned TimingDataset column {name} must contain strings"
            )
        return values

    n_rows = table.num_rows
    if n_design:
        design = np.column_stack(
            [
                numeric(f"timing_design_{column:06d}", np.float64)
                for column in range(n_design)
            ]
        )
    else:
        design = np.empty((n_rows, 0), dtype=np.float64)

    persisted_fingerprint = metadata.get("dataset_fingerprint")
    if (
        not isinstance(persisted_fingerprint, str)
        or _HASH_RE.fullmatch(persisted_fingerprint) is None
    ):
        raise ValueError(
            "versioned TimingDataset dataset_fingerprint must be a lowercase "
            "SHA-256 digest"
        )

    dataset = TimingDataset(
        pulsar_name=metadata["pulsar_name"],
        residual_s=numeric("residual_s", np.float64),
        site_toa_mjd=np.asarray(
            [np.longdouble(item) for item in strings("site_toa_mjd_decimal")],
            dtype=np.longdouble,
        ),
        site_time_scale=strings("site_time_scale"),
        ssb_toa_s=numeric("ssb_toa_s", np.float64),
        state_time_s=numeric("state_time_s", np.float64),
        time_origin_mjd_tdb=np.longdouble(metadata["time_origin_mjd_tdb"]),
        nominal_uncertainty_s=numeric("nominal_uncertainty_s", np.float64),
        frequency_mhz=numeric("frequency_mhz", np.float64),
        backend_flags=strings("backend_flags"),
        omega_ref_rad_s=numeric("omega_ref_rad_s", np.float64),
        sky_position_icrs=metadata["sky_position_icrs"],
        timing_design_matrix=design,
        timing_design_labels=tuple(metadata["timing_design_labels"]),
        timing_design_units=tuple(metadata["timing_design_units"]),
        removed_owned_labels=tuple(metadata["removed_owned_labels"]),
        row_id=np.asarray(table["row_id"].combine_chunks().to_numpy()),
        input_hashes=tuple(tuple(pair) for pair in metadata["input_hashes"]),
        software_versions=tuple(tuple(pair) for pair in metadata["software_versions"]),
        provenance=tuple(tuple(pair) for pair in metadata["provenance"]),
    )
    if dataset.dataset_fingerprint != persisted_fingerprint:
        raise ValueError(
            "persisted dataset_fingerprint does not match reconstructed TimingDataset"
        )
    return dataset


__all__ = [
    "TimingDataset",
    "read_timing_dataset_feather",
    "write_timing_dataset_feather",
]
