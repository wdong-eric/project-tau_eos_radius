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
import re
from collections.abc import Iterable, Sequence
from dataclasses import dataclass

import numpy as np

_OWNED_TIMING_LABELS = frozenset({"Offset", "F0", "F1"})
_HASH_RE = re.compile(r"^[0-9a-f]{64}$")


def _owned_array(value, *, dtype, ndim: int, name: str) -> np.ndarray:
    """Return a writable, contiguous NumPy copy owned by the dataset.

    Copying here prevents later mutation of a caller-owned array from changing
    the scientific contents (and therefore the fingerprint) of a constructed
    :class:`TimingDataset`.

    Examples
    --------
    >>> source = np.array([1, 2])
    >>> owned = _owned_array(source, dtype=np.float64, ndim=1, name="values")
    >>> source[0] = 99
    >>> owned.tolist()
    [1.0, 2.0]
    >>> owned.flags.c_contiguous and owned.flags.writeable
    True
    """
    array = np.array(value, dtype=dtype, copy=True, order="C")
    if array.ndim != ndim:
        raise ValueError(f"{name} must be {ndim}-dimensional")
    return array


def _string_array(value, *, name: str) -> np.ndarray:
    """Copy exact string identifiers into a one-dimensional NumPy array.

    Values are type-checked rather than coerced so that backend names, time
    scales, and other scientific identifiers cannot change silently.

    Examples
    --------
    Leading and trailing whitespace is preserved for the owning validation
    layer to interpret:

    >>> _string_array([" A", "B "], name="backend_flags").tolist()
    [' A', 'B ']
    """
    strings = []
    for item in value:
        if not isinstance(item, str):
            raise TypeError(f"{name} values must be strings, not {type(item).__name__}")
        strings.append(item)
    width = max((len(item) for item in strings), default=1)
    return _owned_array(strings, dtype=f"<U{max(width, 1)}", ndim=1, name=name)


def _row_id_array(value) -> np.ndarray:
    """Return the owned, read-only signed-integer row identity.

    The identifiers preserve the source-row mapping after chronological
    sorting.  They need not be in ascending order, but the
    :class:`TimingDataset` constructor later requires them to be unique and
    nonnegative.

    Examples
    --------
    >>> row_id = _row_id_array([2, 0, 1])
    >>> row_id.tolist(), row_id.dtype == np.dtype(np.int64)
    ([2, 0, 1], True)
    >>> row_id.flags.writeable
    False
    """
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
    """Validate and key-sort reproducibility metadata pairs.

    Sorting makes fingerprints independent of the caller's mapping order while
    retaining every key and value exactly.  With ``hash_values=True``, each
    value must be a lowercase SHA-256 digest.

    Examples
    --------
    >>> _canonical_pairs([("software", "1.2"), ("ephem", "DE440")], name="meta")
    (('ephem', 'DE440'), ('software', '1.2'))
    """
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
    """Encode a long-double scalar as a round-trippable decimal string.

    Examples
    --------
    >>> value = np.longdouble("58000.123456789012345")
    >>> bool(np.longdouble(_longdouble_text(value)) == value)
    True
    """
    return np.format_float_scientific(
        np.longdouble(value), unique=True, trim="k", exp_digits=2
    )


def _update_strings(digest, name: str, values: Iterable[str]) -> None:
    """Append a named, length-delimited string sequence to ``digest``.

    Length prefixes prevent different string partitions, such as ``("ab",
    "c")`` and ``("a", "bc")``, from sharing the same byte stream.  This
    helper mutates the supplied hash object and returns ``None``.
    """
    digest.update(name.encode("utf-8"))
    for value in values:
        encoded = value.encode("utf-8")
        digest.update(len(encoded).to_bytes(8, "little"))
        digest.update(encoded)


def _update_float64(digest, name: str, values) -> None:
    """Append a named array's shape and canonical little-endian floats."""
    array = np.ascontiguousarray(np.asarray(values, dtype="<f8"))
    digest.update(name.encode("utf-8"))
    digest.update(np.asarray(array.shape, dtype="<i8").tobytes())
    digest.update(array.tobytes())


def _update_int64(digest, name: str, values) -> None:
    """Append a named array's shape and canonical little-endian integers."""
    array = np.ascontiguousarray(np.asarray(values, dtype="<i8"))
    digest.update(name.encode("utf-8"))
    digest.update(np.asarray(array.shape, dtype="<i8").tobytes())
    digest.update(array.tobytes())


@dataclass(slots=True, eq=False)
class TimingDataset:
    """Fixed timing products with one verified row order and time origin.

    This is the canonical boundary between a one-shot timing-model evaluation
    and repeated likelihood calls.  Every row-aligned array is copied and
    checked against a common nonzero row count.  ``row_id`` preserves the
    original input-row identity, whereas array position follows nondecreasing
    ``state_time_s``.

    The two relative clocks intentionally serve different models:

    - ``ssb_toa_s`` indexes retained timing-design and Fourier-GP responses;
    - ``state_time_s`` indexes the physical neutron-star state, with its first
      value fixed to zero.

    Both clocks are relative to ``time_origin_mjd_tdb``.  The v1 contract also
    requires one constant positive ``omega_ref_rad_s`` and forbids the exact
    PINT labels ``Offset``, ``F0``, and ``F1`` among retained, freely
    marginalized timing columns, because those directions belong to the
    physical phase/spin/spin-down model.  ``removed_owned_labels`` records
    which of those labels the upstream adapter actually removed.

    Examples
    --------
    For an assembled in-memory dataset, the immediate scientific products and
    identity are available directly:

    .. code-block:: python

        dataset.n_rows                 # immediate row count
        dataset.reference_omega_rad_s  # fixed v1 angular frequency
        dataset.dataset_fingerprint    # current scientific-content identity

    Constructing the dataset from observational inputs and assembling a
    likelihood are separate adapter and runtime steps.
    """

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
        """Own and validate every scientific field at the dataset boundary.

        Validation covers exact string/integer identity, row alignment,
        finite values, positive uncertainties/frequencies/angular frequency,
        chronological state time, the unit sky vector, timing-column
        ownership, and reproducibility metadata.  Ordinary numerical arrays
        remain writable by ownership convention; ``row_id`` alone is made
        read-only because it is the persistent source-row identity.
        """
        if not isinstance(self.pulsar_name, str):
            raise TypeError("pulsar_name must be a string")
        if not self.pulsar_name.strip():
            raise ValueError("pulsar_name must be nonblank")

        arrays = {
            "residual_s": _owned_array(
                self.residual_s, dtype=np.float64, ndim=1, name="residual_s"
            ),
            "site_toa_mjd": _owned_array(
                self.site_toa_mjd, dtype=np.longdouble, ndim=1, name="site_toa_mjd"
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
                self.omega_ref_rad_s, dtype=np.float64, ndim=1, name="omega_ref_rad_s"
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
        """Return the common number of row-aligned timing observations."""
        return self.residual_s.size

    @property
    def reference_omega_rad_s(self) -> float:
        """Return the scalar angular frequency shared by all v1 rows."""
        return float(self.omega_ref_rad_s[0])

    @property
    def dataset_fingerprint(self) -> str:
        """Return a SHA-256 fingerprint of the current scientific content.

        The value is recomputed on access rather than cached.  Consequently,
        intentional mutation of an owned numerical array changes the returned
        fingerprint and therefore the identity used for run metadata and
        checkpoint compatibility.

        Examples
        --------
        The public result is always a lowercase hexadecimal SHA-256 digest:

        .. code-block:: python

            fingerprint = dataset.dataset_fingerprint  # schematic dataset
            len(fingerprint) == 64

        The expression above is immediate; no likelihood evaluation occurs.
        """
        return self._calculate_dataset_fingerprint()

    def _calculate_dataset_fingerprint(self) -> str:
        """Hash every scientific field that defines the dataset identity.

        Floating-point arrays use canonical little-endian 64-bit bytes, while
        site/origin MJDs use round-trippable decimal strings so that available
        ``longdouble`` precision is not discarded.
        """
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


__all__ = ["TimingDataset"]
