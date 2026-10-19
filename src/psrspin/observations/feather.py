import decimal
import json
from pathlib import Path
from typing import Literal

import numpy as np
import pyarrow as pa
from pyarrow import feather
from pydantic import BaseModel, ConfigDict, Field, StrictFloat, StrictStr
from pydantic.functional_validators import field_validator

from psrspin.io import atomic_destination


class FeatherMetadata(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True, allow_inf_nan=False)

    schema_version: Literal[1]
    timing_engine: Literal["pint", "tempo2"]
    time_origin_mjd: StrictStr
    omega_ref_rad_s: StrictFloat = Field(gt=0)
    timing_design_units: list[StrictStr] | None

    @field_validator("schema_version", mode="before")
    @classmethod
    def validate_schema_version_type(cls, value) -> int:
        if type(value) is not int:
            raise ValueError("schema_version must be an integer")
        return value

    @field_validator("time_origin_mjd", mode="after")
    @classmethod
    def validate_time_origin_mjd(cls, value) -> str:
        try:
            _v = decimal.Decimal(value)
            if not _v.is_finite():
                raise ValueError("time_origin_mjd must be a finite decimal string")
        except decimal.InvalidOperation:
            raise ValueError("time_origin_mjd must be a valid decimal string")
        return value


def augment_enterprise_feather(
    path: str | Path, state_time_s: np.ndarray, metadata: FeatherMetadata
) -> None:
    """Atomically add psrspin fields to a valid Enterprise Feather export.

    ``state_time_s`` contains already-prepared emission times in seconds,
    aligned with the exported rows and relative to ``metadata.time_origin_mjd``.
    Original columns and schema metadata are preserved. Existing psrspin
    additions are rejected; the file is replaced only after a successful write.
    """
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"Feather file {path} does not exist")

    table: pa.Table = feather.read_table(path)
    if state_time_s.ndim != 1 or not np.isfinite(state_time_s).all():
        raise ValueError("state_time_s must be a 1D array of finite values")
    if state_time_s.size != table.num_rows:
        raise ValueError(
            f"state_time_s size {state_time_s.size} does not match feather table rows {table.num_rows}"
        )

    units = metadata.timing_design_units
    if units is not None:
        json_meta = json.loads(table.schema.metadata[b"json"])
        if len(units) != len(json_meta["fitpars"]):
            raise ValueError(
                f"timing_design_units length {len(units)} does not match json metadata fitpars length {len(json_meta['fitpars'])}"
            )

    # reject exsting state_time_s and b"psrspin" metadata entries
    if "state_time_s" in table.schema.names or b"psrspin" in table.schema.metadata:
        raise ValueError(
            "Feather file already contains state_time_s column or psrspin metadata"
        )
    table = table.append_column(
        "state_time_s", pa.array(state_time_s, type=pa.float64())
    )
    schema_metadata = table.schema.metadata.copy()
    schema_metadata[b"psrspin"] = metadata.model_dump_json().encode("utf-8")
    table = table.replace_schema_metadata(schema_metadata)

    with atomic_destination(path) as temporary:
        feather.write_feather(table, temporary)
