"""Fixed, validated data contracts for timing inference."""

from .timing import (
    TimingDataset,
    read_timing_dataset_feather,
    write_timing_dataset_feather,
)

__all__ = [
    "TimingDataset",
    "read_timing_dataset_feather",
    "write_timing_dataset_feather",
]
