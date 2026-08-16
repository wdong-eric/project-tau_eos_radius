from __future__ import annotations

from importlib import import_module
from typing import Any

_EXPORTS = {
    "PulsarDataLoader": (".data_loader", "PulsarDataLoader"),
    "NarrowbandTOAPayload": (".toa_proproc.narrowband", "NarrowbandTOAPayload"),
    "WidebandTOAPayload": (".toa_proproc.wideband", "WidebandTOAPayload"),
    "normalize_system_tag": (".toa_proproc.toa_preprocessing", "normalize_system_tag"),
}

__all__ = list(_EXPORTS)


def __getattr__(name: str) -> Any:
    try:
        module_name, attr_name = _EXPORTS[name]
    except KeyError as exc:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}") from exc

    value = getattr(import_module(module_name, __name__), attr_name)
    globals()[name] = value
    return value
