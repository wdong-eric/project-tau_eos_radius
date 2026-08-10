from ..constants import (
    DEFAULT_GAP_THRESHOLD_SEC,
    DEFAULT_SYSTEM_TAG_FLAGS,
    WIDEBAND_SYSTEM_TAG_FLAGS,
)
from .toa_proproc.narrowband import (
    NarrowbandTOAPayload,
)
from .toa_proproc.narrowband import (
    load_narrowband as _load_narrowband,
)
from .toa_proproc.wideband import (
    WidebandTOAPayload,
)
from .toa_proproc.wideband import (
    load_wideband as _load_wideband,
)


class PulsarDataLoader:
    """Backward-compatible facade over narrowband and wideband preprocessors."""

    supported_software = ["tempo"]

    def __init__(
        self,
        software: str = "tempo",
        *,
        gap_threshold_sec: float = DEFAULT_GAP_THRESHOLD_SEC,
        narrowband_system_tag_flags: tuple[str, ...] = DEFAULT_SYSTEM_TAG_FLAGS,
        wideband_system_tag_flags: tuple[str, ...] = WIDEBAND_SYSTEM_TAG_FLAGS,
        force_global_system_tag: bool = False,
    ):
        self.software = software
        self._validate_software()
        self.gap_threshold_sec = float(gap_threshold_sec)
        self.narrowband_system_tag_flags = tuple(narrowband_system_tag_flags)
        self.wideband_system_tag_flags = tuple(wideband_system_tag_flags)
        self.force_global_system_tag = bool(force_global_system_tag)

    def _validate_software(self):
        if self.software not in self.supported_software:
            raise ValueError(
                f"Software {self.software} not supported. Currently only supported: {', '.join(self.supported_software)}"
            )

    def load_narrowband(
        self,
        parfile: str,
        timfile: str,
        *,
        dmx_parfile: str | None = None,
    ) -> NarrowbandTOAPayload:
        return _load_narrowband(
            parfile=parfile,
            timfile=timfile,
            dmx_parfile=dmx_parfile,
            system_tag_flags=self.narrowband_system_tag_flags,
            gap_threshold_sec=self.gap_threshold_sec,
            force_global_system_tag=self.force_global_system_tag,
        )

    def load_wideband(
        self,
        parfile: str,
        timfile: str,
        *,
        dmx_parfile: str | None = None,
    ) -> WidebandTOAPayload:
        return _load_wideband(
            parfile=parfile,
            timfile=timfile,
            dmx_parfile=dmx_parfile,
            system_tag_flags=self.wideband_system_tag_flags,
            force_global_system_tag=self.force_global_system_tag,
        )

    def load(
        self,
        parfile: str,
        timfile: str,
        *,
        data_mode: str = "nb",
        dmx_parfile: str | None = None,
    ) -> NarrowbandTOAPayload | WidebandTOAPayload:
        """Load real TOAs and dispatch to the requested payload type."""
        if data_mode in {"nb", "narrowband"}:
            return self.load_narrowband(
                parfile=parfile,
                timfile=timfile,
                dmx_parfile=dmx_parfile,
            )
        if data_mode in {"wb", "wideband"}:
            return self.load_wideband(
                parfile=parfile,
                timfile=timfile,
                dmx_parfile=dmx_parfile,
            )
        raise ValueError("data_mode must be one of {'nb', 'wb'}")
