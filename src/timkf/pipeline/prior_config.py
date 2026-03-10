from __future__ import annotations

import configparser

from .prior_handling import parse_prior_section


def load_prior_dict_from_config(
    cfg: configparser.ConfigParser,
    *,
    default_prior_dict: dict[str, tuple] | None = None,
    section: str = "priors",
    name_map: dict[str, str] | None = None,
) -> dict[str, tuple]:
    """Load priors from config section; fall back to provided defaults."""
    parsed = parse_prior_section(cfg, section=section, name_map=name_map)
    if parsed:
        return parsed
    return {} if default_prior_dict is None else dict(default_prior_dict)


def persist_priors_to_config(
    cfg: configparser.ConfigParser,
    prior_dict: dict[str, tuple],
    *,
    section: str = "priors",
) -> None:
    """Persist effective priors into config, replacing old section contents."""
    if cfg.has_section(section):
        cfg.remove_section(section)
    cfg.add_section(section)
    for name, spec in prior_dict.items():
        cfg.set(section, name, ", ".join(str(v) for v in spec))
