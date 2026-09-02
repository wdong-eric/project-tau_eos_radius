"""Small atomic file-publication helper."""

from __future__ import annotations

import os
import tempfile
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path


@contextmanager
def atomic_destination(destination: Path) -> Iterator[Path]:
    """Yield a temporary sibling and replace ``destination`` on success."""
    destination.parent.mkdir(parents=True, exist_ok=True)
    suffix = f".tmp{destination.suffix}" if destination.suffix else ".tmp"
    with tempfile.NamedTemporaryFile(
        prefix=f".{destination.stem}.",
        suffix=suffix,
        dir=destination.parent,
        delete=False,
    ) as temp_file:
        temporary = Path(temp_file.name)
    try:
        yield temporary
        os.replace(temporary, destination)
    except BaseException:
        temporary.unlink(missing_ok=True)
        raise
