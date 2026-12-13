"""Naming rule of chunk directories shared by the builders, the training discovery and ``verify_data``.

A builder writes a chunk to a sibling staging directory and renames it when it is complete: ``<chunk>.partial``
(edge-free builder) or ``<chunk>.partial-<random>`` (COCONUT and UniMol builders). A staging directory matches the
``<prefix>_chunk_*`` glob and holds a ``processed/`` folder, so every reader must drop it with this one rule.
"""

import re
from pathlib import Path

_STAGING = re.compile(r"\.partial(-.*)?$")


def is_staging_chunk_dir(path) -> bool:
    """True for the staging directory of a chunk that is still being written."""
    return _STAGING.search(Path(path).name) is not None
