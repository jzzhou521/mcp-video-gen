"""Output file naming."""

from __future__ import annotations

import uuid
from datetime import datetime
from pathlib import Path


def output_path(output_dir: str, prefix: str, ext: str) -> Path:
    """Unique path for a new output file; creates the directory if needed.

    The timestamp alone is not unique: results saved in the same second collide.
    """
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    return out / f"{prefix}_{timestamp}_{uuid.uuid4().hex[:8]}.{ext}"
