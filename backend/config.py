"""Process settings read once when the API starts."""

import os

EXECUTION_MODE = os.getenv("AETHERGRID_EXECUTION_MODE", "simulation").strip().lower()
MAX_UPLOAD_BYTES = int(os.getenv("AETHERGRID_UPLOAD_MB", "64")) * 1024**2
if MAX_UPLOAD_BYTES <= 0:
    raise ValueError("AETHERGRID_UPLOAD_MB must be positive")
