"""Application configuration."""
import os


DATA_MODE = os.environ.get("DATA_MODE", "synthetic").strip().lower()
if DATA_MODE not in {"synthetic", "real"}:
    raise ValueError("DATA_MODE must be 'synthetic' or 'real'")
