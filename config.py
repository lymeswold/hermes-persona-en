"""Shared configuration root — set by __init__.py:register()."""

from __future__ import annotations

from pathlib import Path

_CONFIG_ROOT: Path | None = None


def _resolve_config_path(filename: str = "persona-config.json") -> Path | None:
    """Three-layer fallback for config file path resolution.

    1. Plugin directory (new convention) → Path(__file__).parent / filename
    2. _CONFIG_ROOT (old convention, profile root directory)
    3. Return None (caller handles)
    """
    # L1: Plugin directory (__file__ is in the plugin root = config.py's dir)
    plugin_path = Path(__file__).resolve().parent / filename
    if plugin_path.is_file():
        return plugin_path

    # L2: _CONFIG_ROOT (old convention, backward compatibility)
    if _CONFIG_ROOT is not None:
        legacy_path = _CONFIG_ROOT / filename
        if legacy_path.is_file():
            return legacy_path

    return None
