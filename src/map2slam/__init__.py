"""Map2SLAM: causal tracking, online loop correction and dense refinement."""

from importlib.metadata import PackageNotFoundError, version
import logging
from pathlib import Path
import tomllib


try:
    __version__ = version("map2slam")
except PackageNotFoundError:
    # Uninstalled source checkouts share the build metadata's version.
    _project_file = Path(__file__).resolve().parents[2] / "pyproject.toml"

    if not _project_file.is_file():
        raise

    with _project_file.open("rb") as _stream:
        __version__ = tomllib.load(_stream)["project"]["version"]


def get_logger(name: str) -> logging.Logger:
    """Return a project logger; safe to call during module import."""
    return logging.getLogger(f"map2slam.{name}")
