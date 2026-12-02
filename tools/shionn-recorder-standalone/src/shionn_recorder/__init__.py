"""Standalone SHIONN demonstration recorder."""

from importlib.metadata import PackageNotFoundError, version

try:
    __version__ = version("shionn-recorder")
except PackageNotFoundError:
    __version__ = "0.2.0"
