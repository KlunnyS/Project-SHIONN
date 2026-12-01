"""Discover Portal 2 without relying on the current repository or desktop IDs."""

import os
import re
from pathlib import Path

from .storage import data_root


def steam_roots(home: Path) -> tuple[Path, ...]:
    return (
        home / ".steam/steam",
        home / ".local/share/Steam",
        home / ".var/app/com.valvesoftware.Steam/.local/share/Steam",
        home / ".var/app/com.valvesoftware.Steam/.steam/steam",
        home / "snap/steam/common/.local/share/Steam",
    )


def portal_content(path: Path) -> Path:
    path = path.expanduser().resolve()
    content = path if (path / "gameinfo.txt").is_file() else path / "portal2"
    if not (content / "gameinfo.txt").is_file() or not (content / "maps").is_dir():
        raise ValueError(f"Expected Portal 2 gameinfo.txt and maps directory at {content}")
    return content


def find_portal(explicit: Path | None = None, *, home: Path | None = None) -> Path:
    if explicit is not None:
        return portal_content(explicit)
    if supplied := os.environ.get("SHIONN_PORTAL2"):
        return portal_content(Path(supplied))
    config = data_root() / "config.json"
    if config.is_file():
        import json
        return portal_content(Path(json.loads(config.read_text())["portal2"]))
    for root in steam_roots(home or Path.home()):
        libraries = [root]
        manifest = root / "steamapps/libraryfolders.vdf"
        if manifest.is_file():
            entries = re.findall(r'"path"\s*"((?:[^"\\]|\\.)*)"', manifest.read_text(errors="replace"))
            libraries.extend(Path(entry.replace("\\\\", "\\")) for entry in entries)
        for library in libraries:
            apps = library / "steamapps"
            names = ["Portal 2"]
            manifest = apps / "appmanifest_620.acf"
            if manifest.is_file():
                match = re.search(r'"installdir"\s*"([^"]+)"', manifest.read_text(errors="replace"))
                if match and Path(match[1]).name == match[1]:
                    names.insert(0, match[1])
            for name in names:
                try:
                    return portal_content(apps / "common" / name)
                except ValueError:
                    continue
    raise ValueError("Portal 2 was not found. Supply --portal2 PATH or set SHIONN_PORTAL2.")
