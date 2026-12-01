"""Export an independently validated, byte-preserving SHIONN episode."""

import os
from pathlib import Path
import shutil
from tempfile import TemporaryDirectory

from .storage import sha256, write_json
from .validation import EPISODE_FILES, validate


def export_episode(episode: Path, destination: Path) -> dict:
    destination = destination.resolve()
    if destination.exists() or destination.is_relative_to(episode.resolve()):
        raise ValueError("Export destination must be a new directory outside the source episode")
    with TemporaryDirectory(dir=destination.parent, prefix=".shionn-export-") as temp:
        root = Path(temp) / "bundle"
        root.mkdir()
        payload = root / episode.name
        payload.mkdir()
        names = list(EPISODE_FILES)
        if (episode / "input_timing.json").is_file():
            names.append("input_timing.json")
        for name in names:
            shutil.copyfile(episode / name, payload / name)
        report = validate(payload)
        if not report["valid"]:
            raise ValueError(f"Episode failed strict validation: {'; '.join(report['errors'])}")
        write_json(root / "validation.json", report)
        paths = [*(payload / name for name in names), root / "validation.json"]
        manifest = {
            "format": "shionn_recorder_export_v1",
            "episode": episode.name,
            "label_offset_frames": 0,
            "action_ownership": "human_physical_evdev",
            "sha256": {str(path.relative_to(root)): sha256(path) for path in paths},
        }
        write_json(root / "manifest.json", manifest)
        destination.mkdir()
        try:
            # Replacing our empty reservation avoids overwriting a pre-existing output.
            os.replace(root, destination)
        except OSError:
            destination.rmdir()
            raise
    return manifest
