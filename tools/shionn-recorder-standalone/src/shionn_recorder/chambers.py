"""Install explicitly supplied, checksum-pinned chamber assets."""

from contextlib import ExitStack
import fcntl
from importlib.resources import as_file, files
import json
from pathlib import Path
import re
import shutil
import struct
from tempfile import NamedTemporaryFile

from .storage import sha256, write_json

MANIFEST = ".shionn-recorder-assets.json"
HASH = re.compile(r"[a-f0-9]{64}")


def registry() -> dict:
    data = json.loads(files(__package__).joinpath("chambers.json").read_text())
    if data["schema"] != 1:
        raise ValueError("Unsupported chamber registry")
    result = {}
    for chamber in data["chambers"]:
        name = chamber["id"]
        if name in result or not re.fullmatch(r"[a-z0-9_]+", name):
            raise ValueError(f"Invalid or duplicate chamber ID {name}")
        assets = chamber["assets"]
        paths = {asset["path"] for asset in assets}
        scripts = {path for path in paths if path.endswith(".nut")}
        expected = {f"maps/{name}.bsp", *scripts}
        if "waypoint_reached" in chamber.get("events", []):
            expected.add("scripts/vscripts/shionn_waypoints.nut")
        if not scripts or len(assets) != len(expected) or paths != expected:
            raise ValueError(f"Invalid asset list for {name}")
        for asset in assets:
            if any(not HASH.fullmatch(value) for value in (
                *([asset["sha256"]] if asset["sha256"] is not None else []), *asset.get("compatible_sha256", [])
            )):
                raise ValueError(f"Invalid checksum for {asset['path']}")
            if asset.get("source") == "bundled" and not asset.get("resource"):
                raise ValueError(f"Bundled asset has no package resource: {asset['path']}")
        result[name] = chamber
    return result


def safe_path(root: Path, relative: str) -> Path:
    path = root / relative
    if not path.resolve().is_relative_to(root) or path.resolve() != path:
        raise ValueError(f"Refusing a symlink or escaped asset path {path}")
    return path


def installed_manifest(game: Path) -> dict:
    path = safe_path(game, MANIFEST)
    if not path.exists():
        return {}
    document = json.loads(path.read_text())
    if document.get("schema") != 1 or not isinstance(document.get("assets"), dict):
        raise ValueError(f"Unsupported asset manifest {path}")
    for relative, entry in document["assets"].items():
        safe_path(game, relative)
        if not isinstance(entry, dict) or not HASH.fullmatch(entry.get("sha256", "")):
            raise ValueError(f"Malformed manifest entry {relative}")
    return document["assets"]


def check(game: Path, chamber: dict, manifest: dict | None = None) -> dict:
    if manifest is None:
        manifest = installed_manifest(game)
    report = {}
    for asset in chamber["assets"]:
        relative = asset["path"]
        path = safe_path(game, relative)
        installed_pin = manifest.get(relative, {}).get("sha256")
        expected = installed_pin or asset["sha256"]
        actual = sha256(path) if path.is_file() else None
        status = "missing" if actual is None else "unpinned" if expected is None else (
            "verified" if actual in (expected, asset["sha256"], *asset.get("compatible_sha256", [])) else "mismatch"
        )
        report[relative] = {
            "status": status, "expected_sha256": expected, "sha256": actual,
            "verification": "local_manifest" if status == "verified" and actual not in (
                asset["sha256"], *asset.get("compatible_sha256", [])
            ) else "registry" if status == "verified" else None,
        }
    return report


def check_bsp(path: Path, chamber: dict) -> None:
    with path.open("rb") as handle:
        header = handle.read(24)
        if len(header) != 24 or header[:4] != b"VBSP":
            raise ValueError(f"Invalid Source-engine BSP header in {path}")
        offset, length = struct.unpack_from("<ii", header, 8)
        if offset < 24 or not 0 < length <= 32 * 1024 * 1024 or offset + length > path.stat().st_size:
            raise ValueError(f"Invalid or unsupported BSP entity lump in {path}")
        handle.seek(offset)
        entities = handle.read(length)
    scripts = [Path(asset["path"]).name.encode() for asset in chamber["assets"] if asset["path"].endswith(".nut")]
    required = [b"SignalChamberReady", b"SignalGoalReached", b"SignalTimeout"]
    if "waypoint_reached" in chamber["events"]:
        required.extend((b"SignalWaypointA", b"SignalWaypointB"))
    if "puzzle_progress" in chamber["events"]:
        required.extend((b"SignalCubePickedUp", b"SignalButtonActivated", b"SignalButtonReleased"))
    script_lists = re.findall(rb'"vscripts"\s+"([^"]+)"', entities)
    if not any(set(scripts).issubset(script_list.split()) for script_list in script_lists) or any(
        signal not in entities for signal in required
    ):
        raise ValueError(f"BSP entity lump lacks expected SHIONN instrumentation: {path}")


def copy_verified(source: Path, target: Path, checksum: str) -> None:
    target.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=target.parent, delete=False) as handle:
        temporary = Path(handle.name)
        try:
            with source.open("rb") as reader:
                shutil.copyfileobj(reader, handle)
            handle.flush()
            if sha256(temporary) != checksum:
                raise ValueError(f"Checksum changed during copy of {source}")
            temporary.replace(target)
        finally:
            temporary.unlink(missing_ok=True)


def install(game: Path, selected: list[dict], source: Path | None, pins: dict, *, confirm) -> dict:
    with ExitStack() as stack:
        source_root = source.expanduser().resolve() if source is not None else None
        return _install(game, selected, source_root, pins, confirm, stack)


def _install(game, selected, source, pins, confirm, stack):
    assets = {asset["path"]: asset for chamber in selected for asset in chamber["assets"]}
    plan = {}
    if set(pins) - {name for name in assets if name.endswith(".bsp")}:
        raise ValueError("Only selected map BSPs may have user-supplied pins")
    for relative, asset in assets.items():
        origin = safe_path(source, relative) if source is not None else None
        if (origin is None or not origin.is_file()) and asset.get("source") == "bundled":
            resource_parts = Path(asset["resource"]).parts
            resource = files(__package__).joinpath("assets", *resource_parts)
            origin = stack.enter_context(as_file(resource))
        if origin is None or not origin.is_file():
            source_hint = f" under {source}" if source is not None else ""
            raise ValueError(f"Missing source asset {relative}{source_hint}; supply --source for user-provided maps")
        expected = pins.get(relative, asset["sha256"])
        if not isinstance(expected, str) or not HASH.fullmatch(expected):
            raise ValueError(f"Supply a trusted SHA-256 for {relative}")
        digest = sha256(origin)
        if digest != expected and digest not in asset.get("compatible_sha256", []):
            raise ValueError(f"Source checksum mismatch for {origin}")
        if origin.suffix == ".bsp":
            chamber = next(item for item in selected if item["id"] == origin.stem)
            check_bsp(origin, chamber)
        plan[relative] = origin, digest
    changes = []
    for relative, (origin, expected) in plan.items():
        target = safe_path(game, relative)
        actual = sha256(target) if target.exists() else None
        changes.append((relative, origin, target, expected, actual))
    if not confirm(changes):
        raise ValueError("Installation cancelled")
    with safe_path(game, ".shionn-recorder.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        manifest = installed_manifest(game)
        for relative, _origin, target, _expected, actual in changes:
            safe_path(game, relative)
            current = sha256(target) if target.exists() else None
            if current != actual:
                raise ValueError(f"Asset changed after confirmation: {relative}")
        manifest_path = safe_path(game, MANIFEST)
        for relative, origin, target, expected, actual in changes:
            prior = manifest.get(relative, {})
            entry = dict(prior) if prior.get("sha256") == expected else {"sha256": expected}
            if actual != expected:
                entry.update(created=prior.get("created", actual is None), backup=prior.get("backup"))
                if actual is not None and (actual != prior.get("sha256") or not (entry["created"] or entry["backup"])):
                    backup = f".shionn-recorder-backups/{actual}/{relative}"
                    copy_verified(target, safe_path(game, backup), actual)
                    entry["backup"] = backup
                copy_verified(origin, target, expected)
            if sha256(target) != expected:
                raise ValueError(f"Installed checksum mismatch for {target}")
            manifest[relative] = entry
            write_json(manifest_path, {"schema": 1, "assets": manifest})
        return {name: manifest[name] for name in plan}


def remove(game: Path, selected: list[dict], *, confirm) -> None:
    with safe_path(game, ".shionn-recorder.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        manifest = installed_manifest(game)
        paths = {asset["path"] for chamber in selected for asset in chamber["assets"]}
        # Shared VScripts may be in use by chambers installed outside this tool.
        paths = sorted(path for path in paths if path.startswith("maps/") and path in manifest)
        for relative in paths:
            entry = manifest[relative]
            path = safe_path(game, relative)
            if not path.is_file() or sha256(path) != entry["sha256"]:
                raise ValueError(f"Refusing to remove altered or missing asset {relative}")
            backup = entry.get("backup")
            if backup:
                prefix = ".shionn-recorder-backups/"
                checksum = backup.removeprefix(prefix).split("/", 1)[0]
                if not HASH.fullmatch(checksum) or backup != f"{prefix}{checksum}/{relative}":
                    raise ValueError(f"Invalid backup reference for {relative}")
                if sha256(safe_path(game, backup)) != checksum:
                    raise ValueError(f"Backup checksum mismatch for {relative}")
        if not confirm(paths):
            raise ValueError("Removal cancelled")
        for relative in paths:
            entry = manifest.pop(relative)
            target = safe_path(game, relative)
            if backup := entry.get("backup"):
                copy_verified(safe_path(game, backup), target, backup.split("/")[1])
            elif entry.get("created") is True:
                target.unlink()
            write_json(safe_path(game, MANIFEST), {"schema": 1, "assets": manifest})
