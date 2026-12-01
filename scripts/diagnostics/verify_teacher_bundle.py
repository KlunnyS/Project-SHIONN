"""Verify the preserved teacher identity and its cleanup-compatible runtime."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import tarfile


ROOT = Path(__file__).resolve().parents[2]
REFERENCE_MANIFEST = "docs/local/full-puzzle-early-floor-nov23/SHA256SUMS"
EXECUTION_MANIFEST = "docs/local/full-puzzle-early-floor-nov23/EXECUTION_SHA256SUMS"
SOURCE_ARCHIVE = "docs/local/full-puzzle-early-floor-nov23/changed-source.tar.gz"
REFERENCE_MANIFEST_SHA256 = "5dd3ebf58d880b1c2d27e2038be164f9eea9bdb7aba2f525e4fd30a5f6d6ae9f"
SOURCE_ARCHIVE_SHA256 = "363c363f10734d513c475196fcadfb04180befebe579f2f53315ef4efa0766dd"

REFERENCE_SNAPSHOTS = {
    "docs/local/full-puzzle-early-floor-nov23/REFERENCE_RUNNER.fish": "docs/local/full-puzzle-early-floor-nov23/run.fish",
    "docs/local/full-puzzle-direct-floor-nov23/rollback/wrapper.py": "wrapper.py",
    "docs/local/full-puzzle-direct-floor-nov23/rollback/models/imitation/cube_pickup.py": (
        "models/imitation/cube_pickup.py"
    ),
}

REQUIRED_EXECUTION_FILES = {
    "calibrate_puzzle.py",
    REFERENCE_MANIFEST,
    SOURCE_ARCHIVE,
    "docs/local/full-puzzle-early-floor-nov23/run.fish",
    "docs/local/puzzle-first-completion-k3mUjQ/pilot.pt",
    "docs/local/puzzle-first-completion-k3mUjQ/exit-crops.npz",
    "run_imitation.py",
    "wrapper.py",
    "gameplay_cleanup.py",
    "recorder.py",
    "episode_events.py",
    "live_input_telemetry.py",
    "focus_guard.py",
    "policy_decision_rate.py",
    "requirements.txt",
    "registered_starts.py",
    "models/imitation/cube_approach.py",
    "models/imitation/cube_pickup.py",
    "models/imitation/cube_carry.py",
    "models/imitation/memory_aware_carry.py",
    "models/imitation/visual_memory.py",
    "models/imitation/button_loss_probe.py",
    "models/imitation/cube_heatmap.py",
    "models/imitation/puzzle_landmarks.py",
    "score_puzzle_attempt.py",
    "scripts/diagnostics/score_placement.py",
    "scripts/diagnostics/index_puzzle_teacher.py",
    "scripts/diagnostics/run_registered_start_teacher.py",
    "scripts/diagnostics/run_registered_start_teacher.py",
    "scripts/diagnostics/verify_teacher_bundle.py",
    "/mnt/game-main/SteamLibrary/steamapps/common/Portal 2/portal2/maps/shionn_cube_button_v1.bsp",
    "/mnt/game-main/SteamLibrary/steamapps/common/Portal 2/portal2/scripts/vscripts/shionn_events.nut",
    "/mnt/game-main/SteamLibrary/steamapps/common/Portal 2/portal2/scripts/vscripts/shionn_puzzle.nut",
} | set(REFERENCE_SNAPSHOTS)


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def read_manifest(path: Path) -> dict[str, str]:
    entries = {}
    for line_number, line in enumerate(path.read_text().splitlines(), 1):
        if not line:
            continue
        if len(line) < 67 or line[64:66] != "  ":
            raise ValueError(f"Malformed checksum manifest line {line_number}: {path}")
        filename = line[66:]
        if filename.startswith("*"):
            filename = filename[1:]
        digest = line[:64]
        if len(digest) != 64 or filename in entries:
            raise ValueError(f"Invalid or duplicate manifest entry on line {line_number}: {path}")
        entries[filename] = digest
    return entries


def verify_reference_sources(bundle: Path) -> None:
    manifest_path = bundle / "SHA256SUMS"
    archive_path = bundle / "changed-source.tar.gz"
    if sha256_file(manifest_path) != REFERENCE_MANIFEST_SHA256:
        raise ValueError("Historical teacher manifest identity changed")
    if sha256_file(archive_path) != SOURCE_ARCHIVE_SHA256:
        raise ValueError("Historical changed-source archive identity changed")

    reference_entries = read_manifest(manifest_path)
    with tarfile.open(archive_path, "r:gz") as archive:
        members = {member.name: member for member in archive.getmembers() if member.isfile()}
        if not members:
            raise ValueError("Historical source archive is empty")
        for name, member in members.items():
            expected = reference_entries.get(name)
            stream = archive.extractfile(member)
            if expected is None or stream is None:
                raise ValueError(f"Archived teacher source is not in the historical manifest: {name}")
            if hashlib.sha256(stream.read()).hexdigest() != expected:
                raise ValueError(f"Archived teacher source hash differs from historical manifest: {name}")

    for archived_path, reference_name in REFERENCE_SNAPSHOTS.items():
        path = ROOT / archived_path
        expected = reference_entries.get(reference_name)
        if expected is None or not path.is_file() or sha256_file(path) != expected:
            raise ValueError(f"Historical rollback source failed verification: {archived_path}")


def verify_execution_manifest(path: Path) -> int:
    entries = read_manifest(path)
    missing = REQUIRED_EXECUTION_FILES - entries.keys()
    if missing:
        raise ValueError("Execution manifest omits required files: " + ", ".join(sorted(missing)))
    for name, expected in entries.items():
        target = Path(name)
        if not target.is_absolute():
            target = ROOT / target
        if not target.is_file():
            raise ValueError(f"Execution source is missing: {name}")
        if sha256_file(target) != expected:
            raise ValueError(f"Execution source hash mismatch: {name}")
    return len(entries)


def verify_bundle(bundle: Path) -> dict[str, object]:
    bundle = bundle.resolve()
    blockers = []
    try:
        if bundle != (ROOT / "docs/local/full-puzzle-early-floor-nov23").resolve():
            raise ValueError("Unexpected bundle path; this verifier is pinned to the preserved early-floor teacher")
        verify_reference_sources(bundle)
        execution_path = bundle / "EXECUTION_SHA256SUMS"
        file_count = verify_execution_manifest(execution_path)
        execution_sha256 = sha256_file(execution_path)
    except (OSError, ValueError, tarfile.TarError) as error:
        blockers.append(str(error))
        file_count = 0
        execution_sha256 = None
    return {
        "bundle": str(bundle),
        "reference_manifest_sha256": REFERENCE_MANIFEST_SHA256,
        "execution_manifest_sha256": execution_sha256,
        "execution_files_verified": file_count,
        "ready": not blockers,
        "blockers": blockers,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bundle", type=Path,
                        default=ROOT / "docs/local/full-puzzle-early-floor-nov23")
    args = parser.parse_args()
    result = verify_bundle(args.bundle)
    print(json.dumps(result, indent=2))
    return int(not result["ready"])


if __name__ == "__main__":
    raise SystemExit(main())
