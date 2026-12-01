"""Run the live policy runner from a fingerprinted registered setup pose.

The historical teacher snapshot remains independently pinned. The adapter
redirects its existing ``--cube-door-start`` hook to a caller-selected start.
An additional explicit opt-in permits bounded autonomous pickup evaluation on
a BSP-pinned development start; it never enables placement or collection.
"""

import argparse
import hashlib
import re
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]
DEFAULT_RUNNER_START_CONFIG = Path("configs/cube_approach_starts_v1.json")
DEFAULT_RUNNER_START_ID = "cube_closed_door_v2"
DEVELOPMENT_PICKUP_MAP = "shionn_cube_button_v1"


def parse_adapter_args(argv):
    parser = argparse.ArgumentParser(
        description="Run the pinned teacher from a verified named setup pose.",
        allow_abbrev=False,
    )
    parser.add_argument("--registered-start", required=True)
    parser.add_argument("--start-config", type=Path, default=DEFAULT_RUNNER_START_CONFIG)
    parser.add_argument(
        "--map-bsp", type=Path,
        help="Installed BSP to fingerprint in the attempt metadata",
    )
    parser.add_argument(
        "--allow-development-pickup", action="store_true",
        help=("Permit bounded screenshot-confirmed pickup from this BSP-pinned "
              "registered start; requires close-in mode and a 45-second limit"),
    )
    options, runner_args = parser.parse_known_args(argv)
    map_indexes = [
        index for index, value in enumerate(runner_args)
        if value == "--map" or value.startswith("--map=")
    ]
    if len(map_indexes) != 1:
        parser.error("exactly one matching --map is required")
    index = map_indexes[0]
    value = runner_args[index]
    map_name = (
        value.partition("=")[2]
        if value.startswith("--map=")
        else runner_args[index + 1] if index + 1 < len(runner_args) else None
    )
    if not map_name or map_name.startswith("--"):
        parser.error("a matching --map is required")
    if "--cube-door-start" not in runner_args:
        runner_args.append("--cube-door-start")
    return options, runner_args, map_name


def _runner_has_flag(args, flag):
    return flag in args or any(value.startswith(flag + "=") for value in args)


def _runner_option_value(args, option):
    for index, value in enumerate(args):
        if value == option and index + 1 < len(args):
            return args[index + 1]
        if value.startswith(option + "="):
            return value.partition("=")[2]
    return None


def _runner_option_count(args, option):
    return sum(
        value == option or value.startswith(option + "=")
        for value in args
    )


def authorize_development_pickup(options, runner_args, map_name, selected, map_bsp):
    """Validate explicit pickup scope, then pass the private runner opt-in."""
    if not options.allow_development_pickup:
        return
    if map_name != DEVELOPMENT_PICKUP_MAP:
        raise ValueError(
            "Development pickup is currently authorized only on "
            f"{DEVELOPMENT_PICKUP_MAP}"
        )
    required_flags = (
        "--cube-approach", "--cube-sustained", "--cube-pickup-aim",
        "--cube-close-in", "--cube-autonomous-pickup",
    )
    missing = [flag for flag in required_flags if not _runner_has_flag(runner_args, flag)]
    if missing:
        raise ValueError(
            "--allow-development-pickup requires " + ", ".join(missing)
        )
    forbidden = (
        "--cube-place", "--cube-staged-contact", "--cube-button-loss-probe",
        "--cube-target-loss-probe", "--cube-verify-exit", "--cube-traverse-exit",
    )
    selected_forbidden = [flag for flag in forbidden if _runner_has_flag(runner_args, flag)]
    if selected_forbidden:
        raise ValueError(
            "--allow-development-pickup does not permit "
            + ", ".join(selected_forbidden)
        )
    if selected.get("eligibility") not in {"development_pending", "verified"}:
        raise ValueError("Development pickup requires a development or verified start")
    expected = selected.get("map_bsp_sha256")
    if not isinstance(expected, str) or re.fullmatch(r"[0-9a-f]{64}", expected) is None:
        raise ValueError("Development pickup requires a BSP-pinned registered start")
    if map_bsp is None:
        raise ValueError("Development pickup requires --map-bsp")
    map_bsp = Path(map_bsp).resolve()
    if map_bsp.suffix.lower() != ".bsp" or map_bsp.stem != map_name or not map_bsp.is_file():
        raise ValueError("--map-bsp must be the installed BSP for the selected map")
    actual = hashlib.sha256(map_bsp.read_bytes()).hexdigest()
    if actual != expected:
        raise ValueError("Registered-start BSP fingerprint does not match --map-bsp")
    if _runner_option_count(runner_args, "--max-seconds") != 1:
        raise ValueError("Development pickup requires exactly one explicit --max-seconds")
    max_seconds = _runner_option_value(runner_args, "--max-seconds")
    try:
        duration = float(max_seconds)
    except (TypeError, ValueError) as error:
        raise ValueError("Development pickup requires explicit --max-seconds in (0, 45]") from error
    if not 0 < duration <= 45:
        raise ValueError("Development pickup requires explicit --max-seconds in (0, 45]")
    if not any(value == "--cube-approach" for value in runner_args):
        raise ValueError("Development pickup requires a value for --cube-approach")
    if not _runner_option_value(runner_args, "--cube-approach"):
        raise ValueError("Development pickup requires a value for --cube-approach")


def verify_frozen_sources():
    """Verify the historical teacher and the complete pinned live runtime."""
    from scripts.diagnostics.verify_teacher_bundle import verify_bundle

    result = verify_bundle(ROOT / "docs/local/full-puzzle-early-floor-nov23")
    if not result["ready"]:
        blockers = "; ".join(result["blockers"])
        raise RuntimeError(f"Frozen teacher execution bundle is not ready: {blockers}")


def redirect_named_start(loader_module, config_path, start_id, map_name):
    """Route exactly the old hard-coded start lookup to the selected record."""
    original_load_start = loader_module.load_start
    selected = original_load_start(Path(config_path), start_id, map_name)
    default_path = DEFAULT_RUNNER_START_CONFIG.resolve()

    def load_start(path, requested_id, requested_map):
        if (
            Path(path).resolve() == default_path
            and requested_id == DEFAULT_RUNNER_START_ID
        ):
            if requested_map != map_name:
                raise ValueError("Named start map differs from the runner map")
            return selected
        return original_load_start(path, requested_id, requested_map)

    loader_module.load_start = load_start


def add_start_fingerprints(attempt_log_class, selected, map_name, map_bsp):
    """Attach selected-start and installed-map identity to future attempt logs."""
    original_write = attempt_log_class.write
    expected_bsp_sha256 = selected.get("map_bsp_sha256")
    if expected_bsp_sha256 is not None and (
        not isinstance(expected_bsp_sha256, str)
        or re.fullmatch(r"[0-9a-f]{64}", expected_bsp_sha256) is None
    ):
        raise ValueError("Registered start has an invalid map_bsp_sha256 pin")
    if map_bsp is None:
        if expected_bsp_sha256 is not None:
            raise ValueError("A start with a BSP pin requires --map-bsp for verification")
        bsp_path = None
        bsp_sha256 = None
        bsp_status = "not_supplied"
    else:
        map_bsp = Path(map_bsp).resolve()
        if map_bsp.suffix.lower() != ".bsp" or map_bsp.stem != map_name:
            raise ValueError("--map-bsp must be the BSP for the selected --map")
        if not map_bsp.is_file():
            raise FileNotFoundError(f"Installed map BSP does not exist: {map_bsp}")
        bsp_path = str(map_bsp)
        bsp_sha256 = hashlib.sha256(map_bsp.read_bytes()).hexdigest()
        if expected_bsp_sha256 is not None and expected_bsp_sha256 != bsp_sha256:
            raise ValueError("Registered start BSP fingerprint does not match --map-bsp")
        bsp_status = "matched" if expected_bsp_sha256 is not None else "unbound"

    def write_with_start_fingerprints(log, record_type, **values):
        if record_type == "metadata":
            values.update(
                registered_start_id=selected["id"],
                registered_start_map=map_name,
                registered_start_position=selected["position"],
                registered_start_angles=selected["angles"],
                registered_start_eligibility=selected.get("eligibility"),
                registered_start_config_path=selected["config_path"],
                registered_start_config_sha256=selected["config_sha256"],
                map_bsp_path=bsp_path,
                map_bsp_sha256=bsp_sha256,
                map_bsp_hash_status=bsp_status,
            )
        return original_write(log, record_type, **values)

    attempt_log_class.write = write_with_start_fingerprints


def main(argv=None):
    if str(ROOT) not in sys.path:
        sys.path.insert(0, str(ROOT))
    options, runner_args, map_name = parse_adapter_args(
        sys.argv[1:] if argv is None else argv
    )
    verify_frozen_sources()
    import registered_starts

    redirect_named_start(
        registered_starts, options.start_config, options.registered_start, map_name
    )
    import run_imitation

    selected = registered_starts.load_start(
        options.start_config, options.registered_start, map_name
    )
    authorize_development_pickup(
        options, runner_args, map_name, selected, options.map_bsp
    )
    add_start_fingerprints(
        run_imitation.AttemptLog, selected, map_name, options.map_bsp
    )

    return run_imitation.main(
        runner_args,
        registered_start_pickup_authorized=options.allow_development_pickup,
    )


if __name__ == "__main__":
    raise SystemExit(main())
