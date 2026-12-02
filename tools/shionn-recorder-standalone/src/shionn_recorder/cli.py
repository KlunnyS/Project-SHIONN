"""Install chambers, capture 24 Hz demonstrations and review portable exports."""

import argparse
import json
from pathlib import Path
import subprocess
import sys

from . import __version__
from .storage import data_root


def display(value):
    print(json.dumps(value, indent=2))


def capture_options(parser):
    parser.add_argument("--backend", choices=("auto", "wayland", "pipewire", "x11"), default="auto")
    parser.add_argument("--output", help="Wayland output from wf-recorder -L")
    parser.add_argument("--display", help="X11 display, optionally with +X,Y offset")
    parser.add_argument("--pipewire-node", help="Authorized PipeWire video node ID")
    parser.add_argument("--keyboard-device", help="evdev path or keyboard name fragment")
    parser.add_argument("--mouse-device", help="evdev path or pointer name fragment")
    parser.add_argument("--port", type=int, default=8020)


def start_options(parser):
    parser.add_argument("--start-config", type=Path, default=data_root() / "starts.json")


def install_options(parser):
    parser.add_argument("--source", type=Path, help="Directory containing maps/ and optional scripts/vscripts/")
    parser.add_argument("--pins", type=Path, help="JSON object mapping unpinned asset paths to trusted SHA-256")


def parser_for(names):
    parser = argparse.ArgumentParser(prog="shionn-recorder", description=__doc__)
    parser.add_argument("--version", action="version", version=__version__)
    parser.add_argument("--portal2", type=Path, help="Portal 2 install root or portal2 content directory")
    sub = parser.add_subparsers(dest="command", required=True)
    setup = sub.add_parser("setup", help="Inspect configuration and run a synthetic video self-test")
    capture_options(setup)
    install_options(setup)
    setup.add_argument("--probe-display", action="store_true")
    setup.add_argument("--save", action="store_true", help="Save the discovered Portal 2 directory")

    chambers = sub.add_parser("chambers", help="List, verify, install or remove map assets")
    tasks = chambers.add_subparsers(dest="asset_command", required=True)
    tasks.add_parser("list")
    for name in ("check", "verify", "install", "remove"):
        command = tasks.add_parser(name)
        command.add_argument("ids", nargs="*", metavar="CHAMBER")
        if name in ("install", "remove"):
            command.add_argument("--all", action="store_true", help="Select maps with known BSPs")
        if name == "install":
            install_options(command)

    record = sub.add_parser("record", help="Record one human attempt in an open Portal 2 session")
    record.add_argument("task", choices=("demonstration", "recovery", "goal", "puzzle"))
    record.add_argument("--map", required=True, choices=names)
    record.add_argument("--goal", choices=("A", "B"))
    record.add_argument("--duration", type=float)
    record.add_argument("--focus-delay", type=float, default=5)
    record.add_argument("--width", type=int, default=1920)
    record.add_argument("--height", type=int, default=1080)
    record.add_argument("--sessions-root", type=Path)
    record.add_argument("--collection-session-id",
                        help="Reuse one ID across map recordings from the same physical sitting")
    record.add_argument("--skill-focus",
                        help="Optional collection-intent tag; it is not a frame-level label")
    record.add_argument("--camera-sampling", choices=("latest", "ordered"), default="latest")
    record.add_argument("--input-timing", action="store_true")
    record.add_argument("--start", help="Optional registered start ID")
    start_options(record)
    capture_options(record)

    starts = sub.add_parser("starts", help="Register an optional experiment setup pose")
    start_tasks = starts.add_subparsers(dest="start_command", required=True)
    register = start_tasks.add_parser("register")
    register.add_argument("--map", required=True, choices=names)
    register.add_argument("--id")
    register.add_argument("--position", required=True, type=float, nargs=3)
    register.add_argument("--angles", required=True, type=float, nargs=3)
    register.add_argument("--position-tolerance", type=float, default=1.0)
    register.add_argument("--angle-tolerance", type=float, default=0.5)
    register.add_argument("--description", default="")
    start_options(register)
    start_options(start_tasks.add_parser("list"))

    for name in ("validate", "validate-session", "review", "export"):
        command = sub.add_parser(name)
        command.add_argument("path", type=Path)
        if name == "review":
            command.add_argument("--output", type=Path, default=Path("shionn-review.html"))
        if name == "export":
            command.add_argument("destination", type=Path)
    return parser


def confirm(prompt):
    if not sys.stdin.isatty():
        raise ValueError("Game-file changes require an interactive confirmation")
    return input(f"{prompt} [y/N] ").strip().casefold() in ("y", "yes")


def confirm_install(changes):
    for relative, _origin, _target, expected, actual in changes:
        status = "already matches" if expected == actual else "replace and back up" if actual else "install"
        print(f"{status:20} {relative}")
    return confirm("Apply these changes to Portal 2?")


def pins_from(path):
    if path is None:
        return {}
    pins = json.loads(path.read_text())
    if not isinstance(pins, dict):
        raise ValueError("--pins must contain a JSON object")
    return pins


def chamber_command(args, known):
    from .chambers import check, install, remove
    from .config import find_portal

    command = args.asset_command
    if command == "list":
        display(list(known.values()))
        return 0
    game = find_portal(args.portal2)
    names = args.ids
    if command in ("install", "remove") and (not names) == (not args.all):
        raise ValueError("Specify chamber IDs or --all")
    if not names:
        names = [name for name, chamber in known.items() if chamber["assets"][0]["sha256"]]
    selected = [known[name] for name in names]
    if command in ("check", "verify"):
        report = {name: check(game, known[name]) for name in names}
        display(report)
        return int(command == "verify" and any(
            asset["status"] != "verified" for assets in report.values() for asset in assets.values()
        ))
    if command == "install":
        needs_source = any(asset.get("source") != "bundled"
                           for chamber in selected for asset in chamber["assets"])
        if args.source is None and needs_source:
            raise ValueError("Selected chambers include user-provided assets; supply --source containing maps/ and scripts/vscripts/")
        display(install(game, selected, args.source, pins_from(args.pins), confirm=confirm_install))
    else:
        def confirm_remove(paths):
            display(paths)
            return confirm("Remove installed maps or restore their backups?")
        remove(game, selected, confirm=confirm_remove)
    return 0


def setup_command(args, known):
    from .chambers import install
    from .setup import setup_checks

    game, statuses = setup_checks(args)
    for name, status in statuses.items():
        detail = status["detail"]
        if name == "chambers" and isinstance(detail, dict):
            for chamber, assets in detail["inventory"].items():
                print(f"  {chamber}: " + ", ".join(f"{path} [{asset['status']}]" for path, asset in assets.items()))
            detail = detail["verified"]
        print(f"{'OK' if status['ok'] else 'CHECK':5} {name}: {detail}")
    if game and args.source:
        source = args.source.expanduser()
        inventory = statuses.get("chambers", {}).get("detail", {})
        if not isinstance(inventory, dict):
            raise ValueError("Resolve chamber manifest errors before installation")
        selected = [
            chamber for name, chamber in known.items()
            if (source / chamber["assets"][0]["path"]).is_file()
            and any(asset["status"] != "verified" for asset in inventory.get("inventory", {}).get(name, {}).values())
        ]
        if selected:
            display(install(game, selected, source, pins_from(args.pins), confirm=confirm_install))
            print("Run setup again to verify the installed assets.")
        else:
            print("No compatible missing chamber assets found in the supplied source.")
    elif game and not statuses.get("chambers", {}).get("ok"):
        print("To install chambers, rerun setup with --source PATH.")
    return int(not all(status["ok"] for status in statuses.values()))


def main(argv=None):
    if not sys.platform.startswith("linux"):
        print("SHIONN Recorder currently supports Linux", file=sys.stderr)
        return 2
    from .chambers import registry
    try:
        known = registry()
        args = parser_for(known).parse_args(argv)
        if args.command == "setup":
            return setup_command(args, known)
        if args.command == "chambers":
            return chamber_command(args, known)
        if args.command == "starts":
            if args.start_command == "register":
                from .sessions import register_start
                print(register_start(args))
            else:
                path = args.start_config.expanduser()
                display(json.loads(path.read_text())["starts"] if path.is_file() else [])
            return 0
        if args.command == "record":
            from .sessions import record
            result = record(args)
            if result is None:
                raise ValueError("Capture ended before an episode could be finalized")
            display(result)
            return int(not result["validation"]["valid"])
        if args.command == "export":
            from .export import export_episode
            display(export_episode(args.path, args.destination))
            return 0
        if args.command == "review":
            from .review import build_review
            build_review(args.path, args.output)
            print(args.output.resolve())
            return 0
        from .validation import validate, validate_session
        report = (validate if args.command == "validate" else validate_session)(args.path)
        display(report)
        return int(not report["valid"])
    except (OSError, ValueError, RuntimeError, KeyError, TypeError, subprocess.SubprocessError) as error:
        print(f"shionn-recorder: {error}", file=sys.stderr)
        return 2
    except KeyboardInterrupt:
        print("shionn-recorder: interrupted", file=sys.stderr)
        return 130


if __name__ == "__main__":
    raise SystemExit(main())
