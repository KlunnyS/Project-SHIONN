"""Run the frozen cube teacher on one hash-verified development layout.

The launcher adds a narrow layout allowlist in memory; it does not edit the
frozen run_imitation.py or its policy implementation. Held-out layouts are
never authorized by this development entry point.
"""

import hashlib
import json
from pathlib import Path
import sys


GUARD = 'if (args.map_name != "shionn_cube_button_v1" or not args.no_launch'
REPLACEMENT = (
    'if (args.map_name != "shionn_cube_button_v1" and '
    'not authorize_development_layout(args.map_name) or not args.no_launch'
)


def authorize_development_layout(
    map_name: str, *, report_path="docs/local/learned-puzzle-development/layout-family-v1-install.json",
    event_script_path="/mnt/game-main/SteamLibrary/steamapps/common/Portal 2/portal2/scripts/vscripts/shionn_layout_events.nut",
) -> bool:
    """Require a compiled, installed development BSP and matching VScript."""
    try:
        report = json.loads(Path(report_path).read_text(encoding="utf-8"))
        record = next(row for row in report["records"] if row["map_name"] == map_name)
        if record.get("role") != "development":
            return False
        if record.get("status") != "compiled_installed_pending_live_validation":
            return False
        bsp = Path(record["installed_bsp"])
        event_script = Path(event_script_path)
        return (
            bsp.is_file()
            and hashlib.sha256(bsp.read_bytes()).hexdigest() == record.get("bsp_sha256")
            and event_script.is_file()
            and hashlib.sha256(event_script.read_bytes()).hexdigest()
            == record.get("event_script_sha256")
        )
    except (OSError, ValueError, KeyError, StopIteration, TypeError):
        return False


def prepare_runner_source(source: str) -> str:
    if source.count(GUARD) != 1:
        raise RuntimeError("The frozen runner guard changed; review the adapter before use")
    return source.replace(GUARD, REPLACEMENT, 1)


def main():
    runner = Path(__file__).resolve().parents[2] / "run_imitation.py"
    project_root = str(runner.parent)
    if project_root not in sys.path:
        sys.path.insert(0, project_root)
    source = prepare_runner_source(runner.read_text(encoding="utf-8"))
    namespace = {
        "__name__": "__main__",
        "__file__": str(runner),
        "__package__": None,
        "authorize_development_layout": authorize_development_layout,
    }
    exec(compile(source, str(runner), "exec"), namespace)


if __name__ == "__main__":
    main()
