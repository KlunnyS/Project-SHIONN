"""Offline configuration checks, with an optional non-gameplay display probe."""

import importlib.util
from pathlib import Path
import platform
import shutil
import socket
import subprocess
from tempfile import TemporaryDirectory

from .chambers import check, registry
from .config import find_portal
from .storage import data_root, write_json


def command_support(command, feature):
    try:
        result = subprocess.run(command, capture_output=True, text=True, timeout=5)
        return result.returncode == 0 and feature in result.stdout
    except (OSError, subprocess.SubprocessError):
        return False


def setup_checks(args):
    statuses = {}

    def add(name, ok, detail):
        statuses[name] = {"ok": bool(ok), "detail": detail}

    linux = platform.system() == "Linux"
    add("operating_system", linux, platform.system())
    try:
        game = find_portal(args.portal2)
        add("portal2", True, str(game))
    except (OSError, ValueError, KeyError) as error:
        game = None
        add("portal2", False, str(error))
    missing = [name for name in ("numpy", "evdev") if importlib.util.find_spec(name) is None]
    add("python_dependencies", not missing, ", ".join(missing) or "numpy and evdev")
    ffmpeg = shutil.which("ffmpeg")
    ffprobe = shutil.which("ffprobe")
    x264 = ffmpeg and command_support([ffmpeg, "-hide_banner", "-encoders"], "libx264")
    add("ffmpeg", x264 and ffprobe, "Requires ffmpeg with libx264 and ffprobe")
    available = {
        "wayland": bool(shutil.which("wf-recorder")),
        "x11": bool(ffmpeg and command_support([ffmpeg, "-hide_banner", "-devices"], "x11grab")),
        "pipewire": bool(shutil.which("gst-launch-1.0") and command_support(["gst-inspect-1.0", "pipewiresrc"], "pipewiresrc")),
    }
    add("capture_utilities", any(available.values()), available)
    camera = None
    if linux and not missing:
        from .capture import camera_for
        from .recorder import find_input_devices

        try:
            backend, camera = camera_for(args.backend, args.output, args.display, args.pipewire_node, 640, 360)
            add("selected_capture", available[backend], {"backend": backend, "source": camera.output_name})
        except (OSError, ValueError) as error:
            add("selected_capture", False, str(error))
        try:
            keyboards, mice = find_input_devices(args.mouse_device, args.keyboard_device)
            add("physical_input", keyboards and mice, {"keyboards": [d.path for d in keyboards], "mice": [d.path for d in mice]})
            for device in {device.path: device for device in (*keyboards, *mice)}.values():
                device.close()
        except (OSError, RuntimeError) as error:
            add("physical_input", False, str(error))
    try:
        with socket.create_connection(("127.0.0.1", args.port), timeout=1):
            add("netconsole_tcp", True, "Local TCP listener reached. Game identity and map signal require a live test.")
    except OSError:
        add("netconsole_tcp", False, f"Start Portal 2 manually with -netconport {args.port}")
    if game is not None:
        try:
            reports = {name: check(game, chamber) for name, chamber in registry().items()}
            verified = [name for name, report in reports.items() if all(asset["status"] == "verified" for asset in report.values())]
            add("chambers", verified, {"verified": verified, "inventory": reports})
            add("vscript_assets", any(any(
                name.endswith(".nut") and asset["status"] == "verified" for name, asset in report.items()
            ) for report in reports.values()), "Live scripting is verified by chamber_ready during recording")
        except (OSError, ValueError) as error:
            add("chambers", False, str(error))
    if x264 and ffprobe:
        try:
            with TemporaryDirectory(prefix="shionn-self-test-") as directory:
                video = Path(directory) / "probe.mp4"
                subprocess.run(
                    [ffmpeg, "-nostdin", "-v", "error", "-f", "lavfi", "-i", "color=s=64x64:r=24",
                     "-frames:v", "3", "-c:v", "libx264", str(video)],
                    capture_output=True, check=True, timeout=15,
                )
                from .validation import video_details
                add("non_gameplay_self_test", video_details(video)["nb_read_frames"] == "3", "Generated and decoded a three-frame 24 Hz clip")
        except (OSError, ValueError, subprocess.SubprocessError) as error:
            add("non_gameplay_self_test", False, str(error))
    else:
        add("non_gameplay_self_test", False, "Install ffmpeg and ffprobe first")
    if args.probe_display:
        if camera and statuses.get("selected_capture", {}).get("ok"):
            from types import SimpleNamespace
            from .recording_events import wait_for_camera
            try:
                camera.start()
                wait_for_camera(SimpleNamespace(camera=camera), timeout=5)
                add("display_probe", True, "Received a decoded desktop frame in memory")
            except (OSError, RuntimeError) as error:
                add("display_probe", False, str(error))
            finally:
                camera.stop()
        else:
            add("display_probe", False, "No configured capture backend")
    if game and args.save:
        root = data_root()
        root.mkdir(parents=True, exist_ok=True)
        write_json(root / "config.json", {"portal2": str(game)})
    return game, statuses
