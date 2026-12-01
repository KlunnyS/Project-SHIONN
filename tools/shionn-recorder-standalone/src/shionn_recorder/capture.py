"""Desktop transport adapters using the original frame reception loop."""

import os

from .recorder import WaylandCamera, get_default_output


class X11Camera(WaylandCamera):
    def capture_command(self):
        return [
            "ffmpeg", "-nostdin", "-hide_banner", "-loglevel", "warning",
            "-f", "x11grab", "-framerate", str(self.fps), "-i", self.output_name,
            "-vf", f"scale={self.width}:{self.height}", "-fps_mode", "passthrough",
            "-pix_fmt", "bgr24", "-f", "rawvideo", "pipe:1",
        ]


class PipeWireCamera(WaylandCamera):
    def capture_command(self):
        # BGR is four-byte row aligned in GStreamer. Validate width at construction.
        return [
            "gst-launch-1.0", "-q", "pipewiresrc", f"path={self.output_name}", "!",
            "videoconvert", "!", "videoscale", "!", "videorate", "drop-only=true", "!",
            f"video/x-raw,format=BGR,width={self.width},height={self.height},framerate={self.fps}/1",
            "!", "fdsink", "fd=1", "sync=false",
        ]


def camera_for(backend, output, display, node, width, height):
    if backend == "auto":
        backend = "pipewire" if node else "wayland" if os.environ.get("WAYLAND_DISPLAY") else "x11"
    if backend == "wayland":
        return backend, WaylandCamera(width, height, output_name=output or get_default_output())
    if backend == "x11":
        target = display or os.environ.get("DISPLAY")
        if not target:
            raise ValueError("An X11 display is required. Supply --display or set DISPLAY.")
        return backend, X11Camera(width, height, output_name=target)
    if backend == "pipewire":
        if not node or not node.isdecimal() or width % 4:
            raise ValueError("PipeWire requires a numeric --pipewire-node and width divisible by four")
        return backend, PipeWireCamera(width, height, output_name=node)
    raise ValueError(f"Unknown capture backend {backend}")
