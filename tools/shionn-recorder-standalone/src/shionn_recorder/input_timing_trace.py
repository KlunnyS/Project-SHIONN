"""Opt-in bounded diagnostic input trace, independent of training labels."""

from __future__ import annotations

import json
import threading
import time
from pathlib import Path


class InputTimingTrace:
    def __init__(self, path, max_events=100000):
        if not 1 <= max_events <= 100000:
            raise ValueError("Invalid event budget")
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.handle = self.path.open("x")
        self.lock = threading.Lock()
        self.events = []
        self.maximum = max_events
        self.dropped = 0
        self.closed = False
        self.handle.write(
            json.dumps(
                {
                    "schema": "shionn_input_timing_trace_v1",
                    "status": "in_progress",
                    "training_approved": False,
                }
            )
            + "\n"
        )
        self.handle.flush()

    def record(self, kind, **fields):
        # Callers hold their original input lock. No file IO occurs here.
        with self.lock:
            if self.closed:
                return
            if len(self.events) >= self.maximum:
                self.dropped += 1
                return
            self.events.append(
                dict(kind=kind, handled_monotonic=time.monotonic(), **fields)
            )

    def close(self):
        with self.lock:
            if self.closed:
                return
            self.closed = True
            payload = dict(
                status="complete"
                if not self.dropped
                and any(e["kind"] == "recording_finished" for e in self.events)
                else "incomplete",
                schema="shionn_input_timing_trace_v1",
                host_clock="time.monotonic",
                kernel_clock="unspecified_do_not_subtract_from_host",
                training_approved=False,
                dropped_events=self.dropped,
                events=self.events,
            )
        try:
            self.handle.seek(0)
            json.dump(payload, self.handle, allow_nan=False)
            self.handle.truncate()
            self.handle.write("\n")
        finally:
            self.handle.close()
