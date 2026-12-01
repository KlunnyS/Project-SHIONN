"""Detect physical interference during an armed replay; never grabs/injects input."""

from __future__ import annotations

import select
import threading


class ReplayInputOwnershipError(RuntimeError):
    pass


class ReplayInputGuard:
    def __init__(self):
        self.devices = []
        self.threads = []
        self.lock = threading.Lock()
        self.stopping = threading.Event()
        self.counter = 0
        self.previous = 0
        self.errors = []
        self.armed = False
        self.started = False

    def observe(self, event):
        # EV_KEY, nonzero EV_REL and EV_ABS. EV_SYN packets are not activity.
        if event.type == 1 or (event.type == 2 and event.value) or event.type == 3:
            with self.lock:
                self.counter += 1

    def watch(self, device):
        try:
            while not self.stopping.is_set():
                ready, _, _ = select.select([device.fd], [], [], 0.1)
                if self.stopping.is_set():
                    return
                if not ready:
                    continue
                try:
                    events = list(device.read())
                except BlockingIOError:
                    continue
                if not events:
                    with self.lock:
                        self.errors.append("Physical device stream ended")
                    return
                for event in events:
                    self.observe(event)
        except (OSError, ValueError):
            if not self.stopping.is_set():
                with self.lock:
                    self.errors.append("Physical device unavailable: " + device.path)

    def start(self):
        import evdev

        selected = []
        keyboards = 0
        pointers = 0
        unreadable = []
        for path in evdev.list_devices():
            device = None
            try:
                device = evdev.InputDevice(path)
                if any(
                    token in device.name.casefold()
                    for token in ("virtual", "uinput", "portal2-wrapper")
                ):
                    device.close()
                    continue
                caps = device.capabilities(absinfo=False)
                keys = set(caps.get(evdev.ecodes.EV_KEY, []))
                rel = set(caps.get(evdev.ecodes.EV_REL, []))
                absolute = set(caps.get(evdev.ecodes.EV_ABS, []))
                keyboard = {evdev.ecodes.KEY_W, evdev.ecodes.KEY_A}.issubset(keys)
                pointer = {evdev.ecodes.REL_X, evdev.ecodes.REL_Y}.issubset(rel) or {
                    evdev.ecodes.ABS_X,
                    evdev.ecodes.ABS_Y,
                }.issubset(absolute)
                if keyboard or pointer:
                    selected.append(device)
                    keyboards += keyboard
                    pointers += pointer
                else:
                    device.close()
            except OSError:
                unreadable.append(path)
                if device is not None:
                    device.close()
        if unreadable or not keyboards or not pointers:
            for device in selected:
                device.close()
            raise ReplayInputOwnershipError(
                "Readable physical keyboard/pointers required; unreadable nodes: "
                + str(unreadable)
            )
        self.devices = selected
        for device in self.devices:
            thread = threading.Thread(target=self.watch, args=(device,), daemon=True)
            self.threads.append(thread)
            thread.start()
        self.started = True

    def describe(self):
        return [{"path": device.path, "name": device.name} for device in self.devices]

    def arm(self):
        if not self.started:
            raise ReplayInputOwnershipError("Physical monitor has not started")
        with self.lock:
            initial = self.counter
        try:
            if any(device.active_keys() for device in self.devices):
                raise ReplayInputOwnershipError(
                    "Release physical controls before replay"
                )
        except OSError as error:
            raise ReplayInputOwnershipError(
                "Physical input state unavailable"
            ) from error
        with self.lock:
            if self.errors:
                raise ReplayInputOwnershipError(self.errors[-1])
            if self.counter != initial:
                raise ReplayInputOwnershipError("Physical activity while arming replay")
            self.previous = self.counter
            self.armed = True

    def check(self):
        with self.lock:
            if not self.armed:
                raise ReplayInputOwnershipError("Replay input guard is not armed")
            if self.errors:
                raise ReplayInputOwnershipError(self.errors[-1])
            if self.counter != self.previous:
                raise ReplayInputOwnershipError(
                    "Physical keyboard/mouse activity invalidated replay"
                )

    def stop(self):
        self.armed = False
        self.started = False
        self.stopping.set()
        for thread in self.threads:
            if thread.is_alive():
                thread.join(timeout=0.5)
        for device in self.devices:
            try:
                device.close()
            except OSError:
                pass
        self.devices = []
