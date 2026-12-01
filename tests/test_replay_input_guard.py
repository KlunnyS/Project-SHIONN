import unittest
from types import SimpleNamespace

from replay_input_guard import ReplayInputGuard, ReplayInputOwnershipError


class OwnershipTests(unittest.TestCase):
    def test_physical_event_and_disconnect_fail_closed(self):
        guard = ReplayInputGuard()
        guard.started = True
        guard.devices = [SimpleNamespace(active_keys=lambda: [])]
        guard.arm()
        guard.check()
        guard.observe(SimpleNamespace(type=2, value=1))
        with self.assertRaisesRegex(ReplayInputOwnershipError, "activity"):
            guard.check()
        guard.errors.append("device disconnected")
        with self.assertRaisesRegex(ReplayInputOwnershipError, "disconnected"):
            guard.arm()

    def test_unmapped_keyboard_key_is_still_interference(self):
        guard = ReplayInputGuard()
        guard.started = True
        guard.arm()
        guard.observe(SimpleNamespace(type=1, value=1, code=19))
        with self.assertRaises(ReplayInputOwnershipError):
            guard.check()

    def test_held_key_and_unarmed_check_rejected(self):
        guard = ReplayInputGuard()
        guard.started = True
        guard.devices = [SimpleNamespace(active_keys=lambda: [17])]
        with self.assertRaisesRegex(ReplayInputOwnershipError, "Release"):
            guard.arm()
        with self.assertRaisesRegex(ReplayInputOwnershipError, "not armed"):
            guard.check()

    def test_sync_packets_are_not_physical_movement(self):
        guard = ReplayInputGuard()
        guard.started = True
        guard.arm()
        guard.observe(SimpleNamespace(type=0, value=0))
        guard.check()

    def test_unstarted_monitor_cannot_claim_ownership(self):
        with self.assertRaisesRegex(ReplayInputOwnershipError, "not started"):
            ReplayInputGuard().arm()

    def test_all_readable_physical_pointers_are_monitored_and_logged(self):
        from unittest.mock import Mock, patch

        import evdev

        devices = []
        for name, caps in (
            ("Keyboard", {1: [evdev.ecodes.KEY_W, evdev.ecodes.KEY_A]}),
            ("Mouse one", {2: [0, 1]}),
            ("Mouse two", {2: [0, 1]}),
            ("portal2-wrapper-mouse", {2: [0, 1]}),
        ):
            devices.append(
                SimpleNamespace(
                    name=name,
                    path="/fake/" + name,
                    capabilities=Mock(return_value=caps),
                    close=Mock(),
                )
            )
        guard = ReplayInputGuard()
        with (
            patch("evdev.list_devices", return_value=[d.path for d in devices]),
            patch("evdev.InputDevice", side_effect=devices),
            patch("replay_input_guard.threading.Thread"),
        ):
            guard.start()
        self.assertEqual(len(guard.describe()), 3)
        self.assertIn("Mouse two", [d["name"] for d in guard.describe()])
        devices[-1].close.assert_called_once()
        guard.stop()
